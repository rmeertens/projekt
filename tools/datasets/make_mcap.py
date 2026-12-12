#!/usr/bin/env python3
"""Write a Projekt dataset excerpt (calibration.json + frames + images) as an MCAP recording,
the way a robot or car logs it: one CompressedImage + CameraInfo topic per camera, the camera
mounts on /tf_static (base_link -> <camera>_optical, base_link -> base_footprint on the ground)
and the vehicle odometry on /tf (map -> base_link, at every camera's own timestamp).

  pip install mcap mcap-ros2-support mcap-protobuf-support foxglove-schemas-protobuf zstandard lz4
  python3 tools/datasets/make_mcap.py examples/datasets/nuscenes-boston examples/datasets/nuscenes-boston/nuscenes-boston.mcap

Options (for testing readers): --encoding ros2 (default) | ros1 | protobuf | json,
--compression zstd (default) | lz4 | none, --no-index (no chunk indexes / summary offsets),
--video h264 | h265 | vp9 | av1 (each camera's frames as a foxglove CompressedVideo stream on
/cameras/<name>/video instead of JPEGs, a keyframe every --gop frames, default 3; needs ffmpeg;
protobuf, json or ros2 as foxglove_msgs/msg/CompressedVideo).
"""
import argparse, json, math, os, struct, subprocess, sys, tempfile
from mcap.writer import Writer, CompressionType, IndexType

HDR2 = """================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec"""
ROS2 = {
    'sensor_msgs/msg/CompressedImage': "std_msgs/Header header\nstring format\nuint8[] data\n" + HDR2,
    'sensor_msgs/msg/CameraInfo': """std_msgs/Header header
uint32 height
uint32 width
string distortion_model
float64[] d
float64[9] k
float64[9] r
float64[12] p
uint32 binning_x
uint32 binning_y
sensor_msgs/RegionOfInterest roi
================================================================================
MSG: sensor_msgs/RegionOfInterest
uint32 x_offset
uint32 y_offset
uint32 height
uint32 width
bool do_rectify
""" + HDR2,
    'tf2_msgs/msg/TFMessage': """geometry_msgs/TransformStamped[] transforms
================================================================================
MSG: geometry_msgs/TransformStamped
std_msgs/Header header
string child_frame_id
geometry_msgs/Transform transform
================================================================================
MSG: geometry_msgs/Transform
geometry_msgs/Vector3 translation
geometry_msgs/Quaternion rotation
================================================================================
MSG: geometry_msgs/Vector3
float64 x
float64 y
float64 z
================================================================================
MSG: geometry_msgs/Quaternion
float64 x 0
float64 y 0
float64 z 0
float64 w 1
""" + HDR2,
}
HDR1 = """================================================================================
MSG: std_msgs/Header
uint32 seq
time stamp
string frame_id"""
ROS1 = {
    'sensor_msgs/CompressedImage': "Header header\nstring format\nuint8[] data\n" + HDR1,
    'sensor_msgs/CameraInfo': "Header header\nuint32 height\nuint32 width\nstring distortion_model\nfloat64[] D\nfloat64[9] K\nfloat64[9] R\nfloat64[12] P\nuint32 binning_x\nuint32 binning_y\nRegionOfInterest roi\n"
        "================================================================================\nMSG: sensor_msgs/RegionOfInterest\nuint32 x_offset\nuint32 y_offset\nuint32 height\nuint32 width\nbool do_rectify\n" + HDR1,
    'tf2_msgs/TFMessage': "geometry_msgs/TransformStamped[] transforms\n================================================================================\nMSG: geometry_msgs/TransformStamped\nHeader header\nstring child_frame_id\nTransform transform\n"
        "================================================================================\nMSG: geometry_msgs/Transform\nVector3 translation\nQuaternion rotation\n================================================================================\nMSG: geometry_msgs/Vector3\nfloat64 x\nfloat64 y\nfloat64 z\n"
        "================================================================================\nMSG: geometry_msgs/Quaternion\nfloat64 x\nfloat64 y\nfloat64 z\nfloat64 w\n" + HDR1,
}


def mat_to_quat(R):  # -> x, y, z, w
    t = R[0][0] + R[1][1] + R[2][2]
    if t > 0:
        s = math.sqrt(t + 1) * 2; return ((R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s, s / 4)
    if R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1 + R[0][0] - R[1][1] - R[2][2]) * 2; return (s / 4, (R[0][1] + R[1][0]) / s, (R[0][2] + R[2][0]) / s, (R[2][1] - R[1][2]) / s)
    if R[1][1] > R[2][2]:
        s = math.sqrt(1 + R[1][1] - R[0][0] - R[2][2]) * 2; return ((R[0][1] + R[1][0]) / s, s / 4, (R[1][2] + R[2][1]) / s, (R[0][2] - R[2][0]) / s)
    s = math.sqrt(1 + R[2][2] - R[0][0] - R[1][1]) * 2; return ((R[0][2] + R[2][0]) / s, (R[1][2] + R[2][1]) / s, s / 4, (R[1][0] - R[0][1]) / s)


def quat_of(E):
    if 'quaternion_wxyz' in E: w, x, y, z = E['quaternion_wxyz']; return (x, y, z, w)
    if 'quaternion_xyzw' in E: return tuple(E['quaternion_xyzw'])
    if 'rotation_matrix' in E: return mat_to_quat(E['rotation_matrix'])
    raise SystemExit('unsupported rotation in ' + json.dumps(E)[:80])


def jpeg_size(b):
    i = 2
    while i < len(b):
        if b[i] != 0xFF: i += 1; continue
        m = b[i + 1]
        if m in (0xC0, 0xC1, 0xC2): return struct.unpack('>HH', b[i + 5:i + 9])[::-1]  # width, height
        i += 2 + struct.unpack('>H', b[i + 2:i + 4])[0]
    raise SystemExit('no JPEG size')


def intrinsics(I, w0, h0, w, h):
    if 'K' in I: K = I['K']; fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    else: fx, fy, cx, cy = I['fx'], I['fy'], I['cx'], I['cy']
    sx, sy = w / w0, h / h0
    return fx * sx, fy * sy, cx * sx, cy * sy, list(I.get('distortion', [0] * 5))


def encode_video(paths, codec, gop):
    """JPEG frames -> one encoded packet per frame (h264/h265 Annex B, vp9 frames, av1 OBUs), no B-frames."""
    with tempfile.TemporaryDirectory() as d:
        lst = os.path.join(d, 'list.txt')
        open(lst, 'w').write(''.join(f"file '{os.path.abspath(p)}'\nduration 0.1\n" for p in paths))
        crop = ['-vf', 'crop=floor(iw/2)*2:floor(ih/2)*2:0:0', '-pix_fmt', 'yuv420p', '-frames:v', str(len(paths)), '-fps_mode', 'passthrough']
        args = {
            'h264': ['-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-bf', '0', '-g', str(gop), '-keyint_min', str(gop), '-sc_threshold', '0', '-x264-params', 'aud=1', '-f', 'h264'],
            'h265': ['-c:v', 'libx265', '-crf', '20', '-x265-params', f'keyint={gop}:min-keyint={gop}:bframes=0:scenecut=0:aud=1:log-level=error', '-f', 'hevc'],
            'vp9': ['-c:v', 'libvpx-vp9', '-crf', '24', '-b:v', '0', '-g', str(gop), '-auto-alt-ref', '0', '-lag-in-frames', '0', '-deadline', 'good', '-cpu-used', '5', '-f', 'ivf'],
            'av1': ['-c:v', 'libaom-av1', '-crf', '28', '-g', str(gop), '-lag-in-frames', '0', '-cpu-used', '8', '-usage', 'realtime', '-f', 'ivf'],
        }[codec]
        out = os.path.join(d, 'out.bin')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, *crop, *args, out], check=True)
        b = open(out, 'rb').read()
    if codec in ('vp9', 'av1'):  # IVF: 32-byte header, then (size u32, pts u64, frame)
        pk, i = [], struct.unpack_from('<H', b, 6)[0]
        while i < len(b):
            n = struct.unpack_from('<I', b, i)[0]; pk.append(b[i + 12:i + 12 + n]); i += 12 + n
        return pk
    # Annex B: split at the access unit delimiters
    aud = (lambda h: h & 0x1f == 9) if codec == 'h264' else (lambda h: (h >> 1) & 0x3f == 35)
    starts, i = [], 0
    while True:
        j = b.find(b'\x00\x00\x01', i)
        if j < 0: break
        if aud(b[j + 3]): starts.append(j - 1 if j and b[j - 1] == 0 else j)
        i = j + 3
    return [b[s:e] for s, e in zip(starts, starts[1:] + [len(b)])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('out')
    ap.add_argument('--encoding', default='ros2', choices=['ros2', 'ros1', 'protobuf', 'json'])
    ap.add_argument('--compression', default='zstd', choices=['zstd', 'lz4', 'none'])
    ap.add_argument('--no-index', action='store_true')
    ap.add_argument('--video', choices=['h264', 'h265', 'vp9', 'av1'])
    ap.add_argument('--gop', type=int, default=3)
    a = ap.parse_args()
    cal = json.load(open(os.path.join(a.src, 'calibration.json')))
    cams, frames = cal['cameras'], cal['frames']
    if cal.get('world_up', 'z') != 'z': raise SystemExit('world_up z only')
    out = open(a.out, 'wb')
    w = Writer(out, chunk_size=1 << 20, compression={'zstd': CompressionType.ZSTD, 'lz4': CompressionType.LZ4, 'none': CompressionType.NONE}[a.compression],
               index_types=IndexType.NONE if a.no_index else IndexType.ALL, use_summary_offsets=not a.no_index, use_statistics=not a.no_index)
    enc = a.encoding
    w.start(profile={'ros2': 'ros2', 'ros1': 'ros1'}.get(enc, ''), library='projekt make_mcap.py')

    # --- serializers per encoding: (schema id, channel encoding, fn(dict) -> bytes)
    if enc == 'ros2':
        from mcap_ros2._dynamic import serialize_dynamic
        def reg(name):
            text = ROS2[name]; sid = w.register_schema(name, 'ros2msg', text.encode())
            ser = serialize_dynamic(name, text)[name]
            return sid, 'cdr', ser
        def stamp(t): return {'sec': int(t), 'nanosec': int(round((t - int(t)) * 1e9))}
    elif enc == 'ros1':
        def reg(name):
            n1 = {'sensor_msgs/msg/CompressedImage': 'sensor_msgs/CompressedImage', 'sensor_msgs/msg/CameraInfo': 'sensor_msgs/CameraInfo', 'tf2_msgs/msg/TFMessage': 'tf2_msgs/TFMessage'}[name]
            sid = w.register_schema(n1, 'ros1msg', ROS1[n1].encode())
            return sid, 'ros1', ros1_ser[n1]
        def stamp(t): return (int(t), int(round((t - int(t)) * 1e9)))
    elif enc == 'protobuf':
        from foxglove_schemas_protobuf.CompressedImage_pb2 import CompressedImage
        from foxglove_schemas_protobuf.CameraCalibration_pb2 import CameraCalibration
        from foxglove_schemas_protobuf.FrameTransforms_pb2 import FrameTransforms
        from foxglove_schemas_protobuf.CompressedVideo_pb2 import CompressedVideo
        from mcap_protobuf.schema import build_file_descriptor_set
        cls = {'sensor_msgs/msg/CompressedImage': CompressedImage, 'sensor_msgs/msg/CameraInfo': CameraCalibration, 'tf2_msgs/msg/TFMessage': FrameTransforms, 'CompressedVideo': CompressedVideo}
        def reg(name):
            C = cls[name]; sid = w.register_schema(C.DESCRIPTOR.full_name, 'protobuf', build_file_descriptor_set(C).SerializeToString())
            return sid, 'protobuf', lambda d, C=C: pb_msg(C, name, d).SerializeToString()
        def stamp(t): return (int(t), int(round((t - int(t)) * 1e9)))
    else:
        import base64
        names = {'sensor_msgs/msg/CompressedImage': 'foxglove.CompressedImage', 'sensor_msgs/msg/CameraInfo': 'foxglove.CameraCalibration', 'tf2_msgs/msg/TFMessage': 'foxglove.FrameTransforms', 'CompressedVideo': 'foxglove.CompressedVideo'}
        def reg(name):
            sid = w.register_schema(names[name], 'jsonschema', b'{"type":"object"}')
            return sid, 'json', lambda d, name=name: json.dumps(fox_json(name, d)).encode()
        def stamp(t): return {'sec': int(t), 'nsec': int(round((t - int(t)) * 1e9))}

    def ros1_hdr(h): return struct.pack('<III', 0, *h['stamp']) + s1(h['frame_id'])
    def s1(s): b = s.encode(); return struct.pack('<I', len(b)) + b
    ros1_ser = {
        'sensor_msgs/CompressedImage': lambda d: ros1_hdr(d['header']) + s1(d['format']) + struct.pack('<I', len(d['data'])) + bytes(d['data']),
        'sensor_msgs/CameraInfo': lambda d: ros1_hdr(d['header']) + struct.pack('<II', d['height'], d['width']) + s1(d['distortion_model'])
            + struct.pack('<I%dd' % len(d['d']), len(d['d']), *d['d']) + struct.pack('<9d', *d['k']) + struct.pack('<9d', *d['r']) + struct.pack('<12d', *d['p'])
            + struct.pack('<IIIIIII?', 0, 0, 0, 0, 0, 0, 0, False),
        'tf2_msgs/TFMessage': lambda d: struct.pack('<I', len(d['transforms'])) + b''.join(
            ros1_hdr(t['header']) + s1(t['child_frame_id']) + struct.pack('<7d', *(t['transform']['translation'][k] for k in 'xyz'), *(t['transform']['rotation'][k] for k in 'xyzw'))
            for t in d['transforms']),
    }

    def tstamp(h):  # (sec, nsec) or dict -> (sec, nsec)
        s = h['stamp']; return (s['sec'], s.get('nanosec', s.get('nsec'))) if isinstance(s, dict) else s

    def pb_msg(C, name, d):
        m = C()
        if name.endswith('CompressedImage') or name == 'CompressedVideo':
            m.timestamp.seconds, m.timestamp.nanos = tstamp(d['header']); m.frame_id = d['header']['frame_id']; m.format = d['format']; m.data = bytes(d['data'])
        elif name.endswith('CameraInfo'):
            m.timestamp.seconds, m.timestamp.nanos = tstamp(d['header']); m.frame_id = d['header']['frame_id']
            m.width, m.height, m.distortion_model = d['width'], d['height'], d['distortion_model']
            m.D.extend(d['d']); m.K.extend(d['k']); m.R.extend(d['r']); m.P.extend(d['p'])
        else:
            for t in d['transforms']:
                f = m.transforms.add(); f.timestamp.seconds, f.timestamp.nanos = tstamp(t['header'])
                f.parent_frame_id, f.child_frame_id = t['header']['frame_id'], t['child_frame_id']
                for k in 'xyz': setattr(f.translation, k, t['transform']['translation'][k])
                for k in 'xyzw': setattr(f.rotation, k, t['transform']['rotation'][k])
        return m

    def fox_json(name, d):
        ts = lambda h: dict(zip(('sec', 'nsec'), tstamp(h)))
        if name.endswith('CompressedImage') or name == 'CompressedVideo':
            return {'timestamp': ts(d['header']), 'frame_id': d['header']['frame_id'], 'format': d['format'], 'data': base64.b64encode(bytes(d['data'])).decode()}
        if name.endswith('CameraInfo'):
            return {'timestamp': ts(d['header']), 'frame_id': d['header']['frame_id'], 'width': d['width'], 'height': d['height'], 'distortion_model': d['distortion_model'], 'D': d['d'], 'K': d['k'], 'R': d['r'], 'P': d['p']}
        return {'transforms': [{'timestamp': ts(t['header']), 'parent_frame_id': t['header']['frame_id'], 'child_frame_id': t['child_frame_id'],
                                'translation': t['transform']['translation'], 'rotation': t['transform']['rotation']} for t in d['transforms']]}

    S_IMG, S_INFO, S_TF = (reg(n) for n in ('sensor_msgs/msg/CompressedImage', 'sensor_msgs/msg/CameraInfo', 'tf2_msgs/msg/TFMessage'))
    if a.video:
        if enc == 'ros1': raise SystemExit('--video: protobuf, json or ros2 only')
        if enc == 'ros2':
            vn, vt = 'foxglove_msgs/msg/CompressedVideo', "builtin_interfaces/Time timestamp\nstring frame_id\nuint8[] data\nstring format\n"
            sid, ser = w.register_schema(vn, 'ros2msg', vt.encode()), serialize_dynamic(vn, vt)[vn]
            S_VID = (sid, 'cdr', lambda d: ser({'timestamp': d['header']['stamp'], 'frame_id': d['header']['frame_id'], 'data': d['data'], 'format': d['format']}))
        else: S_VID = reg('CompressedVideo')
        packets = {c['name']: encode_video([os.path.join(a.src, f['images'][c['name']]) for f in frames], a.video, a.gop) for c in cams}
        for c in cams:
            if len(packets[c['name']]) != len(frames): raise SystemExit(f"{c['name']}: {len(packets[c['name']])} video packets for {len(frames)} frames")
    chan = {}
    def channel(topic, s):
        if topic not in chan: chan[topic] = w.register_channel(topic, s[1], s[0], {'callerid': 'make_mcap'} if enc == 'ros1' else {})
        return chan[topic]
    seq = [0]
    def put(topic, s, msg, t):
        seq[0] += 1; ns = int(round(t * 1e9))
        w.add_message(channel(topic, s), log_time=ns, data=s[2](msg), publish_time=ns, sequence=seq[0])

    tf = lambda parent, child, t, xyz, q: {'header': {'stamp': stamp(t), 'frame_id': parent}, 'child_frame_id': child,
                                          'transform': {'translation': dict(zip('xyz', xyz)), 'rotation': dict(zip('xyzw', q))}}
    t0 = frames[0]['time']
    static = [tf('base_link', 'base_footprint', t0, (0, 0, cal.get('ground_height', 0)), (0, 0, 0, 1))]
    for c in cams:
        E = c['extrinsics']
        if E.get('type', 'camera_to_world') != 'camera_to_world' or E.get('camera_frame', 'opencv') != 'opencv': raise SystemExit('camera_to_world / opencv extrinsics only')
        static.append(tf('base_link', c['name'] + '_optical', t0, E['translation'], quat_of(E)))
    put('/tf_static', S_TF, {'transforms': static}, t0 - 0.1)

    n = len(cams)
    for k, f in enumerate(frames):
        for i, c in enumerate(cams):
            t = f['time'] + 0.01 * i  # the cameras fire one after another
            p = (f.get('camera_poses') or {}).get(c['name']) or f['pose']
            w_, x, y, z = p['quaternion_wxyz']
            put('/tf', S_TF, {'transforms': [tf('map', 'base_link', t, p['position'], (x, y, z, w_))]}, t)
            path = f['images'][c['name']]
            data = open(os.path.join(a.src, path), 'rb').read()
            W, H = jpeg_size(data)
            fx, fy, cx, cy, D = intrinsics(c['intrinsics'], c['width'], c['height'], W, H)
            if a.video: W, H = W // 2 * 2, H // 2 * 2  # the video is cropped to even sizes
            hdr = {'stamp': stamp(t), 'frame_id': c['name'] + '_optical'}
            ns = f'/cameras/{c["name"]}'
            put(ns + '/camera_info', S_INFO, {'header': hdr, 'height': H, 'width': W, 'distortion_model': 'plumb_bob' if len(D) <= 5 else 'rational_polynomial',
                'd': [float(v) for v in D], 'k': [fx, 0, cx, 0, fy, cy, 0, 0, 1], 'r': [1, 0, 0, 0, 1, 0, 0, 0, 1], 'p': [fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1, 0],
                'binning_x': 0, 'binning_y': 0, 'roi': {'x_offset': 0, 'y_offset': 0, 'height': 0, 'width': 0, 'do_rectify': False}}, t)
            if a.video:
                put(ns + '/video', S_VID, {'header': hdr, 'format': a.video, 'data': packets[c['name']][k]}, t)
            else:
                put(ns + '/image/compressed', S_IMG, {'header': hdr, 'format': 'jpeg', 'data': data}, t)
    w.finish(); out.close()
    print(f'{a.out}: {os.path.getsize(a.out):,} bytes, {n} cameras x {len(frames)} frames ({enc}, {a.compression}{", no index" if a.no_index else ""}{", " + a.video + " video" if a.video else ""})')


if __name__ == '__main__':
    main()
