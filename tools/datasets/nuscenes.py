# nuScenes v1.0-mini scene -> Projekt calibration.json with frames (per-camera poses) + images.
# usage: nuscenes.py <cache dir> <scene> <keyframe indices> <output dir> <image width>
#   e.g. nuscenes.py /tmp/nus scene-0103 4,5,6,7,8 examples/datasets/nuscenes-boston 960
# The public v1.0-mini tarball is streamed once; only the metadata and the chosen
# keyframes are kept in the cache dir. Needs numpy and pillow.
import sys, json, os, tarfile, urllib.request, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
SRC, SCENE, IDX, OUT, WIDTH = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')], os.path.abspath(sys.argv[4]), int(sys.argv[5])
URL = 'https://motional-nuscenes.s3.amazonaws.com/public/v1.0/v1.0-mini.tgz'
os.makedirs(SRC, exist_ok=True); os.chdir(SRC)
M = lambda n: json.load(open(f'v1.0-mini/{n}.json'))
def wanted():
    scenes = {s['name']: s for s in M('scene')}; samples = {s['token']: s for s in M('sample')}
    tok, i, out = scenes[SCENE]['first_sample_token'], 0, []
    while tok:
        if i in IDX: out.append(tok)
        tok, i = samples[tok]['next'], i + 1
    files = {d['filename'] for d in M('sample_data') if d['is_key_frame'] and d['sample_token'] in out and d['filename'].startswith(('samples/CAM', 'samples/LIDAR_TOP'))}
    return out, files
have_meta = os.path.exists('v1.0-mini/sample_data.json')
tokens, files = wanted() if have_meta else (None, None)
if not have_meta or any(not os.path.exists(f) for f in files):
    tf = tarfile.open(fileobj=urllib.request.urlopen(URL), mode='r|gz')
    for m in tf:
        if m.isfile() and m.name.startswith('v1.0-mini/'):
            os.makedirs('v1.0-mini', exist_ok=True); open(m.name, 'wb').write(tf.extractfile(m).read())
            if os.path.basename(m.name) == 'visibility.json': tokens, files = wanted()  # last metadata file
        elif files and m.name in files and not os.path.exists(m.name):
            os.makedirs(os.path.dirname(m.name), exist_ok=True); open(m.name, 'wb').write(tf.extractfile(m).read())
        if m.name.startswith('sweeps'): break
tokens, files = wanted()
sd = M('sample_data'); cs = {c['token']: c for c in M('calibrated_sensor')}; ep = {e['token']: e for e in M('ego_pose')}
sensors = {s['token']: s['channel'] for s in M('sensor')}
NAMES = {'CAM_FRONT': 'front', 'CAM_FRONT_LEFT': 'front_left', 'CAM_FRONT_RIGHT': 'front_right', 'CAM_BACK': 'back', 'CAM_BACK_LEFT': 'back_left', 'CAM_BACK_RIGHT': 'back_right'}
by = {}
for d in sd:
    if d['is_key_frame'] and d['sample_token'] in tokens:
        by.setdefault(d['sample_token'], {})[sensors[cs[d['calibrated_sensor_token']]['sensor_token']]] = d
cams, frames, grounds = None, [], []
pose = lambda e: (quat_to_R(*e['rotation']), np.array(e['translation']))
for k, tok in enumerate(tokens):
    fr = by[tok]; fname = f't{k}'
    if cams is None:
        cams = []
        for ch, nm in NAMES.items():
            c = cs[fr[ch]['calibrated_sensor_token']]
            cams.append({"name": nm, "image": f"images/{fname}/{nm}.jpg", "width": fr[ch]['width'], "height": fr[ch]['height'],
                         "intrinsics": {"model": "pinhole", "K": c['camera_intrinsic'], "distortion": [0, 0, 0, 0, 0]},
                         "extrinsics": {"type": "camera_to_world", "camera_frame": "opencv", "translation": [round(v, 6) for v in c['translation']], "quaternion_wxyz": [round(v, 9) for v in c['rotation']]}})
    lid = fr['LIDAR_TOP']; Rl, tl = pose(ep[lid['ego_pose_token']])
    frame = {"name": fname, "time": lid['timestamp'] / 1e6, "pose": pose_json(Rl, tl), "camera_poses": {}, "images": {}}
    for ch, nm in NAMES.items():
        d = fr[ch]; Rc, tc = pose(ep[d['ego_pose_token']])
        frame["camera_poses"][nm] = pose_json(Rc, tc)
        save_jpeg(d['filename'], os.path.join(OUT, 'images', fname, nm + '.jpg'), WIDTH)
        frame["images"][nm] = f"images/{fname}/{nm}.jpg"
    frames.append(frame)
    # ground from the lidar: points -> vehicle frame
    pts = np.fromfile(lid['filename'], dtype=np.float32).reshape(-1, 5)[:, :3]
    c = cs[lid['calibrated_sensor_token']]; Rs = quat_to_R(*c['rotation'])
    P = pts @ Rs.T + np.array(c['translation'])
    abc, n, N = fit_ground(P); grounds.append(abc)
    print(fname, 'ground plane z = %.3f x + %.3f y + %.3f  (%d / %d pts)' % (*abc, n, N), 'vehicle at', np.round(tl, 2))
g = float(np.median([a[2] for a in grounds]))
calib = {"world_up": "z", "ground_height": ground_to_zero(cams, frames, round(g, 3), move_poses=False), "cameras": cams, "frames": frames}
json.dump(calib, open(os.path.join(OUT, 'calibration.json'), 'w'), indent=1)
print('ground_height', g)
