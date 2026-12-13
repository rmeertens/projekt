# Dynamic Map Platform "Hard Intersection Multimodal Samples" (Takanawadai, Tokyo) -> Projekt
# calibration.json with frames + the five ring cameras of the 360° camera head.
# usage: dmp.py <cache dir> <record> <frame indices> <output dir> <image width>
#   e.g. dmp.py /tmp/dmp 26047_Record004 4,5,6,7 examples/datasets/tokyo-takanawadai 800
# Downloads the calibration, the chosen images and (once, 1.2 GB) the point cloud for the road height.
# Needs numpy and pillow.
import sys, os, re, json, struct, urllib.request, urllib.parse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
SRC, REC, IDX, OUT, WIDTH = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')], os.path.abspath(sys.argv[4]), int(sys.argv[5])
URL = 'https://huggingface.co/datasets/dynamic-maps/hard-intersection-multimodal-sample/resolve/main/'
os.makedirs(SRC, exist_ok=True); os.chdir(SRC)
def fetch(path):
    dst = os.path.basename(path)
    if not os.path.exists(dst): print('downloading', path); urllib.request.urlretrieve(URL + urllib.parse.quote(path), dst + '.part'); os.rename(dst + '.part', dst)
    return dst
# COLMAP text files: world -> camera per image (world = EPSG:6677 east, north, height), pinhole intrinsics
K = {}
for l in open(fetch('calibration/cameras.txt')):
    if l[0] != '#': p = l.split(); K[int(p[0])] = dict(width=int(p[2]), height=int(p[3]), fx=float(p[4]), fy=float(p[5]), cx=float(p[6]), cy=float(p[7]))
img = {}
for l in open(fetch('calibration/images.txt')):
    p = l.strip().split(' ', 9)
    m = len(p) == 10 and re.match(rf'{REC}_\d+_(\d+)_Camera_(\d)\.jpg$', p[9])
    if not m: continue
    R = quat_to_R(*[float(x) for x in p[1:5]]); t = np.array([float(x) for x in p[5:8]])
    img[(m.group(1), int(m.group(2)))] = dict(R=R.T, C=-R.T @ t, cam=int(p[8]), file=p[9])
stamps = sorted({k[0] for k in img})
NAMES = {0: 'front', 4: 'front_left', 1: 'front_right', 3: 'back_left', 2: 'back_right'}  # Camera_5 looks up
# point cloud (LAS 1.2, point format 3) -> road height under the camera head
las = fetch('pointcloud/jp_tokyo_takanawadai.las')
h = open(las, 'rb').read(227); off, = struct.unpack('<I', h[96:100]); rl, n = struct.unpack('<HI', h[105:111])
sc, of = np.array(struct.unpack('<3d', h[131:155])), np.array(struct.unpack('<3d', h[155:179]))
pts = np.memmap(las, dtype=np.dtype({'names': ['p'], 'formats': ['<3i4'], 'itemsize': rl}), mode='r', offset=off, shape=(n,))['p'][::4] * sc + of
# vehicle frame: the front camera's centre dropped to the road, x forward, y left, z up (level on average over the record)
def level(R):  # x = the camera's viewing direction flattened, z = world up
    x = np.array([R[0, 2], R[1, 2], 0]); x /= np.linalg.norm(x); z = np.array([0, 0, 1.0]); return np.c_[x, np.cross(z, x), z]
def mean_R(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0)); return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
M0 = mean_R([level(img[(s, 0)]['R']).T @ img[(s, 0)]['R'] for s in stamps])  # front camera in the vehicle frame
heights, frames = [], []
for k, i in enumerate(IDX):
    s = stamps[i]; f0 = img[(s, 0)]; Rv = f0['R'] @ M0.T
    P = (pts[np.all(np.abs(pts[:, :2] - f0['C'][:2]) < 25, axis=1)] - f0['C']) @ Rv
    abc, ni, N = fit_ground(P, zwin=(-4.0, -1.5)); heights.append(-abc[2])
    print(f't{k}', s, 'road %.3f m under the camera head, slope %.3f %.3f (%d/%d)' % (-abc[2], abc[0], abc[1], ni, N))
H = float(np.median(heights))
cams = []
for k, i in enumerate(IDX):
    s = stamps[i]; f0 = img[(s, 0)]; Rv = f0['R'] @ M0.T; tv = f0['C'] - Rv[:, 2] * H
    fr = {"name": f't{k}', "time": int(s[:2]) * 3600 + int(s[2:4]) * 60 + int(s[4:]) / 1000, "pose": pose_json(Rv, tv), "images": {}}
    for c, nm in NAMES.items():
        d = img[(s, c)]; fr["images"][nm] = f"images/t{k}/{nm}.jpg"
        save_jpeg(fetch('images/' + d['file']), os.path.join(OUT, fr["images"][nm]), WIDTH)
        if k == 0:
            R = Rv.T @ d['R']; C = Rv.T @ (d['C'] - tv); q = K[d['cam']]
            cams.append({"name": nm, "image": fr["images"][nm], "width": q['width'], "height": q['height'],
                         "intrinsics": {"model": "pinhole", "fx": q['fx'], "fy": q['fy'], "cx": q['cx'], "cy": q['cy'], "distortion": [0, 0, 0, 0, 0]},
                         "extrinsics": {"type": "camera_to_world", "camera_frame": "opencv", "translation": [round(float(v), 6) for v in C], "rotation_matrix": [[round(float(v), 9) for v in r] for r in R]}})
    frames.append(fr)
    print(fr["name"], 'moved', np.round(frames[0] is fr and np.zeros(3) or (tv - t0) @ R0, 2)) if k else None
    if k == 0: t0, R0 = tv, Rv
json.dump({"world_up": "z", "ground_height": 0, "cameras": cams, "frames": frames}, open(os.path.join(OUT, 'calibration.json'), 'w'), indent=1)
print('camera head', round(H, 3), 'm above the road')
