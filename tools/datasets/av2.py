# Argoverse 2 sensor log -> Projekt calibration.json with frames (per-camera poses) + images.
# Reads the public bucket over HTTPS (no account needed). Needs numpy, pandas, pyarrow, pillow.
import sys, json, os, io, urllib.request, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from av2_list import ls, B
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
# usage: av2.py <split/log id> <seconds after the log start, comma separated> <output dir> <image scale>
#   e.g. av2.py val/1f434d15-8745-3fba-9c3e-ccb026688397 5,7.5,9.5,11 examples/datasets/argoverse2-crosswalk 0.5
LOG, TIMES, OUT, SCALE = sys.argv[1], [float(x) for x in sys.argv[2].split(',')], sys.argv[3], float(sys.argv[4])
lp = f'datasets/av2/sensor/{LOG.strip("/")}/'
RING = ['ring_front_left', 'ring_front_center', 'ring_front_right', 'ring_side_left', 'ring_side_right', 'ring_rear_left', 'ring_rear_right']
keys = {c: ls(lp + f'sensors/cameras/{c}/', delim=False) for c in RING}
get = lambda k: urllib.request.urlopen(B + k).read()
ext = pd.read_feather(io.BytesIO(get(lp + 'calibration/egovehicle_SE3_sensor.feather'))).set_index('sensor_name')
intr = pd.read_feather(io.BytesIO(get(lp + 'calibration/intrinsics.feather'))).set_index('sensor_name')
pose = pd.read_feather(io.BytesIO(get(lp + 'city_SE3_egovehicle.feather')))
pt = pose.timestamp_ns.values
def ego_at(ts):
    i = int(np.clip(np.searchsorted(pt, ts), 1, len(pt) - 1)); a = (ts - pt[i - 1]) / (pt[i] - pt[i - 1])
    r = pose.iloc[i if a > 0.5 else i - 1]
    t = (1 - a) * pose.iloc[i - 1][['tx_m', 'ty_m', 'tz_m']].values.astype(float) + a * pose.iloc[i][['tx_m', 'ty_m', 'tz_m']].values.astype(float)
    return quat_to_R(r.qw, r.qx, r.qy, r.qz), t
NAMES = {c: c.replace('ring_', '') for c in keys}
ts = {c: np.array([int(k.split('/')[-1][:-4]) for k in keys[c]]) for c in keys}
t0 = ts['ring_front_center'][0]
cams = []
for c, nm in NAMES.items():
    e, k = ext.loc[c], intr.loc[c]
    cams.append({"name": nm, "image": f"images/f0/{nm}.jpg", "width": int(k.width_px), "height": int(k.height_px),
                 "intrinsics": {"model": "pinhole", "fx": float(k.fx_px), "fy": float(k.fy_px), "cx": float(k.cx_px), "cy": float(k.cy_px),
                                # The released images are already distortion-free: the official av2 API projects
                                # with K alone, and long straight edges are straightest with no distortion
                                # (applying k1..k3 bends them ~2.5x more). k1..k3 are not used.
                                "distortion": [0, 0, 0, 0, 0]},
                 "extrinsics": {"type": "camera_to_world", "camera_frame": "opencv", "translation": [round(float(v), 6) for v in (e.tx_m, e.ty_m, e.tz_m)],
                                "quaternion_wxyz": [round(float(v), 9) for v in (e.qw, e.qx, e.qy, e.qz)]}})
frames, grounds, jobs = [], [], []
lidar = ls(lp + 'sensors/lidar/', delim=False); lts = np.array([int(k.split('/')[-1][:-8]) for k in lidar])
for fi, T in enumerate(TIMES):
    ref = t0 + int(T * 1e9); fname = f'f{fi}'
    fc = ts['ring_front_center'][np.argmin(abs(ts['ring_front_center'] - ref))]
    R, t = ego_at(fc)
    fr = {"name": fname, "time": round(T, 2), "pose": pose_json(R, t), "camera_poses": {}, "images": {}}
    for c, nm in NAMES.items():
        i = np.argmin(abs(ts[c] - fc)); Rc, tc = ego_at(ts[c][i])
        fr["camera_poses"][nm] = pose_json(Rc, tc); fr["images"][nm] = f"images/{fname}/{nm}.jpg"
        jobs.append((keys[c][i], os.path.join(OUT, fr["images"][nm])))
    frames.append(fr)
    L = pd.read_feather(io.BytesIO(get(lidar[np.argmin(abs(lts - fc))])))
    abc, n, N = fit_ground(L[['x', 'y', 'z']].values.astype(float), zwin=(-1, 1))
    grounds.append(abc[2]); print(fname, 'ground z = %.3f x + %.3f y + %.3f (%d/%d)' % (*abc, n, N), 'dt cams (ms):', round((max(ts[c][np.argmin(abs(ts[c]-fc))] for c in keys) - min(ts[c][np.argmin(abs(ts[c]-fc))] for c in keys)) / 1e6, 1))
def dl(job):
    im = Image.open(io.BytesIO(get(job[0]))); save_jpeg(im, job[1], round(im.width * SCALE))
with ThreadPoolExecutor(8) as ex: list(ex.map(dl, jobs))
g = float(np.median(grounds))
json.dump({"world_up": "z", "ground_height": ground_to_zero(cams, frames, round(g, 3)), "cameras": cams, "frames": frames}, open(os.path.join(OUT, 'calibration.json'), 'w'), indent=1)
print('ground', g)
