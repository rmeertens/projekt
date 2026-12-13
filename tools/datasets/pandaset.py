# PandaSet scene -> Projekt calibration.json with frames (per-camera poses) + the six cameras.
# usage: pandaset.py <scene> <frame indices> <output dir> <image width>
#   e.g. pandaset.py 011 36,39,42,45 examples/datasets/pandaset-sf 960
# Reads single files out of the public zip with HTTP range requests. Needs numpy, pandas and pillow.
import sys, os, io, json, gzip, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from httpzip import open_zip
from PIL import Image
SCENE, IDX, OUT, WIDTH = sys.argv[1], [int(x) for x in sys.argv[2].split(',')], sys.argv[3], int(sys.argv[4])
z = open_zip('https://huggingface.co/datasets/georghess/pandaset/resolve/main/pandaset.zip')
base = f'pandaset/{SCENE}/'
J = lambda p: json.loads(z.read(base + p))
def T(p):
    h, t = p['heading'], p['position']
    M = np.eye(4); M[:3, :3] = quat_to_R(h['w'], h['x'], h['y'], h['z']); M[:3, 3] = [t['x'], t['y'], t['z']]
    return M
def mean_R(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0)); return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
# vehicle: the lidar pose (near the road, x right, y backward, z up), turned so x is forward
A = np.eye(4); A[:3, :3] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]; A[:3, :3] = A[:3, :3].T
veh = [T(p) @ A for p in J('lidar/poses.json')]; vt = np.array(J('lidar/timestamps.json'))
def veh_at(t):
    """Vehicle pose at time t: between the two nearest lidar sweeps (extrapolated at the ends)."""
    i = int(np.clip(np.searchsorted(vt, t) - 1, 0, len(vt) - 2)); u = (t - vt[i]) / (vt[i + 1] - vt[i])
    a, b = veh[i], veh[i + 1]; M = np.eye(4)
    dR = a[:3, :3].T @ b[:3, :3]; ang = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
    if ang > 1e-9:
        ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * np.sin(ang))
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); th = ang * u
        dR = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    else: dR = np.eye(3)
    M[:3, :3] = a[:3, :3] @ dR; M[:3, 3] = a[:3, 3] + u * (b[:3, 3] - a[:3, 3])
    return M
NAMES = ['front', 'front_left', 'front_right', 'left', 'right', 'back']
cams, cam_T, cam_t, mount = [], {}, {}, {}
for nm in NAMES:
    d = f'camera/{nm}_camera/'
    cam_T[nm] = [T(p) for p in J(d + 'poses.json')]; cam_t[nm] = J(d + 'timestamps.json')
    # the mount: camera relative to the vehicle at the moment the image was taken, averaged over the scene
    rel = [np.linalg.inv(veh_at(t)) @ M for M, t in zip(cam_T[nm], cam_t[nm])]
    R = mean_R([m[:3, :3] for m in rel]); C = np.median([m[:3, 3] for m in rel], axis=0)
    spread = max(np.degrees(np.arccos(np.clip((np.trace(R.T @ m[:3, :3]) - 1) / 2, -1, 1))) for m in rel)
    print(nm, 'mount', np.round(C, 3), 'spread %.3f deg, %.3f m' % (spread, max(np.linalg.norm(m[:3, 3] - C) for m in rel)))
    mount[nm] = np.eye(4); mount[nm][:3, :3] = R; mount[nm][:3, 3] = C
    k = J(d + 'intrinsics.json')
    cams.append({"name": nm, "image": f"images/t0/{nm}.jpg", "width": 1920, "height": 1080,
                 "intrinsics": {"model": "pinhole", "fx": k['fx'], "fy": k['fy'], "cx": k['cx'], "cy": k['cy'], "distortion": [0, 0, 0, 0, 0]},
                 "extrinsics": {"type": "camera_to_world", "camera_frame": "opencv", "translation": [round(float(v), 6) for v in C], "rotation_matrix": [[round(float(v), 9) for v in r] for r in R]}})
frames, grounds = [], []
for k, i in enumerate(IDX):
    fname = f't{k}'; V = veh[i]
    fr = {"name": fname, "time": vt[i], "pose": pose_json(V[:3, :3], V[:3, 3]), "camera_poses": {}, "images": {}}
    for nm in NAMES:
        P = cam_T[nm][i] @ np.linalg.inv(mount[nm])  # the vehicle when this camera fired
        fr["camera_poses"][nm] = pose_json(P[:3, :3], P[:3, 3])
        fr["images"][nm] = f"images/{fname}/{nm}.jpg"
        save_jpeg(Image.open(io.BytesIO(z.read(f'{base}camera/{nm}_camera/{i:02d}.jpg'))), os.path.join(OUT, fr["images"][nm]), WIDTH)
    frames.append(fr)
    df = pickle.load(gzip.open(io.BytesIO(z.read(f'{base}lidar/{i:02d}.pkl.gz'))))  # points in world coordinates
    df = df[df['d'] == 0] if 'd' in df else df  # the spinning lidar
    W = df[['x', 'y', 'z']].to_numpy(float); P = (W - V[:3, 3]) @ V[:3, :3]
    abc, n, N = fit_ground(P); grounds.append(abc[2])
    print(fname, i, 'ground z = %.3f x + %.3f y + %.3f (%d/%d)' % (*abc, n, N), 'moved', np.round(veh[IDX[0]][:3, :3].T @ (V[:3, 3] - veh[IDX[0]][:3, 3]), 2))
g = float(np.median(grounds))
json.dump({"world_up": "z", "ground_height": ground_to_zero(cams, frames, round(g, 3)), "cameras": cams, "frames": frames}, open(os.path.join(OUT, 'calibration.json'), 'w'), indent=1)
print('ground', g)
