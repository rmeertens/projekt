# KITTI-360 drive -> Projekt calibration.json with frames (GPS/IMU poses), the two rectified
# perspective cameras (front_left, front_right) and the two 180° fisheyes (fisheye_left, fisheye_right).
# usage: kitti360.py <drive> <frame indices> <output dir> [fisheye width]
#   e.g. kitti360.py 0003 300,305,310,315 examples/datasets/kitti360-suburb 1000
# Reads single files out of the public zips with HTTP range requests. Needs numpy and pillow.
# The fisheyes are calibrated with the MEI (unified omnidirectional) model; Projekt has
# Kannala-Brandt, so r(θ) is refitted (the fit error is printed; the tangential terms, ~0.5 px, are dropped).
import sys, os, io, re, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from httpzip import open_zip
from PIL import Image
DRIVE, IDX, OUT = sys.argv[1], [int(x) for x in sys.argv[2].split(',')], sys.argv[3]
FW = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
B = 'https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360/'
SEQ = f'2013_05_28_drive_{DRIVE}_sync'
cz = open_zip(B + '384509ed5413ccc81328cf8c55cc6af078b8c444/calibration.zip')
def kv(name):
    d = {}
    for line in cz.read(f'calibration/{name}').decode().splitlines():
        k, _, v = line.partition(':')
        try: d[k] = np.array([float(x) for x in v.split()])
        except ValueError: pass
    return d
T34 = lambda v: np.r_[np.asarray(v, float).reshape(3, 4), [[0, 0, 0, 1]]]
c2p, per = kv('calib_cam_to_pose.txt'), kv('perspective.txt')
# the GPS/IMU frame is x forward, y right, z down; the rig used here is x forward, y left, z up
F = np.diag([1.0, -1.0, -1.0, 1.0])
def extr(Tc):
    T = F @ Tc
    return {"type": "camera_to_world", "camera_frame": "opencv", "translation": [round(float(v), 6) for v in T[:3, 3]],
            "rotation_matrix": [[round(float(v), 9) for v in r] for r in T[:3, :3]]}
cams = []
for i, nm in [(0, 'front_left'), (1, 'front_right')]:
    P = per[f'P_rect_0{i}'].reshape(3, 4); S = per[f'S_rect_0{i}']
    Rr = np.eye(4); Rr[:3, :3] = per[f'R_rect_0{i}'].reshape(3, 3)
    cams.append({"name": nm, "image": f"images/f0/{nm}.jpg", "width": int(S[0]), "height": int(S[1]),
                 "intrinsics": {"model": "pinhole", "fx": P[0, 0], "fy": P[1, 1], "cx": P[0, 2], "cy": P[1, 2], "distortion": [0, 0, 0, 0, 0]},
                 "extrinsics": extr(T34(c2p[f'image_0{i}']) @ np.linalg.inv(Rr))})
def mei(name):
    t = cz.read(f'calibration/{name}').decode()
    return {k: float(v) for k, v in re.findall(r'(\w+):\s*([-+0-9.eE]+)\s*$', t, re.M)}
for i, nm in [(2, 'fisheye_left'), (3, 'fisheye_right')]:
    m = mei(f'image_0{i}.yaml'); s = FW / m['image_width']
    th = np.linspace(1e-3, np.radians(92), 600)
    rho = np.sin(th) / (np.cos(th) + m['xi'])
    r = rho * (1 + m['k1'] * rho ** 2 + m['k2'] * rho ** 4)          # normalised radius; × gamma = pixels
    M = np.stack([th ** p for p in (1, 3, 5, 7, 9)], 1)
    c = np.linalg.lstsq(M, r, rcond=None)[0]
    print(nm, 'MEI -> Kannala-Brandt fit: max error %.2f px' % (np.abs(M @ c - r).max() * m['gamma1']))
    cams.append({"name": nm, "image": f"images/f0/{nm}.jpg", "width": FW, "height": round(m['image_height'] * s),
                 "intrinsics": {"model": "fisheye", "fx": round(m['gamma1'] * c[0] * s, 4), "fy": round(m['gamma2'] * c[0] * s, 4),
                                "cx": round((m['u0'] + 0.5) * s - 0.5, 3), "cy": round((m['v0'] + 0.5) * s - 0.5, 3),
                                "distortion": [round(float(v), 7) for v in c[1:] / c[0]]},
                 "extrinsics": extr(T34(c2p[f'image_0{i}']))})
poses = {}
for line in open_zip(B + '89a6bae3c8a6f789e12de4807fc1e8fdcf182cf4/data_poses.zip').read(f'{SEQ}/poses.txt').decode().splitlines():
    v = line.split(); poses[int(v[0])] = T34([float(x) for x in v[1:]])
zs = {c: open_zip(f'{B}data_2d_raw/{SEQ}_image_0{c}.zip') for c in range(4)}
vz = open_zip(f'{B}data_3d_raw/{SEQ}_velodyne.zip')
T_rig_velo = F @ T34(c2p['image_00']) @ np.linalg.inv(T34(np.loadtxt(io.BytesIO(cz.read('calibration/calib_cam_to_velo.txt')))))
frames, grounds = [], []
for k, i in enumerate(IDX):
    fname = f'f{k}'; T = poses[i] @ F
    fr = {"name": fname, "time": i / 10, "pose": pose_json(T[:3, :3], T[:3, 3]), "images": {}}
    for c, cam in enumerate(cams):
        sub = 'data_rect' if c < 2 else 'data_rgb'
        im = Image.open(io.BytesIO(zs[c].read(f'{SEQ}/image_0{c}/{sub}/{i:010d}.png')))
        fr["images"][cam['name']] = f"images/{fname}/{cam['name']}.jpg"
        save_jpeg(im, os.path.join(OUT, fr["images"][cam['name']]), FW if c >= 2 else None, quality=88)
    frames.append(fr)
    V = np.frombuffer(vz.read(f'{SEQ}/velodyne_points/data/{i:010d}.bin'), dtype=np.float32).reshape(-1, 4)[:, :3].astype(float)
    P = V @ T_rig_velo[:3, :3].T + T_rig_velo[:3, 3]
    abc, n, N = fit_ground(P, zwin=(-2.5, 0.5)); grounds.append(abc[2])
    print(fname, i, 'ground z = %.3f x + %.3f y + %.3f (%d/%d)' % (*abc, n, N), 'pos', np.round((poses[i] - poses[IDX[0]])[:3, 3], 2))
g = float(np.median(grounds))
json.dump({"world_up": "z", "ground_height": ground_to_zero(cams, frames, round(g, 3)), "cameras": cams, "frames": frames}, open(os.path.join(OUT, 'calibration.json'), 'w'), indent=1)
print('ground', g, [c['extrinsics']['translation'] for c in cams])
