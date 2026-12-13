# KITTI raw drive -> Projekt calibration.json with frames (OXTS poses) + the two colour cameras.
# usage: kitti.py <date> <drive> <frame indices> <output dir>
#   e.g. kitti.py 2011_09_26 0001 40,45,50,55 examples/datasets/kitti-tram
# Reads single files out of the public zips with HTTP range requests. Needs numpy and pillow.
import sys, os, io, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from httpzip import open_zip
from PIL import Image
DATE, DRIVE, IDX, OUT = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')], sys.argv[4]
K = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/'
cz = open_zip(f'{K}{DATE}_calib.zip')
def kv(name):
    d = {}
    for line in cz.read(f'{DATE}/{name}').decode().splitlines():
        k, _, v = line.partition(':')
        try: d[k] = np.array([float(x) for x in v.split()])
        except ValueError: pass
    return d
c2c, v2c, i2v = kv('calib_cam_to_cam.txt'), kv('calib_velo_to_cam.txt'), kv('calib_imu_to_velo.txt')
T = lambda R, t: np.r_[np.c_[R.reshape(3, 3), t.reshape(3, 1)], [[0, 0, 0, 1]]]
T_cam0_velo = T(v2c['R'], v2c['T']); T_velo_imu = T(i2v['R'], i2v['T'])
Rr = np.eye(4); Rr[:3, :3] = c2c['R_rect_00'].reshape(3, 3)
T_rect0_imu = Rr @ T_cam0_velo @ T_velo_imu
T_imu_rect0 = np.linalg.inv(T_rect0_imu)
cams = []
for i, nm in [(2, 'left'), (3, 'right')]:
    P = c2c[f'P_rect_0{i}'].reshape(3, 4); fx = P[0, 0]
    S = c2c[f'S_rect_0{i}']
    c_rect0 = np.array([-P[0, 3] / fx, -P[1, 3] / P[1, 1], -P[2, 3], 1.0])  # camera centre in rect cam0
    R = T_imu_rect0[:3, :3]; C = (T_imu_rect0 @ c_rect0)[:3]
    cams.append({"name": nm, "image": f"images/f0/{nm}.jpg", "width": int(S[0]), "height": int(S[1]),
                 "intrinsics": {"model": "pinhole", "fx": fx, "fy": P[1, 1], "cx": P[0, 2], "cy": P[1, 2], "distortion": [0, 0, 0, 0, 0]},
                 "extrinsics": {"type": "camera_to_world", "camera_frame": "opencv", "translation": [round(float(v), 6) for v in C], "rotation_matrix": [[round(float(v), 9) for v in r] for r in R]}})
z = open_zip(f'{K}{DATE}_drive_{DRIVE}/{DATE}_drive_{DRIVE}_sync.zip')
base = f'{DATE}/{DATE}_drive_{DRIVE}_sync/'
def oxts(i):
    v = [float(x) for x in z.read(f'{base}oxts/data/{i:010d}.txt').decode().split()]
    return v  # lat lon alt roll pitch yaw ...
lat0 = oxts(0)[0]; scale = np.cos(lat0 * np.pi / 180); er = 6378137.0
def imu_pose(i):
    lat, lon, alt, roll, pitch, yaw = oxts(i)[:6]
    t = np.array([scale * lon * np.pi * er / 180, scale * er * np.log(np.tan((90 + lat) * np.pi / 360)), alt])
    Rx = lambda a: np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = lambda a: np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rz = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return Rz(yaw) @ Ry(pitch) @ Rx(roll), t
frames, grounds = [], []
T_imu_velo = np.linalg.inv(T_velo_imu)
for k, i in enumerate(IDX):
    fname = f'f{k}'; R, t = imu_pose(i)
    fr = {"name": fname, "time": i / 10, "pose": pose_json(R, t), "images": {}}
    for cam, sub in [('left', 'image_02'), ('right', 'image_03')]:
        im = Image.open(io.BytesIO(z.read(f'{base}{sub}/data/{i:010d}.png')))
        fr["images"][cam] = f"images/{fname}/{cam}.jpg"; save_jpeg(im, os.path.join(OUT, fr["images"][cam]), None, quality=90)
    frames.append(fr)
    V = np.frombuffer(z.read(f'{base}velodyne_points/data/{i:010d}.bin'), dtype=np.float32).reshape(-1, 4)[:, :3].astype(float)
    P = V @ T_imu_velo[:3, :3].T + T_imu_velo[:3, 3]
    abc, n, N = fit_ground(P, zwin=(-2.5, 0.5)); grounds.append(abc[2])
    print(fname, i, 'ground z = %.3f x + %.3f y + %.3f (%d/%d)' % (*abc, n, N), 'pos', np.round(t - imu_pose(IDX[0])[1], 2))
g = float(np.median(grounds))
json.dump({"world_up": "z", "ground_height": ground_to_zero(cams, frames, round(g, 3)), "cameras": cams, "frames": frames}, open(os.path.join(OUT, 'calibration.json'), 'w'), indent=1)
print('ground', g, [c['extrinsics']['translation'] for c in cams])
