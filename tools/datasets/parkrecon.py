# ParkRecon3D (underground car park, four surround-view fisheyes) -> Projekt calibration.json + images.
# usage: parkrecon.py <data zip> <image index> <output dir>
#   e.g. parkrecon.py data1 540 examples/datasets/parkrecon-garage
# One moment only: the dataset has wheel and IMU data but no poses, so there are no frames.
# Reads single files out of the public zip with HTTP range requests. Needs numpy and pillow.
import sys, os, io, json, urllib.request, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from httpzip import open_zip
from PIL import Image
DATA, IDX, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
URL = 'https://huggingface.co/datasets/pipa83165/ParkRecon3D/resolve/main/'
st = json.load(urllib.request.urlopen(URL + 'stitch.json'))
z = open_zip(f'{URL}{DATA}.zip')
stamp = sorted(os.path.basename(n) for n in z.namelist() if n.startswith(f'{DATA}/Camera0/Data/Image/') and n.endswith('.jpg'))[IDX]
# stitch.json: vehicle (x right, y forward, z up, on the floor) -> camera, [R | t]; Projekt: x forward, y left
A = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
cams = []
for c in sorted(st['camParams'], key=lambda c: ['front', 'left', 'right', 'back'].index(c['camInfo'])):
    E = np.array(c['Extrinsics']).reshape(3, 4); R = A @ E[:, :3].T; C = A @ (-E[:, :3].T @ E[:, 3])
    k = c['oriIntrinsics']; nm = c['camInfo']
    im = Image.open(io.BytesIO(z.read(f"{DATA}/Camera{c['camId']}/Data/Image/{stamp}")))
    save_jpeg(im, os.path.join(OUT, f'images/{nm}.jpg'), None, quality=88)
    cams.append({"name": nm, "image": f"images/{nm}.jpg", "width": im.width, "height": im.height,
                 "intrinsics": {"model": "fisheye", "fx": k[0], "fy": k[4], "cx": k[2], "cy": k[5], "distortion": c['Distortion']},
                 "extrinsics": {"type": "camera_to_world", "camera_frame": "opencv", "translation": [round(float(v), 6) for v in C], "rotation_matrix": [[round(float(v), 9) for v in r] for r in R]}})
    print(nm, stamp, 'at', np.round(C, 3))
json.dump({"world_up": "z", "ground_height": 0, "cameras": cams}, open(os.path.join(OUT, 'calibration.json'), 'w'), indent=1)
