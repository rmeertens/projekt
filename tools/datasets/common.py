# Shared helpers for the dataset converters (quaternions, ground plane fit, JPEG export).
import numpy as np, json, os
from PIL import Image

def quat_to_R(w, x, y, z):
    n = np.sqrt(w*w+x*x+y*y+z*z); w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])

def R_to_quat(R):
    m = R; tr = m[0,0]+m[1,1]+m[2,2]
    if tr > 0:
        s = np.sqrt(tr+1)*2; w = s/4; x = (m[2,1]-m[1,2])/s; y = (m[0,2]-m[2,0])/s; z = (m[1,0]-m[0,1])/s
    elif m[0,0] > m[1,1] and m[0,0] > m[2,2]:
        s = np.sqrt(1+m[0,0]-m[1,1]-m[2,2])*2; w = (m[2,1]-m[1,2])/s; x = s/4; y = (m[0,1]+m[1,0])/s; z = (m[0,2]+m[2,0])/s
    elif m[1,1] > m[2,2]:
        s = np.sqrt(1+m[1,1]-m[0,0]-m[2,2])*2; w = (m[0,2]-m[2,0])/s; x = (m[0,1]+m[1,0])/s; y = s/4; z = (m[1,2]+m[2,1])/s
    else:
        s = np.sqrt(1+m[2,2]-m[0,0]-m[1,1])*2; w = (m[1,0]-m[0,1])/s; x = (m[0,2]+m[2,0])/s; y = (m[1,2]+m[2,1])/s; z = s/4
    q = np.array([w, x, y, z]); q = q if q[0] >= 0 else -q
    return [round(float(v), 9) for v in q]

def pose_json(R, t):
    return {"position": [round(float(v), 4) for v in t], "quaternion_wxyz": R_to_quat(R)}

def fit_ground(P, rmin=3.0, rmax=25.0, zwin=(-1.0, 1.0), iters=400, tol=0.05, seed=0):
    """RANSAC plane z = a x + b y + c on points in the vehicle frame (near z = 0)."""
    r = np.hypot(P[:, 0], P[:, 1])
    Q = P[(r > rmin) & (r < rmax) & (P[:, 2] > zwin[0]) & (P[:, 2] < zwin[1])]
    rng = np.random.default_rng(seed); best = None
    A = np.c_[Q[:, 0], Q[:, 1], np.ones(len(Q))]
    for _ in range(iters):
        idx = rng.choice(len(Q), 3, replace=False)
        try: abc = np.linalg.solve(A[idx], Q[idx, 2])
        except np.linalg.LinAlgError: continue
        inl = np.abs(A @ abc - Q[:, 2]) < tol
        if best is None or inl.sum() > best[1].sum(): best = (abc, inl)
    abc = np.linalg.lstsq(A[best[1]], Q[best[1], 2], rcond=None)[0]
    return abc, int(best[1].sum()), len(Q)

def save_jpeg(src, dst, width, quality=85):
    im = Image.open(src) if isinstance(src, str) else src
    im = im.convert('RGB')
    if width and im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    im.save(dst, quality=quality, optimize=True, progressive=True)
    return im.size

def ground_to_zero(cams, frames, g, move_poses=True):
    """Move the rig's origin straight down onto the ground (g = ground height in the rig frame),
    so the calibration can say ground_height 0: cameras go up by -g, and every frame pose moves
    to the new origin. move_poses=False for odometry without height (nuScenes, where g is mm)."""
    for c in cams:
        c["extrinsics"]["translation"][2] = round(c["extrinsics"]["translation"][2] - g, 6)
    def shift(p):
        w, x, y, z = p["quaternion_wxyz"]
        up = np.array([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)])
        p["position"] = [round(float(v), 4) for v in np.array(p["position"]) + g * up]
    for f in frames if move_poses else []:
        if "pose" in f: shift(f["pose"])
        for p in f.get("camera_poses", {}).values(): shift(p)
    return 0
