# Projekt starter kit

A complete example rig for https://projekt.meertens.dev. Get it working with the files as they are, then swap in your own images and calibration.

```
projekt-starter-kit/
├── calibration.json          ← intrinsics + extrinsics of every camera (edit this)
├── images/                   ← one image per camera (replace these)
│   ├── front.jpg  rear.jpg  left.jpg  right.jpg  front_narrow.jpg
├── lines.json                ← optional: ground lines already marked in the images
├── reference/all_formats.json← the same camera written in every supported convention
└── tools/make_link.py        ← optional: turn the kit into a shareable link
```

## 1. Try it

Drag the **zip file** (or the unzipped folder) onto https://projekt.meertens.dev. You get five cameras, the ground projection in 2D and 3D, and a table comparing ground lines between cameras.

The `left` camera is deliberately **off by 1.5° yaw and 1° pitch**: its lines don't line up with the other cameras. Open *Cameras → left → Adjust*, set **yaw −1.5** and **pitch 1**, and every row turns green. Then *Download calibration* gives you the corrected file.

Or let the tool find it: click the 🔒 of every camera except `left` (those are the ones you trust), then, in the *Align* tab, *Auto-calibrate* (uses the lines in `lines.json`) or *Auto-align ⟳* (finds the painted lines itself). *Undo* puts it back.

## 2. Use your own rig

1. **Images**: put one image per camera in `images/`. Any of jpg/png/webp works, at any resolution.
2. **Calibration**: edit `calibration.json`. Keep one entry per camera, with:
   - `name`: any unique name.
   - `image`: the file name of that camera's image, e.g. `images/cam0.jpg`. If no file name matches, images are assigned to cameras in order.
   - `width`, `height`: the resolution the **intrinsics were calibrated at**. If your image has a different size, the intrinsics are scaled to fit, so you can use downscaled images.
   - `intrinsics`: the camera model and its parameters (see below).
   - `extrinsics`: where the camera is and which way it points (see below).
3. **Lines**: delete `lines.json` (its pixel coordinates belong to the demo images). Mark your own lines in the app, then use *Save lines* to keep them.
4. Drop the folder (or a zip of it) onto the page. Problems are listed under the calibration editor and next to each camera.

### World frame

- **Z is up** (set `"world_up": "y"` or `"-y"` at the top level for a y-up world), and the units are **metres**.
- The ground is the plane `z = ground_height` (top-level key, default 0). If your vehicle origin is at the rear axle, ground height is usually negative, e.g. `-0.35`.

### Intrinsics

| model | parameters | distortion |
|---|---|---|
| `"pinhole"` (OpenCV, a.k.a. plumb_bob / radtan) | `fx fy cx cy` or `K` | `[k1, k2, p1, p2, k3, k4, k5, k6]`, any prefix |
| `"fisheye"` (OpenCV fisheye, a.k.a. Kannala-Brandt / equidistant) | `fx fy cx cy` or `K` | `[k1, k2, k3, k4]` |

`K` can be nested `[[fx,0,cx],[0,fy,cy],[0,0,1]]` or flat with 9 numbers. Kalibr's `"intrinsics": [fx, fy, cx, cy]` also works. Optionally set `max_fov_deg` to ignore rays far off the optical axis (default 85° for pinhole, 100° for fisheye).

### Extrinsics

- `type`:
  - `"camera_to_world"` (default): the pose of the camera in the world, i.e. the camera position plus its orientation.
  - `"world_to_camera"`: the usual OpenCV `[R|t]`, as returned by `solvePnP`.
- `camera_frame`:
  - `"opencv"` (default): x right, y down, z forward (the optical frame).
  - `"ros"`: x forward, y left, z up (the camera body frame).
- The transform itself is one of:
  - a 4×4 (or 3×4) `"matrix"`, or
  - `"translation": [x, y, z]` plus one rotation: `rotation_matrix`, `quaternion_wxyz`, `quaternion_xyzw`, `rpy_deg` / `rpy_rad` (roll, pitch, yaw with R = Rz·Ry·Rx), or `rotation_vector`.

Not sure which convention your data uses? `reference/all_formats.json` describes **one** camera in all of them. Load it in the app and all seven frustums land on top of each other, then copy the entry whose form matches what you have.

**Quick sanity check**: switch on *ground grid in images* (Settings tab). The grid lines must lie flat on the road in every image. If they are upside down, mirrored or pointing at the sky, the camera frame or the extrinsics type is wrong.

### Sequences (several shots with odometry)

Recorded while driving? Keep one set of extrinsics per camera **relative to the vehicle**, and add a `frames` list with the vehicle pose (vehicle → world, from odometry) and that moment's images:

```json
"frames": [
  { "name": "t0", "pose": { "position": [0, 0, 0], "yaw_deg": 0 },     "images": { "front": "t0/front.jpg", "rear": "t0/rear.jpg" } },
  { "name": "t1", "pose": { "position": [2.0, 0.1, 0], "yaw_deg": 2.5 }, "images": { "front": "t1/front.jpg", "rear": "t1/rear.jpg" } }
]
```

Cameras that fire at slightly different times can each get the pose at their own timestamp with `"camera_poses": { "front": { ... } }` (others use `pose`). `pose` takes a 4×4 `matrix`, or `position` plus any rotation listed above (or just `yaw_deg`). Poses are taken relative to the first frame, so any odometry origin works. Images are matched by path, so each frame can have its own folder with the same file names. In the app, step through frames with ◀ ▶ (or `[` `]`), project all frames at once with *All frames* or compare two with *Compare* in the Preview tab, and mark lines in any frame: the same paint in two frames pairs like two cameras. The *demo sequence* link on the page (`?demo=seq`) shows a 6-frame example.

## 3. Share it

- **Hosted**: put the folder anywhere that serves files with CORS (e.g. a GitHub repo) and open
  `https://projekt.meertens.dev/?config=https://raw.githubusercontent.com/<you>/<repo>/main/calibration.json&lines=lines.json`
- **Self-contained link**: *Share / download* in the app, or
  `python3 tools/make_link.py calibration.json images/*.jpg --lines lines.json --max-width 480`
  (pip install pillow to shrink the images; links up to ~40,000 characters paste fine into chat apps).
