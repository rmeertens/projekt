# Projekt

Project your camera images onto the ground plane and check whether ground lines line up between cameras.

Live at **https://projekt.meertens.dev** (static site, everything runs in the browser, nothing is uploaded; the live site counts visits and feature use with Google Analytics, never the data).

## What it does

The page has six tabs (keys `1`–`6`): **Data** (the start page: what Projekt does, the demos, loading files, MCAP recordings or a URL, and the calibration JSON editor), **Preview** (the ground projection in 2D/3D, blend modes, fade from camera A to B, *Compare → initial calibration* to fade or difference the calibration as loaded against the adjusted one, a *Lines* toggle (`L`) to hide the marked lines; ⛶ or `F` shows a view full screen), **Lines** (mark lines in the camera images and pair them across cameras in the *Line pairs* table), **Align** (the alignment table, auto-propose, auto-calibrate, auto-align), **Texture** (outline a piece of flat road in the 2D view, then *Align on texture* turns the unlocked cameras until the road texture inside the outline matches between cameras) and **Settings** (view options, pass thresholds, line detection parameters with a live preview of the detected edges: four detection methods, oriented Hough transform, LSD-style region growing, EDLines-style edge chains and RANSAC, and a *paint stripes only* filter).

- Every ground pixel is projected into each camera on the GPU (pinhole/OpenCV or fisheye/Kannala-Brandt) and the images are blended into a **2D bird's-eye view** and a **3D view** with camera frustums.
- Blend modes: feathered average, tinted per camera, checkerboard, nearest camera, difference A vs B (red/cyan shows misalignment), difference over all overlaps (every place two or more cameras see the ground: grey where they agree, a camera's own colour where only it sees paint; most rigs overlap only pairwise), fade A ↔ B (slider or Play: anything that moves is misaligned).
- **Line alignment check**: mark the same painted line (same label) in two or more images; the tool reports angle and offset between their ground projections, with pass/fail thresholds.
- **Faster marking**: *⚡ Find all lines* (Lines tab; *Auto-propose lines* in the Align tab) finds straight light/dark edges (both sides of each painted line) in each camera's ground projection, refines them sub-pixel in the original image and pairs those seen by two or more cameras; *✎ Draw line* lets you drag a line in the bird's-eye view, which is added to every camera that sees it and snapped to the nearest edge (the same side in every camera). Images can be shown raw or **rectified** (undistorted, toggle or `R`). Lines drawn in the image also snap to edges; every drag adds a new line (labelled like another camera's line on the same paint, else with the next free label), so you can mark several in a row (⌘Z / Ctrl+Z undoes any line change, ⇧⌘Z / Ctrl+Y redoes; after drawing, a *Same line as L3?* bar pairs the new line with a nearby line of another camera in one click or Enter); click a line (in the image, the 2D/3D view or the table) to rename, snap, adjust its ends, move (Alt-drag), nudge or delete it. **Pairing** lines across cameras: the selected line's bar lists the closest lines of other cameras (one click pairs, *Unpair* splits); or click another camera's dashed line in the image while a line is selected; or Shift-click a line in the 2D/3D view to give it the selected line's label.
- **Show / hide cameras** individually, all at once, or just one (the *only* button on a camera, or Alt-click its box; *all* brings the others back); hidden cameras' lines are left out of the views, the table and auto-calibration.
- **Line tools** (Lines tab): *⬚ Select* (`V`) clicks a line or drags a box around several (Shift adds) to move or delete them together; *✎ Draw* (`D`) adds a line with every drag; *⌫ Erase* (`E`) deletes the line you click or every line you drag across. All of it can be undone.
- **Ground points** (*⌖ Find points* in the Lines tab, *Auto-detect points* in the Align tab): instead of lines, corners on the road (paint corners, dash ends, cracks, manhole covers) that two or more cameras or frames see. They are found in each camera's ground projection (Shi-Tomasi corners) and matched by how the ground around them looks (normalised cross-correlation of a 30 cm patch, mutual best match); for each pair of cameras only the matches that agree on one small rigid motion are kept (RANSAC), which drops repeated patterns such as crosswalk stripes. They are added as *pt 1, pt 2…* (a dot in the 2D/3D views, a ring in the image) and Auto-calibrate fits them like lines, as points (a point also pairs with a line of the same label). *Auto-align uses points too* adds them to every Auto-align round. Points pin down what lines along the road cannot: the offset along the line. On the synthetic demo, points alone recover the left camera's error (yaw −1.50°, pitch +1.00°); on the real clips most matches are between frames, and their offsets show the vehicle poses more than the cameras.
- **Auto-calibrate / Auto-align** (Align tab): pick the reference by making cameras *fixed* (🔒) or *adjusted* (↻). *Auto-calibrate* uses the lines that are already paired (same label in two or more cameras) and turns the adjusted cameras (yaw/pitch/roll by default, optionally x/y/z) until those lines coincide on the ground, with a robust least-squares fit; the lines are not changed. *Auto-align ⟳* needs no lines: it finds and pairs painted lines itself, auto-calibrates, and repeats three times with a tighter pairing distance (40 → 20 → 10 cm). Far lines are softer priors: a line's allowed offset grows with its distance from the camera (×2 at *Far lines* = 10 m, ×5 at 20 m, like the ground size of a pixel), both in the pass check and in the fit, so a line 20 m away still pulls the cameras into agreement but is not asked to be centimetre precise. *Before / After* (in the *Cameras adjusted* bar on the left, key B) switches the whole app between the calibration as loaded and the adjusted one. *Undo calibration* puts the cameras back; *Only find lines* (Auto-propose) adds the auto lines without moving cameras. `?lock=front,rear` fixes cameras from the URL. *Auto-align* first matches the road texture each adjusted camera sees against the other cameras' (`js/direct.js`), which recovers errors of a few degrees before any line is paired.
- **Sequences** (several shots while driving, with odometry): add a `frames` list to the calibration, one entry per moment with the vehicle pose and that moment's images (below). The camera calibration stays relative to the vehicle; each frame places the whole rig with its pose. Step through frames with ◀ ▶ or `[` `]` (the views move along), see all frames projected at once (*All frames* in the Preview tab: with good calibration and odometry the paint stays sharp, blur or doubling shows the error; *Tinted* colours each frame), compare two frames (*Compare → frame*: fade or difference between the two surround views, all cameras at once), and mark or auto-find lines in any frame. Each frame projects onto the road under the vehicle (*Ground in a sequence* in Settings: one surface along the path, built from every frame's tilted ground plane; each frame's own plane; or one flat plane), so a climbing or banked road does not shift paint between frames: lines of the same paint in different frames pair like lines of different cameras, also for the same camera, so auto-calibration and auto-align use every frame. Try the *Sequence* demo on the Data tab (`?demo=seq`).
- **MCAP recordings** (ROS 1, ROS 2, Foxglove protobuf/JSON; zstd, lz4 or uncompressed chunks): drop a `.mcap` file and pick the topics. Each image topic (`CompressedImage`, `Image`, `RawImage`, and Foxglove `CompressedVideo` in h264, h265, vp9 or av1) becomes a camera, its `camera_info` / Foxglove `CameraCalibration` gives the intrinsics (plumb_bob / rational_polynomial → OpenCV pinhole, equidistant / kannala_brandt → fisheye), `/tf_static` the camera mounts on the vehicle frame (`base_link` by default; the ground height comes from `base_footprint` if there is one), and `/tf` the odometry (`map` / `odom`), looked up at every camera's own timestamp. Pick how many moments to take; with an index only the chunks around those moments are read, so multi-GB recordings are fine. A video frame is decoded in the browser (WebCodecs) from the last keyframe before it, so only that stretch is read; H.265 needs a browser with HEVC decoding (Chrome or Edge on macOS / Windows with hardware support, Safari). The result is an ordinary calibration with frames, so *Download* gives you a calibration JSON for it. `tools/datasets/make_mcap.py` writes the dataset excerpts as MCAP (the nuScenes one is `examples/datasets/nuscenes-boston/nuscenes-boston.mcap`, also the *sample recording* on the Data tab).
- **Adjust** each camera's yaw/pitch/roll/xyz and fx/fy/cx/cy with sliders, then **download the calibration** with the changes written back in your own format (matrix stays a matrix, quaternion a quaternion, rpy stays rpy, K stays K).

## Demos

*Demos* (top right) opens a synthetic surround-view rig (left camera deliberately 1.5° / 1° off; `?demo`), the same rig driving (`?demo=seq`), and short excerpts of open driving datasets, each with several cameras and several frames with odometry, converted by the scripts in [`tools/datasets/`](tools/datasets/) and stored in [`examples/datasets/`](examples/datasets/):

| Demo | Link | Cameras | Frames | Source / license |
|---|---|---|---|---|
| nuScenes · Boston | `?demo=nuscenes` | 6 pinhole (undistorted) | 5, 0.5 s apart, per-camera poses | nuScenes v1.0-mini scene-0103, CC BY-NC-SA 4.0 |
| Argoverse 2 · crosswalk | `?demo=argoverse2` | 7 ring cameras (pinhole, images already undistorted) | 4, per-camera poses | Argoverse 2 Sensor, val log 1f434d15, CC BY-NC-SA 4.0 |
| KITTI · stereo | `?demo=kitti` | 2 colour cameras (rectified) | 4, OXTS poses | KITTI raw 2011_09_26_drive_0001, CC BY-NC-SA 3.0 |
| KITTI-360 · stereo + fisheyes | `?demo=kitti360` | 2 front cameras (rectified), 2 side fisheyes (180°) | 4, GPS/IMU poses | KITTI-360 2013_05_28_drive_0003, CC BY-NC-SA 3.0 |
| PandaSet · San Francisco | `?demo=pandaset` | 6 pinhole | 4, per-camera poses | PandaSet sequence 011, CC BY 4.0 |
| Tokyo · Takanawadai | `?demo=tokyo` | 5 ring cameras of a 360° head (portrait) | 4 | Dynamic Map Platform Hard Intersection samples, CC BY 4.0 |
| ParkRecon3D · car park | `?demo=parking` | 4 surround-view fisheyes (190°) | 1 | ParkRecon3D data1, Apache-2.0 |

The nuScenes, Argoverse 2, KITTI and KITTI-360 excerpts are for non-commercial use only; PandaSet, Tokyo and ParkRecon3D allow commercial use with attribution (see the README in each folder). Ground heights come from a plane fitted to each dataset's lidar; projecting that lidar through the converted calibrations lands on the right pixels in every camera.

Expect real data to miss the synthetic demo's 5 cm / 1° tolerance with the published calibrations: roads have camber and slopes (1–3 % in these clips) that a single flat ground plane ignores, far-away paint is only a few pixels wide, and cameras on a moving car are not triggered at the same instant. KITTI's stereo pair agrees to about 5 cm / 0.2° and Argoverse 2 neighbours to about 4 cm / 1°; nuScenes neighbours, which overlap only at the image edges, to roughly 10–25 cm / 2° (the same nuScenes camera also disagrees with itself by about 16 cm between frames, which points at the road's slope or the vehicle poses rather than the cameras). Adjust *Max range* and tolerances in Settings, or use the demos to see how *Auto-align* behaves on real images.

## Starter kit

[Download `projekt-starter-kit.zip`](https://projekt.meertens.dev/examples/projekt-starter-kit.zip): example images, `calibration.json`, `lines.json`, a README explaining every field, `reference/all_formats.json` (one camera written in every supported convention) and `tools/make_link.py`. Drop the zip or the unzipped folder onto the page, then replace the images and calibration with your own. The source is in [`examples/starter-kit/`](examples/starter-kit/).

## Three ways to load data

1. **Upload**: drop images + calibration JSON, a folder, a `.zip`, or a bundle JSON. Nothing is uploaded anywhere.
2. **From a URL**: `https://projekt.meertens.dev/?config=<url>` fetches a calibration JSON (relative `image` paths are fetched next to it), a bundle JSON or a `.zip`. Extras: `&lines=<url>`, `&image=<url>` (repeatable), `&blend=`, `&range=`, `&layout=2d|3d|split`, `&up=x|y`, `&ground=`, `&a=<cam>&b=<cam>`. The host must allow CORS (raw.githubusercontent.com does).
   Example: [`?config=examples/starter-kit/calibration.json&lines=lines.json`](https://projekt.meertens.dev/?config=examples/starter-kit/calibration.json&lines=lines.json)
3. **Inside the link**: `#b=<base64url(deflate-raw(bundle JSON))>`. Build it in the app (*Share / download*) or with `tools/make_link.py calibration.json images... --max-width 480`.

### Limits for links with embedded data

- The data sits after `#`, which is never sent to the server, so only browser limits apply: **Chrome/Edge 2 MB, Firefox 1 MB**.
- Chat apps are stricter: Slack caps messages at 40,000 characters.
- Link length ≈ 1.2–1.35 × the compressed image bytes. On the demo (five 960×640 images): WebP 480 px q0.6 → 34 k characters, 320 px greyscale q0.5 → 18 k, 160 px greyscale → 8.6 k, calibration + lines only → 1.3 k. Real photos are larger; the dialog shows the exact size.
- To shrink: lower the max width first, then quality, then greyscale; WebP is ~1.7× smaller than JPEG. Intrinsics and line coordinates are rescaled automatically.

### Bundle format

```json
{
  "calibration": { "cameras": [ ... ] },
  "images": { "front.jpg": "data:image/jpeg;base64,...", "left.jpg": "left.jpg" },
  "lines": [ { "camera": "front", "label": "L1", "a": [100, 200], "b": [300, 220] } ],
  "settings": { "blend": "tinted", "maxRange": 15 }
}
```

The calibration format is documented under "How it works" in the app; `examples/starter-kit/calibration.json` is a complete example.

### Sequences (frames with odometry)

```json
{
  "cameras": [ { "name": "front", "image": "t0/front.jpg", "extrinsics": { ... camera -> vehicle ... }, ... } ],
  "frames": [
    { "name": "t0", "pose": { "position": [0, 0, 0], "yaw_deg": 0 },  "images": { "front": "t0/front.jpg", "left": "t0/left.jpg" } },
    { "name": "t1", "pose": { "position": [2.0, 0.1, 0], "yaw_deg": 2.5 }, "images": { "front": "t1/front.jpg", "left": "t1/left.jpg" } }
  ]
}
```

- The cameras' extrinsics are relative to the vehicle (rig). Each frame's `pose` maps vehicle → world (odometry), as a 4×4 `matrix`, or `position` plus any rotation the extrinsics accept (`quaternion_wxyz`, `rpy_deg`, `rotation_matrix`, ...) or just `yaw_deg`; `"type": "world_to_rig"` for the inverse. Axes follow `world_up`.
- Cameras that fire at slightly different times can each get their own vehicle pose in a frame: `"camera_poses": { "front": { ...pose... }, "back": { ... } }` (the odometry at that camera's timestamp); cameras not listed use `pose`.
- Poses are made relative to the first frame, so odometry in any world (even UTM) works; the ground is `z = ground_height` in the first frame's vehicle frame.
- `images` maps camera → file, matched by path (`t1/front.jpg`), so every frame can use the same file names in its own folder. Drop the whole folder or a zip.
- Lines carry the frame they were marked in: `{ "camera": "front", "frame": "t1", "label": "L1", "a": [...], "b": [...] }` (no `frame`: the first one).
- Downloads and share links keep the frames; a shared link includes every frame's images.

## Development

No build step. Serve the folder with any static server:

```
python3 -m http.server 8000
```

three.js r187 is vendored in `vendor/` (MIT, see `vendor/three-LICENSE`). The optional XFeat ground-point detector uses ONNX Runtime Web 1.19.2 (`vendor/ort/`, MIT, see `vendor/ort-LICENSE`) and the XFeat weights (`models/xfeat-detect.onnx`, Apache-2.0, see `models/xfeat-LICENSE`; exported by `tools/export_xfeat.py`); both load only when that detector is chosen.

## Hosting

GitHub Pages, "Deploy from a branch" → `main` / root. The `CNAME` file sets the custom domain; DNS needs a `CNAME` record `projekt` → `rmeertens.github.io`.
