# Projekt

Project your camera images onto the ground plane and check whether ground lines line up between cameras.

Live at **https://projekt.meertens.dev** (static site, everything runs in the browser, nothing is uploaded).

## What it does

- Load camera images plus a calibration JSON with intrinsics (pinhole/OpenCV or fisheye/Kannala-Brandt) and extrinsics.
- Every ground pixel is projected into each camera on the GPU and the images are blended into a **2D bird's-eye view** and a **3D view** (with camera frustums).
- Blend modes: feathered average, tinted per camera, checkerboard, nearest camera, and difference A vs B (red/cyan shows misalignment).
- **Line alignment check**: mark the same painted line (same label) in two or more camera images. The tool projects each one to the ground and reports the angle and perpendicular offset between them, with pass/fail thresholds. Other cameras' lines are reprojected (dashed) into the current image.
- **Nudge** yaw/pitch/roll/xyz per camera to fix the misalignment, then **Export corrected** calibration in your original conventions.
- **Load demo** renders a synthetic surround-view rig (4 fisheye + 1 pinhole) whose left camera is off by 1.5° yaw and 1° pitch.

See "How it works" in the app for the calibration JSON format.

## Development

No build step. Serve the folder with any static server:

```
python3 -m http.server 8000
```

three.js r187 is vendored in `vendor/` (MIT, see `vendor/three-LICENSE`).

## Hosting

GitHub Pages, "Deploy from a branch" → `main` / root. The `CNAME` file sets the custom domain; DNS needs a `CNAME` record `projekt` → `rmeertens.github.io`.
