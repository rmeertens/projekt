# CLAUDE.md

## Git workflow
- **Always commit and push directly to `main`.** Do not create feature branches or pull requests for this repo unless explicitly asked. `main` is what GitHub Pages serves at https://projekt.meertens.dev.
- If a session is set up with a different working branch, still push the finished work to `main` (`git push origin HEAD:main`), and keep the session branch in sync if one is required.

## Project
Static, build-free web app: project camera images onto the ground plane (2D bird's-eye + 3D), mark ground lines across cameras, measure alignment, tweak calibration and download it.

- `index.html`, `css/style.css`: page and styles.
- `js/camera.js`: camera models (OpenCV pinhole k1..k6/p1 p2, OpenCV fisheye / Kannala-Brandt), calibration parsing, nudges, and the format-preserving calibration writer. No DOM; runs in Node.
- `js/lines.js`: edge detection on per-camera ground rasters (Sobel + NMS with dark→light normals, then one of four line searches chosen by `det.method` in `detectLines`: orientation-aware Hough (default), LSD-style region growing, EDLines-style edge chains, RANSAC; the local ones end in `finish` (collinear merge + Hough-like refit); optional `paintStripes` filter), sub-pixel refinement in the original image, BEV-line snapping (same edge polarity in every camera), cross-camera matching. No DOM except `imageRGBA`.
- `js/optimize.js`: auto-calibration (Levenberg-Marquardt, Huber loss) of unlocked cameras' nudges so same-label lines coincide. No DOM.
- `js/ground.js`: GLSL ground projection shader (generated per camera count).
- `js/io.js`: zip reader, folder drop, base64url + deflate-raw bundle encoding, image recompression.
- `js/app.js`: UI, three.js scene, annotator, share dialog, URL loading (`?config=`, `#b=`, `?demo`, `?tab=`). The main area has four tabs (Preview, Lines, Align, Settings) that show different panels of one CSS grid (`body.tab-*` classes in `css/style.css`); line detection parameters live in `state.settings.det` (`DET_FIELDS`, stored in localStorage).
- `examples/datasets/<name>/`: excerpts of open datasets (nuScenes, Argoverse 2, KITTI; CC BY-NC-SA, README with source in each) as calibration.json + frames + images, listed in `DEMOS` in `js/app.js` (`?demo=nuscenes|argoverse2|kitti`). Rebuilt by the scripts in `tools/datasets/` (see its README); they fetch the public files over HTTPS.
- `js/demo.js`: synthetic surround-view rig (left camera deliberately off by 1.5° yaw / 1° pitch).
- `examples/starter-kit/`: the downloadable starter kit (same rig as the demo, as files + README). Also used by `?config=examples/starter-kit/calibration.json&lines=lines.json`.
- `examples/projekt-starter-kit.zip`: built from the folder above. **After changing the kit, `tools/make_link.py` or the calibration format, rebuild it**: `node tools/build_format_reference.mjs && python3 tools/build_starter_kit.py`, and commit the zip.
- `tools/make_link.py`: offline builder for `#b=` links.
- Analytics: `index.html` loads Google Analytics (`G-XXWYNZC7YH`, the meertens.dev property) only on `*.meertens.dev`, with a `page_location` that leaves out `#b=` data and `?config=`/`?image=`/`?lines=` values; `track(name, params)` in `js/app.js` sends usage events (load_data, open_demo, find_lines, auto_calibrate, auto_align, download_calibration). Never send images, calibration, lines or URLs.
- `vendor/`: three.js r187 + OrbitControls, loaded via an import map. Don't add a build step.

Conventions: world is z-up, ground is z = ground_height; internally cameras use the OpenCV optical frame and `cam.R` maps camera → world.

Sequences: an optional `frames` list in the calibration gives per-frame rig → world poses (odometry) and images (`parseFrames` in `js/camera.js`, made relative to the first frame). `cam.rigR`/`cam.rigC` are the nudged pose on the rig, `cam.framePose` the current frame, `cam.R`/`cam.C` their composition (`applyNudge`). In `js/app.js`, `state.frames` always has at least one (implicit) frame, `state.frame` is the current one; lines have an optional `frame` name and are unique per (camera, frame, label) (`sameSlot`, `isActiveSlot`, `frameIdx`, `camAt(c, k)` for a camera posed in another frame). `?demo=seq` loads a 6-frame demo; `state.cmpFrame` drives the Preview's frame comparison and `state.cmpCalib` its initial-vs-adjusted calibration comparison (`initialCam`: zero nudges); both use shader groups (`uGroups`, `cmpFrames()` / `comparing()`, up to `MAX_INST` instances). Ground in sequences (`groundOpts`, `groundFor` / `groundOf`, `pathZ`, `rayToGround` in `js/camera.js`): `state.settings.groundMode` 'auto' (default: 'rig' if `parseFrames` flags `noHeight`, else 'path'), 'path' (one surface: each frame's rig ground plane, blended along the path; `setGroundPath`), 'rig' (each frame's own plane), 'flat'. Everything that maps pixels ↔ ground goes through it: `pixelToGround`, `groundRaster` / `refineInImage`, the optimizer's `groundPoint`, the shader (`uPlane`, `uPath`, `uPathPl`), and in `js/app.js` `gp(cam, x, y)`, `rayGround`, `placeGround` (mesh and grid follow the current frame's ground). Measured cross-frame line agreement: KITTI 3.3 cm median with 'path' (7 cm 'rig', 4 cm 'flat'); Argoverse 2 path ≈ flat ≈ 4 cm; nuScenes (ego z is always 0) best with 'rig'. `state.settings.previewLines` (`L`) hides lines in the Preview tab only. `state.allFrames` (*All frames*) bakes every shown camera in every frame into a half-float ground mosaic (`bakeAllFrames`: passes of `MAX_INST` with the `accum` variant of the ground shader, shown by `createMosaicMaterial`; rebaked before the next render when `bakeDirty`).

## Testing
- Serve with `python3 -m http.server 8000` and open `/?demo` (the Align tab, `/?demo&tab=align`, shows the table). The demo should report 20 / 31 pairs in tolerance; nudging the left camera by yaw −1.5°, pitch +1° gives 31 / 31.
- Sequence demo `/?demo=seq&tab=align` (6 frames, images rendered in Web Workers, `js/demo-worker.js`): 797 / 1160 pairs; locking all but `left` and *Auto-calibrate* gives 1160 / 1160 (left yaw −1.50°, pitch +1.00°).
- Auto-align (`autoAlign` in `js/app.js`) puts back and holds any camera whose correction exceeds `ALIGN_MAX_DEG` / `ALIGN_MAX_M` (5° / 0.5 m) in a round: on real data, wrong auto pairs otherwise turn weakly constrained cameras by tens of degrees.
- Auto features on the demo: lock all cameras except `left`, then *Auto-calibrate* with the demo lines gives 31 / 31 (left yaw ≈ −1.5°, pitch ≈ +1°); *Auto-align ⟳* from no lines recovers left to within ~0.01° (RMS ≈ 1 cm). Snapped BEV lines land within ~1.5 cm of the true paint edge.
- `js/demo.js` anti-aliases per axis (pixel footprint along x and y) so edges are as sharp as a real camera's; after changing the renderer, regenerate `examples/starter-kit/images/*.jpg` from `?demo` (JPEG q0.9) and rebuild the kit zip.
- Camera maths can be tested in Node by importing `js/camera.js` directly (round-trip project/unproject, `correctedCalibration` re-parse).
- Headless Chromium needs `--use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader` for WebGL.
