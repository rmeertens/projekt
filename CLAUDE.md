# CLAUDE.md

## Git workflow
- **Always commit and push directly to `main`.** Do not create feature branches or pull requests for this repo unless explicitly asked. `main` is what GitHub Pages serves at https://projekt.meertens.dev.
- If a session is set up with a different working branch, still push the finished work to `main` (`git push origin HEAD:main`), and keep the session branch in sync if one is required.

## Project
Static, build-free web app: project camera images onto the ground plane (2D bird's-eye + 3D), mark ground lines across cameras, measure alignment, tweak calibration and download it.

- `index.html`, `css/style.css`: page and styles.
- `js/camera.js`: camera models (OpenCV pinhole k1..k6/p1 p2, OpenCV fisheye / Kannala-Brandt), calibration parsing, nudges, and the format-preserving calibration writer. No DOM; runs in Node.
- `js/ground.js`: GLSL ground projection shader (generated per camera count).
- `js/io.js`: zip reader, folder drop, base64url + deflate-raw bundle encoding, image recompression.
- `js/app.js`: UI, three.js scene, annotator, share dialog, URL loading (`?config=`, `#b=`, `?demo`).
- `js/demo.js`: synthetic surround-view rig (left camera deliberately off by 1.5° yaw / 1° pitch).
- `examples/demo-rig/`: same rig as files, for `?config=examples/demo-rig/calibration.json&lines=lines.json`.
- `tools/make_link.py`: offline builder for `#b=` links.
- `vendor/`: three.js r187 + OrbitControls, loaded via an import map. Don't add a build step.

Conventions: world is z-up, ground is z = ground_height; internally cameras use the OpenCV optical frame and `cam.R` maps camera → world.

## Testing
- Serve with `python3 -m http.server 8000` and open `/?demo`. The demo should report 20 / 31 pairs in tolerance; nudging the left camera by yaw −1.5°, pitch +1° gives 31 / 31.
- Camera maths can be tested in Node by importing `js/camera.js` directly (round-trip project/unproject, `correctedCalibration` re-parse).
- Headless Chromium needs `--use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader` for WebGL.
