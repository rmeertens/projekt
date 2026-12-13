# Argoverse 2 · crosswalk (Washington, D.C.)

Seven ring cameras, ten frames from the **Argoverse 2 Sensor Dataset**, validation log `1f434d15-8745-3fba-9c3e-ccb026688397`, one per second from 4.5 to 13.5 s after the start: the car waits at a crosswalk, then drives over it.

- Images downscaled to half size (1024×775; the front centre camera is portrait, 775×1024). The calibration keeps the full-resolution intrinsics. The released images are already distortion-free, so the calibration has no distortion: the k1, k2, k3 in `intrinsics.feather` are not applied (the official av2 API projects with K alone too, and straight edges in these images are straightest without them).
- Extrinsics: `egovehicle_SE3_sensor` (camera → ego vehicle, origin at the rear axle).
- Frames: `city_SE3_egovehicle` at the front centre camera's timestamp; `camera_poses` holds the pose interpolated at each camera's own timestamp (~45 ms spread).
- `ground_height` is 0: the rig's origin is moved straight down onto the road (the dataset's vehicle origin sits above it), using the median of a RANSAC plane fitted to the lidar sweeps (`ground_to_zero` in `tools/datasets/common.py`).

Built with `python3 tools/datasets/av2.py val/1f434d15-8745-3fba-9c3e-ccb026688397 5,7.5,9.5,11 examples/datasets/argoverse2-crosswalk 0.5`.

**Source and license**: Argoverse 2 by Argo AI, https://www.argoverse.org, released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and the [Argoverse terms of use](https://www.argoverse.org/about.html#terms-of-use). Non-commercial use only. This excerpt (downscaled images, converted calibration) is shared under the same license.
Wilson et al., "Argoverse 2: Next Generation Datasets for Self-Driving Perception and Forecasting", NeurIPS Datasets and Benchmarks 2021.
