# nuScenes · Boston Seaport (scene-0103)

Six cameras, five keyframes (0.5 s apart, ~4 m each) from **nuScenes v1.0-mini**, scene-0103 (keyframes 4–8): a crosswalk ahead of the front camera in the first frame and behind the back camera in the last, double yellow centre line.

- Images downscaled from 1600×900 to 960×540 (the calibration keeps the 1600×900 intrinsics; the app rescales).
- Extrinsics: `calibrated_sensor` (camera → ego vehicle). Images are already undistorted.
- Frames: the ego pose at the lidar keyframe; `camera_poses` holds the ego pose at each camera's own timestamp (they differ by up to ~40 ms, ~35 cm at this speed).
- `ground_height`: median of a RANSAC plane fitted to the lidar sweeps (vehicle frame).

Built with `python3 tools/datasets/nuscenes.py <cache> scene-0103 4,5,6,7,8 examples/datasets/nuscenes-boston 960`.

**Source and license**: nuScenes by Motional, https://www.nuscenes.org, released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and the [nuScenes terms of use](https://www.nuscenes.org/terms-of-use). Non-commercial use only. This excerpt (downscaled images, converted calibration) is shared under the same license.
Caesar et al., "nuScenes: A multimodal dataset for autonomous driving", CVPR 2020.
