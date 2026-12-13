# nuScenes · Boston Seaport (scene-0103)

Six cameras, ten keyframes (0.5 s apart, ~4 m each) from **nuScenes v1.0-mini**, scene-0103 (keyframes 2–11): a crosswalk ahead of the front camera in the first frame and behind the back camera in the last, double yellow centre line.

- Images downscaled from 1600×900 to 960×540 (the calibration keeps the 1600×900 intrinsics; the app rescales).
- Extrinsics: `calibrated_sensor` (camera → ego vehicle). Images are already undistorted.
- Frames: the ego pose at the lidar keyframe; `camera_poses` holds the ego pose at each camera's own timestamp (they differ by up to ~40 ms, ~35 cm at this speed).
- nuScenes ego poses have no height (z is always 0) although the vehicle pitches by up to 2.6° on this road, so the app works the frame heights out from the tilt (the vehicle drives along its own ground plane) before projecting.
- `ground_height` is 0: the rig's origin is moved straight down onto the road (the dataset's vehicle origin sits above it), using the median of a RANSAC plane fitted to the lidar sweeps (`ground_to_zero` in `tools/datasets/common.py`).

Built with `python3 tools/datasets/nuscenes.py <cache> scene-0103 4,5,6,7,8 examples/datasets/nuscenes-boston 960`.

**Source and license**: nuScenes by Motional, https://www.nuscenes.org, released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and the [nuScenes terms of use](https://www.nuscenes.org/terms-of-use). Non-commercial use only. This excerpt (downscaled images, converted calibration) is shared under the same license.
Caesar et al., "nuScenes: A multimodal dataset for autonomous driving", CVPR 2020.

`nuscenes-boston.mcap` is the same excerpt as an MCAP recording (ROS 2, zstd): one `CompressedImage` + `CameraInfo` topic per camera, the camera mounts on `/tf_static` and the ego poses on `/tf`, written by `tools/datasets/make_mcap.py`. It is the *sample recording* on the Data tab, for trying the MCAP topic picker. Same source and license as above.
