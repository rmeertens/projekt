# KITTI · Karlsruhe, next to the tram (2011_09_26_drive_0001)

The two colour cameras of the stereo rig (left = `image_02`, right = `image_03`), ten frames 0.5 s apart (frames 30, 35, … 75; ~5.6 m each) from the **KITTI raw data**, drive `2011_09_26_drive_0001` (synced + rectified): dashed lane lines and tram tracks.

- Images: the rectified 1242×375 images; intrinsics from `P_rect_02` / `P_rect_03`, no distortion.
- Extrinsics: camera → IMU (the GPS/IMU unit, 0.93 m above the road) from `calib_cam_to_cam` (`R_rect_00`, `P_rect`), `calib_velo_to_cam` and `calib_imu_to_velo`.
- Frames: OXTS poses (Mercator, as in the KITTI devkit).
- `ground_height` is 0: the rig's origin is moved straight down onto the road (the dataset's vehicle origin sits above it), using the median of a RANSAC plane fitted to the lidar sweeps (`ground_to_zero` in `tools/datasets/common.py`).

Built with `python3 tools/datasets/kitti.py 2011_09_26 0001 40,45,50,55 examples/datasets/kitti-tram`.

**Source and license**: KITTI by Karlsruhe Institute of Technology and Toyota Technological Institute at Chicago, https://www.cvlibs.net/datasets/kitti/raw_data.php, released under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Non-commercial use only. This excerpt (converted calibration, JPEG images) is shared under the same license.
Geiger, Lenz, Stiller, Urtasun, "Vision meets Robotics: The KITTI Dataset", IJRR 2013.
