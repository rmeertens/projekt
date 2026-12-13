# KITTI-360 · two front cameras + two fisheyes (2013_05_28_drive_0003)

The four cameras of the **KITTI-360** car: the rectified stereo pair looking ahead (`front_left` = `image_00`, `front_right` = `image_01`) and the two 180° fisheyes looking sideways (`fisheye_left` = `image_02`, `fisheye_right` = `image_03`), ten frames 0.5 s apart (frames 695, 700, … 740; ~8 m each) of drive `2013_05_28_drive_0003_sync`: a three-lane road with dashed lane lines. The fisheyes overlap the front cameras ahead of the car and see what the front cameras saw a frame earlier.

- Front cameras: the rectified 1408×376 images; intrinsics from `P_rect_00` / `P_rect_01`, no distortion; pose from `calib_cam_to_pose` and `R_rect`.
- Fisheyes: 1400×1400 scaled to 1000×1000. KITTI-360 calibrates them with the MEI (unified omnidirectional) model; here r(θ) is refitted as Kannala-Brandt (`fisheye`), max error 0.04 px up to 92° off axis; the tangential terms (~0.5 px) are dropped. The car's roof and bonnet are in view and land on the ground under the car.
- Rig frame: the GPS/IMU unit with y and z flipped (x forward, y left, z up).
- Frames: the GPS/IMU poses of `data_poses`.
- `ground_height` is 0: the rig's origin is moved straight down onto the road (the dataset's vehicle origin sits above it), using the median of a RANSAC plane fitted to the lidar sweeps (`ground_to_zero` in `tools/datasets/common.py`).

Built with `python3 tools/datasets/kitti360.py 0003 705,710,715,720 examples/datasets/kitti360-lanes 1000`.

**Source and license**: KITTI-360 by the University of Tübingen / MPI for Intelligent Systems and KIT, https://www.cvlibs.net/datasets/kitti-360/, released under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Non-commercial use only. This excerpt (converted calibration, JPEG images) is shared under the same license.
Liao, Xie, Geiger, "KITTI-360: A Novel Dataset and Benchmarks for Urban Scene Understanding in 2D and 3D", PAMI 2022.
