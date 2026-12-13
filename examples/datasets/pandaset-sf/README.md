# PandaSet · San Francisco (sequence 011)

Six cameras, ten frames (0.6 s apart, ~7 m each) from **PandaSet**, sequence 011 (frames 24, 30, … 78): the car drives straight over two crosswalks, with lane lines and arrows on both sides.

- Images downscaled from 1920×1080 to 960×540 (the calibration keeps the 1920×1080 intrinsics; the app rescales).
- PandaSet gives every image its own camera pose in the world and no fixed mounts. The vehicle is the lidar pose (turned so x points forward); each camera's mount is its pose relative to the vehicle at its own timestamp, averaged over the sequence (it varies by under 0.1° and 3 cm).
- Frames: the vehicle pose at the lidar sweep; `camera_poses` holds the vehicle pose at each camera's own timestamp.
- `ground_height` is 0: the rig's origin is moved straight down onto the road (the dataset's vehicle origin sits above it), using the median of a RANSAC plane fitted to the lidar sweeps (`ground_to_zero` in `tools/datasets/common.py`).

Built with `python3 tools/datasets/pandaset.py 011 30,36,42,48 examples/datasets/pandaset-sf 960`.

**Source and license**: PandaSet by Hesai and Scale AI, https://pandaset.org, released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (the dataset terms of use: "provided to You under a Creative Commons Attribution 4.0 International Public License"). Commercial use is allowed with attribution. The official download is no longer hosted; the converter reads the copy at https://huggingface.co/datasets/georghess/pandaset. This excerpt changes the data: images are downscaled and the calibration is converted.
Xiao et al., "PandaSet: Advanced Sensor Suite Dataset for Autonomous Driving", ITSC 2021.
