# ParkRecon3D · underground car park (data1)

Four surround-view fisheye cameras (front, left, right, back; 1280×960, about 190°) at one moment in an underground car park from **ParkRecon3D**, sequence data1 (image 540): numbered parking bays and a yellow lane line around the car.

- One moment only: the dataset has wheel and IMU data but no vehicle poses, so there are no frames.
- Intrinsics and extrinsics from the dataset's `stitch.json` (OpenCV fisheye model, four distortion coefficients), turned so x points forward. The ground is z = 0.
- Images are the originals, not rescaled.
- With this calibration the bay lines of neighbouring cameras are visibly a few centimetres apart, and Auto-align finds too few reliable line pairs to correct it: a case for marking lines by hand.

Built with `python3 tools/datasets/parkrecon.py data1 540 examples/datasets/parkrecon-garage`.

**Source and license**: ParkRecon3D, https://huggingface.co/datasets/pipa83165/ParkRecon3D (the dataset of [ParkGaussian](https://github.com/wm-research/ParkGaussian)), released under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) according to its dataset card. Commercial use is allowed with attribution. This excerpt converts the calibration; the images are unchanged.
Wei et al., "ParkGaussian: Surround-view 3D Gaussian Splatting for Autonomous Parking", CVPR 2026.
