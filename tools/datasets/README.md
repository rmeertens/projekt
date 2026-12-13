# Dataset converters

Turn a few frames of public driving datasets into Projekt demos (`examples/datasets/`): a `calibration.json` with the cameras (relative to the vehicle), a `frames` list with odometry poses (per camera where the cameras fire at different times) and downscaled images. The ground height is fitted to the lidar.

```
pip install numpy pandas pyarrow pillow
python3 tools/datasets/nuscenes.py /tmp/nus scene-0103 4,5,6,7,8 examples/datasets/nuscenes-boston 960
python3 tools/datasets/av2.py val/1f434d15-8745-3fba-9c3e-ccb026688397 5,7.5,9.5,11 examples/datasets/argoverse2-crosswalk 0.5
python3 tools/datasets/kitti.py 2011_09_26 0001 40,45,50,55 examples/datasets/kitti-tram
python3 tools/datasets/kitti360.py 0003 705,710,715,720 examples/datasets/kitti360-lanes 1000
```

All four read the public files over HTTPS without an account: nuScenes streams the v1.0-mini tarball once (metadata comes first), Argoverse 2 reads single files from its bucket (`av2_list.py val` lists the logs), KITTI and KITTI-360 read single files out of the drive zips with range requests (`httpzip.py`). The datasets are non-commercial (CC BY-NC-SA); each demo folder has a README with the source and license.

`make_mcap.py` writes one of these excerpts as an MCAP recording, the way a robot logs it (image + camera_info topics per camera, `/tf_static` camera mounts and `base_footprint`, `/tf` odometry at each camera's timestamp), in ROS 2, ROS 1, Foxglove protobuf or JSON, with zstd, lz4 or no compression, with or without an index; `--video h264|h265|vp9|av1` writes each camera as a Foxglove `CompressedVideo` stream instead of JPEGs (ffmpeg, a keyframe every `--gop` frames). Used for the Data tab's sample recording and to test `js/mcap.js`:

```
pip install mcap mcap-ros2-support mcap-protobuf-support foxglove-schemas-protobuf zstandard lz4
python3 tools/datasets/make_mcap.py examples/datasets/nuscenes-boston examples/datasets/nuscenes-boston/nuscenes-boston.mcap
```
