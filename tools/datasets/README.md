# Dataset converters

Turn a few frames of public driving datasets into Projekt demos (`examples/datasets/`): a `calibration.json` with the cameras (relative to the vehicle), a `frames` list with odometry poses (per camera where the cameras fire at different times) and downscaled images. The ground height is fitted to the lidar.

```
pip install numpy pandas pyarrow pillow
python3 tools/datasets/nuscenes.py /tmp/nus scene-0103 2,3,4,5,6,7,8,9,10,11 examples/datasets/nuscenes-boston 960
python3 tools/datasets/av2.py val/1f434d15-8745-3fba-9c3e-ccb026688397 4.5,5.5,6.5,7.5,8.5,9.5,10.5,11.5,12.5,13.5 examples/datasets/argoverse2-crosswalk 0.5
python3 tools/datasets/kitti.py 2011_09_26 0001 30,35,40,45,50,55,60,65,70,75 examples/datasets/kitti-tram
python3 tools/datasets/kitti360.py 0003 695,700,705,710,715,720,725,730,735,740 examples/datasets/kitti360-lanes 1000
python3 tools/datasets/pandaset.py 011 24,30,36,42,48,54,60,66,72,78 examples/datasets/pandaset-sf 960
python3 tools/datasets/dmp.py /tmp/dmp 26047_Record004 2,3,4,5,6,7,8,9,10,11 examples/datasets/tokyo-takanawadai 800
python3 tools/datasets/parkrecon.py data1 540 examples/datasets/parkrecon-garage
```

All read the public files over HTTPS without an account: nuScenes streams the v1.0-mini tarball once (metadata comes first), Argoverse 2 reads single files from its bucket (`av2_list.py val` lists the logs), KITTI and KITTI-360 read single files out of the drive zips with range requests (`httpzip.py`). PandaSet (a 44 GB zip on Hugging Face) and ParkRecon3D are read the same way; the Tokyo converter (`dmp.py`) downloads single files plus, once, a 1.2 GB point cloud for the road height. These four are non-commercial (CC BY-NC-SA); PandaSet and the Tokyo samples are CC BY 4.0 and ParkRecon3D is Apache-2.0. Each demo folder has a README with the source and license.

`make_mcap.py` writes one of these excerpts as an MCAP recording, the way a robot logs it (image + camera_info topics per camera, `/tf_static` camera mounts and `base_footprint`, `/tf` odometry at each camera's timestamp), in ROS 2, ROS 1, Foxglove protobuf or JSON, with zstd, lz4 or no compression, with or without an index; `--video h264|h265|vp9|av1` writes each camera as a Foxglove `CompressedVideo` stream instead of JPEGs (ffmpeg, a keyframe every `--gop` frames). Used for the Data tab's sample recording and to test `js/mcap.js`:

```
pip install mcap mcap-ros2-support mcap-protobuf-support foxglove-schemas-protobuf zstandard lz4
python3 tools/datasets/make_mcap.py examples/datasets/nuscenes-boston examples/datasets/nuscenes-boston/nuscenes-boston.mcap
```
