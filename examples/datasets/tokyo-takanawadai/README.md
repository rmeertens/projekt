# Tokyo · Takanawadai (26047_Record004)

Five cameras, four frames (~5 m apart) from Dynamic Map Platform's **Hard Intersection Multimodal Samples**, record 26047_Record004 (frames 4–7): a mapping vehicle drives up to a crosswalk at the Takanawadai intersection, with orange centre lines, arrows and stop lines.

- The 360° camera head has six cameras; the five ring cameras are used (front, front-left, front-right, back-left, back-right; portrait, 2048×2464) and the upward one is left out. Images downscaled to 800×962 (the calibration keeps the full-size intrinsics; the app rescales).
- The dataset gives one pose per image (COLMAP format, in the Japanese plane coordinate system EPSG:6677) and no fixed mounts. The rig is the camera head, with x along the front camera's view; each camera's mount is its pose relative to the head, averaged over the record. Poses are moved so the first frame is at the origin.
- `ground_height` is 0 at the road: the head's height above the road (~2.7 m) is fitted to the dataset's point cloud, which is not part of this excerpt.
- Faces and number plates were blurred by the publisher.

Built with `python3 tools/datasets/dmp.py <cache> 26047_Record004 4,5,6,7 examples/datasets/tokyo-takanawadai 800`.

**Source and license**: "Hard Intersection Multimodal Samples: Takanawadai Intersection, Tokyo" by Dynamic Map Platform Co., Ltd., https://huggingface.co/datasets/dynamic-maps/hard-intersection-multimodal-sample, released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Commercial use is allowed with attribution. This excerpt changes the data: images are downscaled and the calibration is converted.
