# External source evidence

## Camera calibration reference

The former calibration implementation cited the Blender Stack Exchange
answer below. It has been replaced by a calculation that derives the camera
intrinsics directly from Blender Camera.view_frame. The regression test
compares pixel coordinates against Blender world_to_camera_view across
multiple sensor fits, pixel aspect ratios and lens shifts. The reference
below records the provenance of the former implementation.

- [Referenced answer by rfabbri](https://blender.stackexchange.com/questions/15102/what-is-blenders-camera-projection-matrix-model)
- [Stack Exchange contribution license dates](https://stackoverflow.com/help/licensing)

## Procedural material and foliage references

The tracked material and foliage code declares BSD-3-Clause and credits
tutorials. The source scan found procedural node or geometry code and no direct
model or texture file loads in those generators. A tutorial citation alone
does not establish the origin of node graph expression. Preserve citations and
review reused graph or code expression before clearing any contribution with
uncertain provenance. The optional ANT landscape extension is a separate
dependency if that generator is used.
