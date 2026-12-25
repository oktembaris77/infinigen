# External source evidence

## Camera calibration reference

The BSD header and source comment in
`src/infinigen2/util/camera_projection.py` coexist with a reference to
rfabbri's Blender Stack Exchange answer. The current function retains the
answer's focal-length scaling branches, explanatory comments, and matrix
construction structure. Treat this as a potential adaptation pending
resolution. The answer was posted in 2015 and the displayed revision is from
2017. Stack Exchange lists CC BY-SA 3.0 for contributions from that period.
The release record must establish independent origin, obtain compatible
permission, or replace the implementation and verify projection equivalence.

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
