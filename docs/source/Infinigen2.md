# Infinigen 2.0

[Infinigen](https://infinigen.org/) is a procedural generator of 3D scenes, developed by [Princeton Vision & Learning Lab](https://pvl.cs.princeton.edu/). Infinigen is optimized for computer vision and robotics research and generates diverse high-quality 3D training data. Infinigen is based on Blender and is free and open-source (BSD 3-Clause License).

Infinigen 2.0 is a top-to-bottom refactor of the system which aims to create simple and controllable APIs for all asset generators while also improving efficiency, detail, and diversity. It is built on top of [`procfunc`](https://procfunc.readthedocs.io), a library for composing procedural generators out of small, randomizable building blocks. 

However, Infinigen 2.0 is in preview. It does not yet contain all asset types --- currently it only has new high quality indoor materials, a limited subset of indoor objects, and simple indoor room arrangements.

For instructions on using Infinigen 1.0, please see the [Infinigen 1.0 Getting Started guide](Infinigen1).

## Installation

Install `uv` if you don't already have it: `curl -LsSf https://astral.sh/uv/install.sh | sh`

Then create a virtual environment and install Infinigen 2.0 from PyPI via the `infinigen` package. This requires `==2.0.0a4` or `--prerelease=allow` as Infinigen is currently in alpha.
```bash
uv venv --python 3.11
uv pip install "infinigen==2.0.0a4"
```
or, inside a project:
```bash
uv add "infinigen==2.0.0a4"
```
Within a project, we recommend fixing a specific version of the alpha, as some interfaces may change gradually until we reach the 2.0 full release.

If you are modifying Infinigen itself, follow the [Contributing Guide](Contributing) to install from cloned source code. This is not necessary for most research projects - you can follow our [Example Projects](ExampleProjects) to create customized data using only the documented APIs.

## Examples

You can use `uv run infinigen <generator1> <generator2> ...` to execute a list of functions sequentially. Each generator can be the name of a sampler function e.g. `bricks_rand`, or other strings like a scene template (`material_cube1`) or an exporter (`render_cycles`). Use `uv run infinigen --list` to see the full list.  The system will chain together the inputs / outputs, e.g. using a produced material as the `material` keyword argument input for later steps. 

### Materials

<div class="example-grid">
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/landing-bricks_rand-torus-cycles-0/Camera/0000.webp" alt="bricks material on a torus">
<pre><code>uv run infinigen bricks_rand material_torus_uv render_cycles --seed 0</code></pre>
</figure>
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/material-metal_scratched_rand-cube-cycles-0/Camera/0000.webp" alt="scratched metal material on a cube">
<pre><code>uv run infinigen metal_scratched_rand material_cube render_cycles --seed 0</code></pre>
</figure>
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/landing-fabric_patterned_rand-monkey-cycles-0/Camera/0000.webp" alt="patterned fabric material on a monkey">
<pre><code>uv run infinigen fabric_patterned_rand material_monkey render_cycles --seed 0</code></pre>
</figure>
</div>

### Objects

<div class="example-grid">
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/object-sofa_rand-demo-cycles-0/Camera/0000.webp" alt="a procedurally generated sofa">
<pre><code>uv run infinigen sofa_rand object_demo render_cycles --seed 0</code></pre>
</figure>
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/object-lamp_rand-demo-cycles-0/Camera/0000.webp" alt="a procedurally generated lamp">
<pre><code>uv run infinigen lamp_rand object_demo render_cycles --seed 0</code></pre>
</figure>
</div>

### Scenes

<div class="example-grid">
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/scene-livingroom_rand-demo-cycles-0/Camera/0000.webp" alt="livingroom seed 0">
<pre><code>uv run infinigen room_livingroom_rand render_cycles --seed 0</code></pre>
</figure>
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/scene-livingroom_rand-demo-cycles-1/Camera/0000.webp" alt="livingroom seed 1">
<pre><code>uv run infinigen room_livingroom_rand render_cycles --seed 1</code></pre>
</figure>
<figure class="example-card">
<img src="https://infinigen.cs.princeton.edu/changes/v2.0.0a2/scene-livingroom_rand-demo-cycles-2/Camera/0000.webp" alt="livingroom seed 2">
<pre><code>uv run infinigen room_livingroom_rand render_cycles --seed 2</code></pre>
</figure>
</div>

### Other examples

Run a render with ground truth annotations:
```bash
uv run infinigen bricks_rand material_torus_uv render_cycles render_cycles_ground_truth visualize_gt --passes rgb surface-normal depth
```

Run many renders locally (increase `-P` to run more in parallel! warning - may crash your laptop):
```bash
seq 4 | xargs -P 1 -t -I{} uv run --no-sync python -m infinigen2.generate bricks_rand material_torus_uv render_cycles --seed {} --output outputs/bricks/{} --quiet | ./scripts/image-grid.py 4x render.png -o
```

Execute materials on different sizes / shapes of base objects.
```bash
uv run infinigen bricks_rand material_sphere render_cycles
uv run infinigen bricks_rand material_monkey render_cycles
uv run infinigen bricks_rand material_torus_uv render_cycles
uv run infinigen bricks_rand material_plane_uv render_cycles
uv run infinigen bricks_rand material_banana render_cycles
```

Trace execution to generate code or compute stats:
```bash
uv run infinigen bricks_rand material_torus_uv render_cycles --trace codegen
uv run infinigen bricks_rand --trace codestats
uv run infinigen bricks_rand --trace codegen codestats  # both on one graph
uv run infinigen bricks_rand --trace codestats --trace_level RANDOM_CONTROL  # finer granularity
```

See the [Contributing Guide](Contributing) for the full development workflow, including how to transpile Blender node graphs into `procfunc` generators.

## Semantic room layout JSON

Generate a static layout for an editor or engine using one room generator.

```bash
uv run infinigen room_livingroom_rand --seed 3 --layout-json --output output/room
```

`layout.json` schema version 1 uses right-handed Blender world coordinates in
meters with +Z up. The pose is captured at the first requested frame. Object
rotations are XYZ Euler angles in radians. The document contains floor boundary
rings, wall instance IDs, indexed wall segments when available, and opening
records that reference visible object IDs. Configured openings also include
their authored dimensions and wall placement. Object records carry category,
world pose, local bounds, lock status, and support ID when available.

Set `--layout-assets references.json` to assign separate GLB paths or URLs to
visible instance IDs. For example, a reference file could contain
`{"obj-000012": "models/sofa.glb"}`. Relative references should resolve from
the layout file. Use assets normalized to the object's local origin and axes.
Use the same generator options and seed when adding references to a previously
generated layout. Instances without a reference carry a null `asset_uri`.

The JSON command runs without scene baking or rendering. Add `--save_blend`
to also save a Blender scene. Use `--validate-layout` to require the existing
physical validation before publishing the layout file.

### Parallel layout generation

Run several independent seeds with a bounded number of Blender processes.

```bash
uv run python -m infinigen2.layout_batch room_livingroom_rand \
  --seeds 0 1 2 3 4 5 --workers 2 --output output/batch -- --validate-layout
```

Generator options follow `--`. Each seed has its own directory and generator
log. The batch writes per-seed exit status and elapsed time to `batch.json` and
returns a nonzero exit status if any seed fails. The Linux memory measurement
samples the combined resident set of active generator processes. Choose
`--threads` to override the CPU thread budget per worker.

### Asset provenance and distribution

Infinigen2 generates room layouts independently. Semantic JSON can be read
with a standard JSON parser in another process. External GLB references can
point to separately supplied assets. Record the source, license and customer
redistribution rights of every imported model, embedded texture and locked
scene component before including it in a commercial catalog.

Run the installed-runtime notice inventory in the exact environment being
reviewed.

```bash
python scripts/audit_v2_licenses.py /path/to/new-audit-directory
```

The generated index records direct and transitive Python requirements and
copies the notices found in their installed distributions. Review native and
system dependencies and the distribution contents of the production image
alongside that index. Keep the Infinigen BSD-3-Clause notice and the applicable
third-party notices with distributed copies.
