"""Local Blender acceptance; no scene assets are published."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from adapt_room import adapt


def worker(path, target, key=None):
    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(path))
    if key is None:
        meta = json.loads((path.parent/'metadata.json').read_text())
        candidates = [r for r in meta['scene_objects'] if r['category'] == 'sofa' and not r['collider_only'] and (o := bpy.data.objects.get(r['object_name'])) is not None and o.type == 'MESH' and not o.parent and not o.children]
        assert candidates, 'No independent sofa in source'
        key = candidates[0]['instance_id']
    matches = [o for o in bpy.context.scene.objects if o.get('infinigen_instance_id') == key]
    assert len(matches) == 1
    o = matches[0]
    np.savez(target, key=key, matrix=np.array(o.matrix_world), bounds=np.array(o.bound_box), vertices=np.array([v.co[:] for v in o.data.vertices]), locks=np.array([tuple(o.lock_location), tuple(o.lock_rotation), tuple(o.lock_scale)]))


def snapshot(path, target, key=None):
    print(f'Snapshot: {path.parent.name}', flush=True)
    cmd = [sys.executable, '-X', 'faulthandler', __file__, '--snapshot', str(path), str(target)]
    if key is not None:
        cmd.append(key)
    subprocess.run(cmd, check=True)
    with np.load(target, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def main(report):
    source = report/'source'
    subprocess.run([sys.executable, '-m', 'infinigen2.generate', 'room_livingroom_rand', '--seed', '3', '--room-shape', 'rectangle', '--retry-livingroom', '--validate-layout', '--save_blend', '--output', str(source)], check=True)
    meta = json.loads((source/'metadata.json').read_text())
    before = snapshot(source/'scene.blend', report/'before.npz')
    key = str(before['key'].item())
    result = adapt(source/'scene.blend', report/'adapted', 'diagonal', [key], 8)
    assert result['status'] == 'PASS', result
    dest = report/'adapted'/result['accepted']
    after = snapshot(dest/'scene.blend', report/'after.npz', key)
    for name in ('matrix', 'bounds', 'vertices'):
        np.testing.assert_allclose(before[name], after[name], atol=1e-5)
    assert after['locks'].all()
    new = json.loads((dest/'metadata.json').read_text())
    assert new['room_boundary_rings'] != meta['room_boundary_rings']
    bad = adapt(source/'scene.blend', report/'invalid', 'l', ['missing-id'], 1)
    assert bad['status'] == 'FAIL' and not bad['attempts']
    print('Shape change, lock geometry/transform, invalid ID PASS', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == "--snapshot":
        worker(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] if len(sys.argv)>4 else None)
    else:
        main(Path(sys.argv[1]).resolve())
