"""End-to-end checks; requires successful V2.19 fixtures from the same run."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from adapt_room import adapt
from test_v218_acceptance import snapshot

report = Path(sys.argv[1]).resolve()
source = report / 'custom_3'
meta = json.loads((source / 'metadata.json').read_text())
rows = [r for r in meta['scene_objects'] if r.get('custom_asset') == 'sofa' and not r['collider_only']]
assert rows
key = rows[0]['instance_id']
before = snapshot(source/'scene.blend', report/'custom_before.npz', key)
result = adapt(source/'scene.blend', report/'custom_adapted', 'diagonal', [key], 8)
assert result['status'] == 'PASS', result
dest = report/'custom_adapted'/result['accepted']
after = snapshot(dest/'scene.blend', report/'custom_after.npz', key)
for name in ('matrix', 'bounds', 'vertices'):
    np.testing.assert_allclose(before[name], after[name], atol=1e-5)
assert after['locks'].all()
new = json.loads((dest/'metadata.json').read_text())
assert new['room_boundary_rings'] != meta['room_boundary_rings']
assert any(r['instance_id'] == key and r.get('locked') and r.get('custom_asset') == 'sofa' for r in new['scene_objects'])
print('Custom sofa adaptation PASS', flush=True)
for room, category in [('bedroom', 'bedroom_storage'), ('diningroom', 'dining_storage')]:
    dest = report / f'custom_{room}'
    subprocess.run([sys.executable, '-X', 'faulthandler', '-m', 'infinigen2.generate', f'room_{room}_rand', '--seed', '5', '--validate-layout', '--save_blend', '--output', str(dest), '--custom-asset', 'storage', str(report/'storage.obj'), '+X'], check=True)
    meta = json.loads((dest/'metadata.json').read_text())
    rows = [r for r in meta['scene_objects'] if r['category'] == category and not r['collider_only']]
    assert rows and all(r.get('custom_asset') == 'storage' for r in rows)
    assert meta['layout_validation']['status'] == 'PASS' and (dest/'scene.blend').is_file()
    print(f'Custom {room} storage PASS', flush=True)
