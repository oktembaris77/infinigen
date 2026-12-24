import json
import subprocess
import sys
from pathlib import Path

report = Path(sys.argv[1]).resolve()
asset = report / 'fixture.obj'
# One connected asymmetric sofa-like mesh, in OBJ Y-up coordinates.
asset.write_text('o sofa\n' + '\n'.join(f'v {x} {z} {-y}' for x,y,z in [(0,-.9,0),(.85,-.9,0),(.85,.9,0),(0,.9,0),(0,-.9,.85),(.85,-.9,.45),(.85,.9,.45),(0,.9,.85)])+'\nf 1 4 3 2\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\nf 5 6 7 8\n')
for seed in (3,4,5):
    dest = report / f'custom_{seed}'
    cmd = [sys.executable,'-X','faulthandler','-m','infinigen2.generate','room_livingroom_rand','--seed',str(seed),'--room-shape','rectangle','--retry-livingroom','--validate-layout','--save_blend','--output',str(dest),'--custom-sofa',str(asset),'--custom-front=auto' if seed == 5 else '--custom-front=+X']
    subprocess.run(cmd,check=True)
    meta=json.loads((dest/'metadata.json').read_text())
    rows=[r for r in meta['scene_objects'] if r['category']=='sofa' and not r['collider_only']]
    assert rows and all(r.get('custom_asset')=='sofa' for r in rows)
    assert all(all(abs(a-b)<.001 for a,b in zip(r['custom_dimensions'],(.85,1.8,.85))) for r in rows)
    assert meta['layout_validation']['status']=='PASS' and (dest/'scene.blend').is_file()
    print(f'Custom sofa seed {seed} PASS',flush=True)
