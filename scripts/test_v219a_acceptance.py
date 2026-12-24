import json
import subprocess
import sys
from pathlib import Path

report = Path(sys.argv[1]).resolve()
failures = []
for category, dims in [('coffee_table',(.55,.8,.42)), ('side_table',(.4,.4,.5)), ('storage',(.35,.8,.9))]:
    x,y,z=dims
    asset=report/f'{category}.obj'
    points=[(0,-y/2,0),(x,-y/2,0),(x,y/2,0),(0,y/2,0),(0,-y/2,z),(x,-y/2,z),(x,y/2,z),(0,y/2,z)]
    asset.write_text('o fixture\n'+'\n'.join(f'v {a} {c} {-b}' for a,b,c in points)+'\nf 1 4 3 2\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\nf 5 6 7 8\n')
    dest=report/f'custom_{category}'
    try:
        subprocess.run([sys.executable,'-X','faulthandler','-m','infinigen2.generate','room_livingroom_rand','--seed','5','--room-shape','rectangle','--retry-livingroom','--validate-layout','--save_blend','--output',str(dest),'--custom-asset','geometry' if category != 'storage' else 'auto',str(asset),'auto' if category != 'storage' else '+X'],check=True)
        meta=json.loads((dest/'metadata.json').read_text())
        rows=[r for r in meta['scene_objects'] if r['category']==category and not r['collider_only']]
        assert rows and all(r.get('custom_asset')==category for r in rows)
        assert all(all(abs(a-b)<.001 for a,b in zip(r['custom_dimensions'],dims)) for r in rows)
        assert meta['layout_validation']['status']=='PASS' and (dest/'scene.blend').is_file()
        print(f'Custom {category} PASS',flush=True)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        failures.append(category)
        meta_path = dest / 'metadata.json'
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            print('FAIL category', category, 'checks', [c.get('name') for c in meta.get('layout_validation', {}).get('checks', []) if c.get('status') == 'FAIL'], flush=True)
        print(f'Custom {category} FAIL: {type(exc).__name__}', flush=True)
if failures:
    raise SystemExit('Failed categories: ' + ', '.join(failures))
