"""V2.18: bounded regeneration using the existing room generator and locks."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

SHAPES = ('rectangle', 'square', 'l', 't', 'u', 'z', 'diagonal')


def planned_outline(source, rows, shape):
    import bpy
    import shapely
    from shapely.affinity import translate
    from infinigen2.scenes.house.room_outline import room_outline
    from mathutils import Vector

    print('Opening source for outline planning', flush=True)
    bpy.ops.wm.open_mainfile(filepath=str(source))
    objects = [bpy.data.objects.get(r['object_name']) for r in rows]
    if any(o is None or o.type != 'MESH' or o.parent or o.children for o in objects):
        raise ValueError('Only independent mesh locks are supported')
    points = [tuple((o.matrix_world @ Vector(c))[:2]) for o in objects for c in o.bound_box]
    locked = shapely.MultiPoint(points).convex_hull
    x0,y0,x1,y1 = locked.bounds
    meta = json.loads((source.parent/'metadata.json').read_text())
    old = shapely.Polygon(meta['room_boundary_rings'][0])
    a,b,c,d = old.bounds
    w,h = max(c-a+.1,x1-x0+1.4), max(d-b+.1,y1-y0+1.4)
    for scale in (1, 1.15, 1.35, 1.6, 2):
        poly = shapely.Polygon(room_outline(shape,w*scale,h*scale)[0])
        for fx,fy in ((.5,.5),(.25,.25),(.75,.25),(.25,.75),(.75,.75),(.5,.25),(.5,.75)):
            candidate = translate(poly,(x0+x1)/2-poly.bounds[2]*fx,(y0+y1)/2-poly.bounds[3]*fy)
            if candidate.buffer(-.35,join_style='mitre').covers(locked):
                return [list(candidate.exterior.coords)[:-1]]
    raise ValueError('No compatible outline within bounded size expansion')


def plan_in_worker(source, rows, shape, output):
    request = output / 'outline_request.json'
    request.write_text(json.dumps(rows))
    target = output / 'outline.json'
    with (output / 'outline.log').open('w') as log:
        code = subprocess.run([sys.executable, '-X', 'faulthandler', __file__,
                               '--plan-worker', str(source), str(request), shape, str(target)],
                              stdout=log, stderr=subprocess.STDOUT).returncode
    if code != 0:
        raise ValueError(f'Outline worker failed: exit {code}; see outline.log')
    return target


def adapt(source, output, shape, locks, attempts=8):
    source = source.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = {'status': 'FAIL', 'shape': shape, 'attempts': [], 'locks': locks}
    try:
        old = json.loads((source.parent / 'metadata.json').read_text())
        if not source.is_file() or not locks or len(set(locks)) != len(locks):
            raise ValueError('Existing source blend and unique lock IDs required')
        rows = {r['instance_id']: r for r in old['scene_objects']}
        if any(k not in rows or rows[k]['collider_only'] for k in locks):
            raise ValueError('Unknown or collider-only lock')
        args = old['args']
        if args['generators'] != ['room_livingroom_rand']:
            raise ValueError('V2.18 supports the polygon living-room generator only')
        if args.get('openings'):
            raise ValueError('Explicit openings require remapping to new walls')
        controls = output / 'controls.json'
        controls.write_text(json.dumps({'source': str(source), 'lock': locks}))
        outline = plan_in_worker(source, [rows[k] for k in locks], shape, output)
        seed = int(old['seed'], 16)
        for i in range(attempts):
            dest = output / f'attempt_{i:02d}'
            cmd = [sys.executable, '-X', 'faulthandler', '-m', 'infinigen2.generate', 'room_livingroom_rand',
                   '--output', str(dest), '--seed', str((seed+i) % 2**64),
                   '--room-shape', shape, '--object-controls', str(controls),
                   '--adapt-outline', str(outline),
                   '--save_blend', '--validate-layout', '--retry-livingroom']
            for flag in ('require_tv_viewing', 'score_layout', 'mixed_office'):
                if args.get(flag):
                    cmd.append('--'+flag.replace('_','-'))
            if args.get('clutter_level') is not None:
                cmd += ['--clutter-level', str(args['clutter_level'])]
            print(f"Adaptation attempt {i+1}/{attempts}", flush=True)
            with (output / f'attempt_{i:02d}.log').open('w') as log:
                code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
            entry = {'index': i, 'exit_code': code}
            result['attempts'].append(entry)
            for name in ('object_control_failure.json', 'layout_generation_failure.json'):
                if (dest/name).exists():
                    entry['failure'] = json.loads((dest/name).read_text())
            if code != 0:
                continue
            meta = json.loads((dest/'metadata.json').read_text())
            locked = {r['instance_id'] for r in meta['scene_objects'] if r.get('locked')}
            if (locked == set(locks) and meta['layout_validation']['status'] == 'PASS'
                    and meta.get('room_boundary_rings') and (dest/'scene.blend').is_file()):
                result.update(status='PASS', accepted=dest.name)
                break
        if result['status'] != 'PASS':
            result['reason'] = 'No valid candidate within attempt budget; not a proof of impossibility'
    except (OSError, ValueError, KeyError) as exc:
        result['reason'] = str(exc)
    finally:
        (output/'adaptation.json').write_text(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--shape', choices=SHAPES, required=True)
    p.add_argument('--lock', action='append', required=True)
    p.add_argument('--attempts', type=int, choices=range(1,33), default=8)
    a = p.parse_args()
    result = adapt(a.source, a.output, a.shape, a.lock, a.attempts)
    print(json.dumps(result, indent=2))
    return int(result['status'] != 'PASS')


if __name__ == '__main__':
    if len(sys.argv) == 6 and sys.argv[1] == "--plan-worker":
        source, request, shape, target = sys.argv[2:]
        Path(target).write_text(json.dumps(planned_outline(Path(source), json.loads(Path(request).read_text()), shape)))
    else:
        sys.exit(main())
