"""Import a user sofa in metres, canonical front +X, before placement."""
import math
from pathlib import Path


def infer_category(path):
    import re
    name = re.sub(r"[^a-z0-9]+", " ", Path(path).stem.lower()).strip()
    aliases = {"coffee_table": ("coffee table", "coffeetable"),
               "side_table": ("side table", "sidetable", "end table"),
               "storage": ("storage", "cabinet", "cupboard")}
    matches = [k for k, words in aliases.items() if any(
        re.search(r"\b" + word + r"\b", name) for word in words)]
    if len(matches) != 1:
        raise ValueError("Ambiguous filename category; specify category explicitly")
    return matches[0]


def resolve_front(category, front):
    if front == "auto":
        if category not in {"coffee_table", "side_table"}:
            raise ValueError("Directional asset requires explicit front")
        return "+X"  # orientation-neutral table convention, not semantic detection
    return front


def normalize_points(points, front):
    angles = {'+X': 0, '-X': math.pi, '+Y': -math.pi/2, '-Y': math.pi/2}
    if front not in angles or not points or any(not math.isfinite(v) for p in points for v in p):
        raise ValueError('Invalid front or mesh coordinates')
    a = angles[front]
    c, s = math.cos(a), math.sin(a)
    rotated = [(c*x-s*y,s*x+c*y,z) for x,y,z in points]
    lo = [min(p[i] for p in rotated) for i in range(3)]
    hi = [max(p[i] for p in rotated) for i in range(3)]
    dims = [b-a for a,b in zip(lo,hi)]
    if not all(.05 <= d <= 10 for d in dims):
        raise ValueError('Sofa dimensions outside supported metre range')
    origin = (lo[0], (lo[1]+hi[1])/2, lo[2])
    return [tuple(v-o for v,o in zip(p,origin)) for p in rotated], dims


def import_mesh(path, front, category):
    import bpy
    import procfunc as pf
    from mathutils import Matrix
    from infinigen2.util.external_assets import _import_asset_file
    mesh = _import_asset_file(Path(path))
    obj = mesh.item()
    if obj.type != 'MESH' or not obj.data.polygons:
        raise ValueError('Custom asset must contain a polygon mesh')
    points = [tuple(obj.matrix_world @ v.co) for v in obj.data.vertices]
    normalized, dims = normalize_points(points, front)
    obj.matrix_world = Matrix.Identity(4)
    for vertex, point in zip(obj.data.vertices, normalized, strict=True):
        vertex.co = point
    obj.data.update()
    bpy.context.view_layer.update()
    obj.name = 'custom_' + category
    obj['infinigen_custom_asset'] = category
    obj['infinigen_custom_dimensions'] = dims
    return mesh


def import_sofa(path, front):
    import procfunc as pf
    from infinigen2.objects.sofa import SofaResult
    mesh = import_mesh(path, front, "sofa")
    return SofaResult(mesh, pf.Vector((0,0,0)), pf.Vector((0,0,0)), 0.0)


def obj_points(path):
    """OBJ default Y-up to Blender Z-up, metres; no filename inference."""
    path = Path(path)
    if path.suffix.lower() != '.obj':
        raise ValueError('Geometry inference currently supports OBJ only')
    points = []
    for line in path.read_text(errors='strict').splitlines():
        fields = line.split()
        if fields and fields[0] == 'v':
            x, y, z = map(float, fields[1:4])
            points.append((x, -z, y))
    normalize_points(points, '+X')
    return points


def infer_geometry_category(path):
    """Conservative dimensional table candidates, not semantic recognition."""
    _, (x, y, h) = normalize_points(obj_points(path), '+X')
    a, b = sorted((x, y))
    if .35 <= h <= .48 and .45 <= a <= .85 and .75 <= b <= 1.4:
        return 'coffee_table'
    if .45 <= h <= .65 and .25 <= a <= b <= .48:
        return 'side_table'
    raise ValueError('Ambiguous geometry; specify category explicitly')


def infer_sofa_front(path):
    """Infer front opposite a distinct high back on a wide sofa."""
    pts = obj_points(path)
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    d = [b-a for a,b in zip(lo,hi)]
    axis = 0 if d[0] < d[1] else 1
    if d[1-axis] < 1.35*d[axis]:
        raise ValueError('Ambiguous sofa width; specify front explicitly')
    top = [p for p in pts if p[2] >= lo[2]+.8*d[2]]
    if len(top) >= 2 and max(p[axis] for p in top) <= lo[axis]+.25*d[axis]:
        return ('+X','+Y')[axis]
    if len(top) >= 2 and min(p[axis] for p in top) >= hi[axis]-.25*d[axis]:
        return ('-X','-Y')[axis]
    raise ValueError('Ambiguous sofa back; specify front explicitly')
