import pytest
from infinigen2.util.custom_sofa import normalize_points

@pytest.mark.parametrize('front,expected', [('+X',(1,2,1)),('-X',(1,2,1)),('+Y',(2,1,1)),('-Y',(2,1,1))])
def test_normalization(front, expected):
    points, dims = normalize_points([(x,y,z) for x in (3,4) for y in (5,7) for z in (2,3)], front)
    assert dims == pytest.approx(expected)
    assert min(p[0] for p in points) == pytest.approx(0)
    assert min(p[2] for p in points) == pytest.approx(0)
    assert min(p[1] for p in points) == pytest.approx(-expected[1]/2)

@pytest.mark.parametrize('points,front', [([], '+X'), ([(0,0,0)], '+X'), ([(0,0,0),(1,2,1)], 'auto')])
def test_invalid(points, front):
    with pytest.raises(ValueError):
        normalize_points(points, front)

from infinigen2.util.custom_sofa import infer_category, resolve_front

@pytest.mark.parametrize('name,category', [('coffee_table.obj','coffee_table'), ('Side-Table.glb','side_table'), ('cabinet.obj','storage')])
def test_filename_category(name, category):
    assert infer_category(name) == category

@pytest.mark.parametrize('name', ['mesh.obj','coffee_table_cabinet.obj'])
def test_ambiguous_category(name):
    with pytest.raises(ValueError):
        infer_category(name)

def test_auto_front():
    assert resolve_front('coffee_table','auto') == '+X'
    assert resolve_front('side_table','auto') == '+X'
    with pytest.raises(ValueError):
        resolve_front('storage','auto')

from infinigen2.util.custom_sofa import infer_geometry_category, infer_sofa_front

@pytest.mark.parametrize('dims,expected', [((.55,.8,.42),'coffee_table'), ((.4,.4,.5),'side_table'), ((.8,.8,.8),None)])
def test_geometry_category(tmp_path,dims,expected):
    p=tmp_path/'unknown.obj'
    x,y,z=dims
    p.write_text('\n'.join(f'v {a} {c} {-b}' for a in (0,x) for b in (0,y) for c in (0,z)))
    if expected is None:
        with pytest.raises(ValueError): infer_geometry_category(p)
    else: assert infer_geometry_category(p)==expected

@pytest.mark.parametrize('sign,expected', [(1,'+X'),(-1,'-X')])
def test_geometry_front(tmp_path,sign,expected):
    p=tmp_path/'unknown.obj'
    p.write_text('\n'.join(f'v {sign*x} {z} {-y}' for x in (0,.85) for y in (-.9,.9) for z in (0,.85 if x==0 else .45)))
    assert infer_sofa_front(p)==expected

def test_geometry_front_ambiguous(tmp_path):
    p=tmp_path/'unknown.obj'
    p.write_text('\n'.join(f'v {x} {z} {-y}' for x in (0,.85) for y in (-.9,.9) for z in (0,.85)))
    with pytest.raises(ValueError): infer_sofa_front(p)
