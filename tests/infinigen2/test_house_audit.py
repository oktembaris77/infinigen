"""Check the wall-centerline to room-boundary conversion used by house audits."""

import numpy as np
import pytest
import shapely

from infinigen2.scenes.placement.polygon_clearance import (
    doorway_approach,
    entrance_reachable,
    passage_regions,
)


def test_shared_door_has_approach_on_both_room_faces():
    regions = [shapely.box(0, 0, 2.92, 3), shapely.box(3.08, 0, 6, 3)]
    center = (3.0, 1.5)
    for region, x, direction in zip(regions, (2.92, 3.08), (-1, 1), strict=True):
        position, inward = doorway_approach(region, center)
        np.testing.assert_allclose(position, (x, 1.5))
        np.testing.assert_allclose(inward, (direction, 0))
        assert entrance_reachable(passage_regions(region, []), position, inward)
        blocker = shapely.box(x - 0.5, 1.2, x + 0.5, 1.8)
        assert not entrance_reachable(passage_regions(region, [blocker]), position, inward)


def test_decoration_support_distinguishes_contact_from_gap():
    from types import SimpleNamespace

    import bpy
    import procfunc as pf

    from scripts.audit_v201_house import audit_room

    floor = pf.ops.primitives.mesh_cube(size=1)
    grounded = pf.ops.primitives.mesh_cube(size=0.2)
    floating = pf.ops.primitives.mesh_cube(size=0.2)
    grounded.item().location = (-0.2, 0, 0.6)
    floating.item().location = (0.2, 0, 0.75)
    objects = [floor, grounded, floating]
    room = SimpleNamespace(
        room_index=0,
        floor=floor,
        all_objects=objects,
        boundary_rings=(((-1, -1), (1, -1), (1, 1), (-1, 1)),),
        doorway_centers={},
    )
    try:
        audit = audit_room(room, [], [grounded, floating], {})
        support = audit["decoration_support"]
        assert support[grounded.item().name]["bottom_face"]
        assert support[grounded.item().name]["center"]
        assert not support[floating.item().name]["bottom_face"]
        assert not support[floating.item().name]["center"]
    finally:
        for obj in objects:
            bpy.data.objects.remove(obj.item(), do_unlink=True)


def test_house_dispatch_respects_area_bands_and_keeps_storage(monkeypatch):
    from unittest.mock import Mock

    from infinigen2.scenes.house import furnishings

    expected = (
        (9.99, {"_no_setup": 1.0, "_bathroom_setup": 1.0}),
        (10.0, {
            "_wall_sofa_setup": 1.0, "_wall_anchored_sofa_setup": 1.0,
            "_dining_setup": 1.0, "_bed_setup": 1.0,
            "_multi_bed_setup": 0.5, "_kitchen_setup": 1.0,
        }),
        (24.0, {
            "_sofa_and_dining_setup": 2.0, "_kitchen_and_dining_setup": 1.0,
            "_bed_and_desk_setup": 1.0,
        }),
    )
    colliders = object()
    result = furnishings._empty_setup(colliders)
    names = {name for _, options in expected for name in options}
    for name in names:
        fn = Mock(return_value=result)
        fn.__name__ = name
        monkeypatch.setattr(furnishings, name, fn)
    storage = Mock(return_value=result)
    monkeypatch.setattr(furnishings, "_wall_storage_setup", storage)

    for area, options in expected:
        for target in options:
            def choose(_rng, choices):
                by_name = {fn.__name__: (fn, weight) for fn, weight in choices}
                assert {name: weight for name, (_, weight) in by_name.items()} == options
                return by_name[target][0]

            monkeypatch.setattr(furnishings.pf.control, "choice", choose)
            selected = getattr(furnishings, target)
            selected.reset_mock()
            storage.reset_mock()
            region = shapely.box(0, 0, area, 1)
            rng = np.random.default_rng(3)
            assert furnishings.setup_from_space_rand(rng, region, [], 3, colliders) == result
            selected.assert_called_once()
            storage.assert_called_once()
            assert storage.call_args.args[4] is colliders


def test_house_storage_rejects_blocking_a_reachable_door(monkeypatch):
    import bpy
    import procfunc as pf

    from infinigen2.scenes.house import furnishings
    from infinigen2.scenes.placement import collision

    storage = pf.ops.primitives.mesh_cube(size=0.6)
    region = shapely.box(0, 0, 4, 4)
    colliders = collision.collision_set([])

    def propose(_rng, wall_planes, colliders, accept_layout):
        assert not wall_planes
        storage.item().location = (0.4, 2.0, 0.3)
        bpy.context.view_layer.update()
        assert not accept_layout(storage, [])
        storage.item().location = (3.4, 3.4, 0.3)
        bpy.context.view_layer.update()
        assert accept_layout(storage, [])
        return furnishings._empty_setup(colliders)

    monkeypatch.setattr(furnishings, "wall_storage_setup_rand", propose)
    try:
        furnishings._wall_storage_setup(
            np.random.default_rng(3), region, [], 3, colliders, ((0, 2),)
        )
    finally:
        bpy.data.objects.remove(storage.item(), do_unlink=True)


def test_house_rejected_groups_preserve_input_colliders(monkeypatch):
    from unittest.mock import Mock

    from infinigen2.scenes.house import furnishings

    colliders = object()
    region = shapely.box(0, 0, 4, 4)
    for wrapper, generator, rejection in (
        (furnishings._bathroom_setup, "bathroom_setup_rand", furnishings.RejectedScene("fixture blocked")),
        (furnishings._bed_setup, "bed_setup_rand", furnishings.RejectedScene("bed blocked")),
        (furnishings._desk_setup, "desk_setup_rand", None),
    ):
        place = Mock(side_effect=rejection, return_value=None)
        monkeypatch.setattr(furnishings, generator, place)
        result = wrapper(np.random.default_rng(3), region, [], 3, colliders)
        assert result == furnishings._empty_setup(colliders)
        assert result.colliders is colliders
        place.assert_called_once()


def test_combined_house_continues_after_empty_bed_group(monkeypatch):
    from unittest.mock import Mock

    from infinigen2.scenes.house import furnishings

    colliders = object()
    empty = furnishings._empty_setup(colliders)
    desk = empty._replace(all_objects=[object()], colliders=object())
    monkeypatch.setattr(furnishings, "_bed_setup", Mock(return_value=empty))
    place_desk = Mock(return_value=desk)
    monkeypatch.setattr(furnishings, "_desk_setup", place_desk)
    result = furnishings._bed_and_desk_setup(
        np.random.default_rng(3), shapely.box(0, 0, 6, 5), [], 3, colliders
    )
    assert place_desk.call_args.args[-1] is colliders
    assert result == desk


def test_real_wall_storage_exhaustion_preserves_colliders():
    from infinigen2.scenes.placement import collision
    from infinigen2.scenes.room.wall_storage_setup import wall_storage_setup_rand
    from infinigen2.scenes.setup_utils import standalone_wall_planes

    walls = standalone_wall_planes()
    colliders = collision.collision_set(walls)
    attempts = []

    def reject(candidate, accepted):
        assert not accepted
        attempts.append(candidate.item().name)
        return False

    result = wall_storage_setup_rand(
        np.random.default_rng(3), wall_planes=walls, colliders=colliders,
        accept_layout=reject,
    )
    assert attempts, "Fixture must exercise the real placement predicate"
    assert result.colliders is colliders
    assert result.all_objects == result.storage == result.supports == []


def test_real_house_bed_rejection_keeps_room_contents():
    import bpy
    import procfunc as pf

    from infinigen2.scenes.house import furnishings
    from infinigen2.scenes.placement import collision
    from infinigen2.scenes.setup_utils import standalone_wall_planes

    existing = set(bpy.data.objects)
    try:
        walls = standalone_wall_planes(length=4.0)
        blocker = pf.ops.primitives.mesh_cube(size=20)
        colliders = collision.collision_set(walls)
        result = furnishings._bed_setup(
            np.random.default_rng(3), shapely.box(-2, -2, 2, 2), walls, 3,
            colliders, furniture=[blocker],
        )
        assert result == furnishings._empty_setup(colliders)
        assert result.colliders is colliders
        assert bpy.data.objects.get(blocker.item().name) is blocker.item()
    finally:
        for obj in set(bpy.data.objects) - existing:
            bpy.data.objects.remove(obj, do_unlink=True)


def test_real_house_dining_omits_table_when_footprint_cannot_fit():
    import bpy

    from infinigen2.scenes.house import furnishings
    from infinigen2.scenes.placement import collision

    existing = set(bpy.data.objects)
    try:
        colliders = collision.collision_set([])
        result = furnishings._dining_setup(
            np.random.default_rng(3), shapely.box(0, 0, 0.2, 0.2), [], 3, colliders
        )
        assert not result.all_objects
        assert not result.colliders.objs
    finally:
        for obj in set(bpy.data.objects) - existing:
            bpy.data.objects.remove(obj, do_unlink=True)


@pytest.mark.parametrize("branch", ["_wall_anchored_sofa_setup", "_wall_sofa_setup", "_desk_setup", "_multi_bed_setup", "_bathroom_setup"])
def test_house_group_rejects_blocked_wall(branch):
    import bpy
    import procfunc as pf

    from infinigen2.scenes.house import furnishings
    from infinigen2.scenes.placement import collision
    from infinigen2.scenes.setup_utils import standalone_wall_planes

    existing = set(bpy.data.objects)
    try:
        walls = standalone_wall_planes(length=4.0)
        blockers = []
        for x in (-0.6, -0.4, -0.2, 0.2, 0.4, 0.6):
            panel = pf.ops.primitives.mesh_cube(size=1.0)
            pf.ops.mesh.transform(panel, scale=(0.02, 12.0, 3.0))
            panel.item().location = (x, 2, 1.5)
            blockers.append(panel)
        colliders = collision.collision_set([*walls, *blockers])
        result = getattr(furnishings, branch)(
            np.random.default_rng(3), shapely.box(0, 0, 4, 4), walls, 3, colliders,
        )
        assert not result.all_objects
        assert {o.item().name for o in result.colliders.objs} == {
            o.item().name for o in colliders.objs
        }
    finally:
        for obj in set(bpy.data.objects) - existing:
            bpy.data.objects.remove(obj, do_unlink=True)


@pytest.mark.parametrize("branch", [
    "_sofa_and_dining_setup", "_kitchen_and_dining_setup", "_bed_and_desk_setup",
])
def test_combined_house_rejects_obstructed_placement(branch):
    import bpy
    import procfunc as pf

    from infinigen2.scenes.house import furnishings
    from infinigen2.scenes.placement import collision
    from infinigen2.scenes.setup_utils import standalone_wall_planes

    existing = set(bpy.data.objects)
    try:
        walls = standalone_wall_planes(length=5.0)
        blockers = []
        for x in np.arange(-0.6, 6.8, 0.2):
            panel = pf.ops.primitives.mesh_cube(size=1.0)
            pf.ops.mesh.transform(panel, scale=(0.02, 12.0, 3.0))
            panel.item().location = (x, 2.5, 1.5)
            blockers.append(panel)
        colliders = collision.collision_set([*walls, *blockers])
        result = getattr(furnishings, branch)(
            np.random.default_rng(3), shapely.box(0, 0, 6, 5), walls, 3, colliders,
        )
        assert not result.all_objects
        assert {o.item().name for o in result.colliders.objs} == {
            o.item().name for o in colliders.objs
        }
    finally:
        for obj in set(bpy.data.objects) - existing:
            bpy.data.objects.remove(obj, do_unlink=True)
