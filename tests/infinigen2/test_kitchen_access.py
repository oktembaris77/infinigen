import procfunc as pf

from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.kitchen_validation import validate_kitchen
from infinigen2.scenes.room.kitchen_appliances import appliance_front_clear, cooktop


def _box(size, position):
    obj = pf.ops.primitives.mesh_cube(size=1)
    pf.ops.mesh.transform(obj, scale=size)
    obj.item().location = position
    return obj


def test_kitchen_reports_missing_required_appliances():
    result = validate_kitchen({}, ccol.collision_set([]), equipped=True)
    assert result["status"] == "FAIL"
    assert {check["rule"] for check in result["checks"]} == {
        "required_countertop",
        "required_sink",
        "required_cooktop",
        "required_refrigerator",
    }
    assert all(check["status"] == "FAIL" for check in result["checks"])


def test_kitchen_rejects_unsupported_cooktop_and_displaced_sink():
    counter = _box((0.65, 1.2, 0.9), (0, 0, 0.45))
    sink = _box((0.30, 0.35, 0.10), (0, -0.3, 0.89))
    hob = cooktop()
    hob.item().location = (0, 0, 1.05)
    hob.item()["infinigen_support_name"] = counter.item().name
    colliders = ccol.collision_set([counter, sink, hob])
    groups = {"countertop": [counter], "sink": [sink], "cooktop": [hob]}
    report = validate_kitchen(groups, colliders)
    assert any(
        c["rule"] == "cooktop_support" and c["status"] == "FAIL"
        for c in report["checks"]
    )
    hob.item().location.z = 0.914
    sink.item().location.y = -2
    colliders = ccol.collision_set([counter, sink, hob])
    report = validate_kitchen(groups, colliders)
    assert any(
        c["rule"] == "cooktop_support" and c["status"] == "PASS"
        for c in report["checks"]
    )
    assert any(
        c["rule"] == "sink_within_counter" and c["status"] == "FAIL"
        for c in report["checks"]
    )


def test_refrigerator_approach_rejects_blocker():
    fridge = _box((0.65, 0.60, 1.7), (0, 0, 0.85))
    blocker = _box((0.3, 0.5, 1), (0.61, 0, 0.5))
    assert appliance_front_clear(fridge, ccol.collision_set([]))
    assert not appliance_front_clear(fridge, ccol.collision_set([blocker]))
