"""Check the wall-centerline to room-boundary conversion used by house audits."""

import numpy as np
import shapely

from scripts.audit_v201_house import doorway_approach
from infinigen2.scenes.placement.polygon_clearance import (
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
