# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import logging
from collections.abc import Callable
from dataclasses import dataclass

import bpy
import procfunc as pf

from infinigen2.scenes.placement.retry import PlacementExhausted, repeat_attempts
from infinigen2.scenes.room.sofa_setup import SofaSetupResult, TVSetupResult
from infinigen2.util.scene_cleanup import delete_objects

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SeatingResult:
    sofas: SofaSetupResult
    tv_setups: list[TVSetupResult]
    attempts: int


def _object_tree(roots: list[pf.MeshObject]) -> set[bpy.types.Object]:
    keep = set()
    for root in roots:
        obj = root.item()
        keep.add(obj)
        keep.update(obj.children_recursive)
    return keep


def retry_seating_group(
    rng: pf.RNG,
    make_sofas: Callable[[pf.RNG], SofaSetupResult],
    make_tvs: Callable[[pf.RNG, SofaSetupResult], list[TVSetupResult]],
    attempts: int = 3,
    first_rngs: tuple[pf.RNG, pf.RNG] | None = None,
    accept_group: Callable[[SofaSetupResult, list[TVSetupResult]], bool] | None = None,
) -> SeatingResult:
    """Prefer a compatible TV group and retain a seating-only fallback."""
    initial_objects = set(bpy.data.objects)
    keep = initial_objects.copy()
    fallback = None
    count = 0

    def attempt(attempt_rng: pf.RNG) -> SeatingResult | None:
        nonlocal fallback, keep, count
        count += 1
        sofa_rng, tv_rng = (
            first_rngs if count == 1 and first_rngs else attempt_rng.spawn(2)
        )
        sofas = make_sofas(sofa_rng)
        if sofas.sofas and (accept_group is None or accept_group(sofas, [])):
            tvs = make_tvs(tv_rng, sofas)
            if tvs and (accept_group is None or accept_group(sofas, tvs)):
                roots = sofas.all_objects + [
                    obj for tv in tvs for obj in tv.all_objects
                ]
                keep = initial_objects | _object_tree(roots)
                return SeatingResult(sofas, tvs, count)
            if fallback is None:
                fallback = sofas
                keep = initial_objects | _object_tree(sofas.all_objects)
        delete_objects(obj for obj in bpy.data.objects if obj not in keep)
        return None

    try:
        result = repeat_attempts(attempt, rng, attempts)
        if result is not None:
            logger.info("Accepted living-room seating and TV on attempt %d", count)
            return result
        if fallback is not None:
            logger.info(
                "Accepted living-room seating without a TV after %d attempts", count
            )
            return SeatingResult(fallback, [], count)
        raise PlacementExhausted("livingroom_seating", count)
    except BaseException:
        keep = initial_objects
        raise
    finally:
        delete_objects(obj for obj in bpy.data.objects if obj not in keep)
