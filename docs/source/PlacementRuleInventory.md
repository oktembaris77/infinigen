# Infinigen2 placement rule inventory

Single-room CLI dispatch is `generate._main -> execute_generators ->
_unpack_scene -> _evaluate_layout`. The first matching semantic room group
selects the validator. Mixed offices combine their office and living-room
reports. A failed physical check makes the result FAIL. An unclassified room
can report N/A. Placement rejection and final validation are separate paths.

| Domain and scope | Trigger, rule and threshold | Rejection and test evidence |
|---|---|---|
| Shared placement, `setup_utils.retry_place` | FCL intersection and caller acceptance predicate on each candidate. All enabled predicates must pass. Wall storage uses 32 random attempts per candidate, then the custom-storage fallback where applicable. | Exhaustion returns None. V2.19 HF3 records collisions, back support and custom presence. |
| Footprint, `polygon_clearance.footprint_inside` | Complete oriented bounding-box footprint must fit inside the floor polygon buffered by 0.01 m. | Outside object fails. Concave overhang in `test_layout_validation`; positive and negative polygons in `test_polygon_clearance`. |
| Passage and doors, `polygon_clearance`, `validation._entrance_checks` | 0.60 m clear width. Usable standing space must remain connected. Entry samples 0.35 m inward from room edge. | Blocked or disconnected approach fails. `test_room_openings`, `test_house_audit`, V2.01 three-house audit. |
| Living-room physical rules, `validate_livingroom` | Visible furniture outline; five bottom points within 0.03 m of floor for bulky items; FCL walls, bulky pairs and door keepouts; TV center-supported by its parent stand within 0.03 m. | Every rule has a reported failure variant in `test_layout_validation`. |
| Living-room furniture relationships, `seating_relationships` | Sofa-relative side table gap at most 0.275 m, coffee table reach at most 0.95 m, rug overlap in front and coffee-table center within 0.225 m of rug center. | Inapplicable groups report N/A where defined. Misaligned, far or off-center fixtures checked in `test_seating_relationships`. |
| TV viewing, `tv_viewing.tv_view_score` | 0.8 to 3.2 screen diagonals, seat angle up to 50 degrees, screen angle up to 45 degrees, sightline tolerance 0.005 m. | Score None rejects an unusable pose. Positive, blocked, too far and wrong angle cases in `test_tv_viewing`. |
| Bedroom, `validate_bedroom` | A bed is required. Bed, stands and wardrobes must fit and have bottom support within 0.03 m. Bed head support uses a 0.20 m placement envelope with 1.5 percent tolerance. Nightstand must overlap the head-half side region and have alignment greater than 0.9. Wardrobe approach box is 0.60 × 0.60 × 1.50 m. | Missing bed, wrong wall side, wrong nightstand position and blocked wardrobe in `test_bedroom_access`. Custom wardrobe acceptance in V2.19 HF3. |
| Kitchen, `validate_kitchen` | Counter and sink required, cooker and fridge also required in equipped mode. Sink footprint covered by counter with 0.01 m allowance. Cooktop bottom gap at most 0.015 m. Counter approach box 0.60 × 0.60 × 1.50 m centered 0.38 m beyond front. | Missing appliance, unsupported cooker, displaced sink and blocked fridge in `test_kitchen_access`. V2.22 missing-sink holdout. |
| Dining, `validate_diningroom` | At least one table and two chairs. Chair faces table within 50 degrees and 2.5 m. Pullback sweep 0.45 m, floor allowance 0.01 m and new obstacle overlap threshold 0.0001 m². | Reverse chair and blocked pullback in `test_dining_access`. Category presence and custom storage in V2.19 HF3. |
| Bathroom, `validate_bathroom` | Sink and toilet required, wet area required when requested. Fixture footprints inside room. Bathtub tries either long edge with 0.30 m offset and 0.50 × 0.50 × 1.60 m probe. Other fixtures use their front-clearance box. | Missing essentials, blocked access and outside footprint in `test_bathroom_validation`. V2.22 wet-area negative and positive cases. |
| Office, `validate_office` | Desk, chair and monitor required. Mixed rooms also need sofa zone. Chair uses dining orientation rule; monitor faces chair with normalized dot above 0.7 and center sits within 0.03 m of desk. | Unsupported and reversed monitor plus missing mixed zone in `test_office_validation`. |
| Openings and identity, `house/openings.py` and `placement/object_controls.py` | Valid sizes, wall fit, signed door swing clearance, unique lock IDs and exact requested category counts. | Invalid specs, overflow, duplicate openings and lock/count failures in `test_room_openings`, `test_object_controls` and `test_room_adaptation`. |
| Decor support, `decoration_objects._bake_and_filter` | With strict support, all five bottom samples must hit the selected support within 0.012 m. Supported small items record their support identity. | Reject before collision culling. Grounded and floating controls in `test_house_audit`; V2.01 support audit verified all retained decorations. |
| House assembly, `house_furnished_rand -> furnish_house_room_rand -> setup_from_space_rand` | Floor plan chooses groups by area. Below 10 m² choose empty or bathroom; at least 24 m² uses combined group options; intermediate areas select normal furniture groups. Each completed room updates colliders for the next. | Shared doorway and mounted hardware checks in V2.01 three-house audit. Raw contacts are tracked separately from semantic support. |

## Evidence boundaries

Original CLI seeds 0–5 match the saved baseline. The two 7 × 7 × 3 m living
rooms passed independent validation. Three two- and three-room houses were
audited for footprints, opening approaches and support. The generated rule
evidence report lists observations from saved metadata and distinguishes
PASS, FAIL and N/A.

The table is an inventory of current rule families and major mechanics.
Reporting all rule names and source branches does not prove a test ran every
caller-specific path. Keep unobserved or partly tested conditions open. In
particular, independent positive and negative traces for every house group
branch and every optional room fixture have not been established.

## House rejection cases

The real wall-storage placer was exercised with a rejecting layout predicate
and retained the original collider set. A blocked bed setup exhausts wall
poses and the house wrapper returns an empty group with its original colliders.
A dining setup whose table and floor clearance cannot fit the room bounds
returns an empty group before sampling a center. These regressions join the
shared-door obstruction, mounted fixture and decor support checks.

A blocked-wall fixture runs the real wall-sofa, wall-anchored sofa, desk,
multi-bed and bathroom house setup functions. Each returns no newly placed
objects and retains the original collider membership.
