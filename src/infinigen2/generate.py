#!/usr/bin/env python
# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: Alexander Raistrick

# PYTHON_ARGCOMPLETE_OK

# ruff: noqa: I001, E402

import argparse
import ast
import inspect
import itertools
import json
import logging
import os
import pprint
import shutil
import signal
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable
import bpy
import numpy as np
from infinigen2 import context
from infinigen2 import list as list_command

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
# ruff: noqa: E402
# NOTE: logging config has to be before imports that use logging
logging.basicConfig(
    format="[%(asctime)s.%(msecs)03d] [%(module)s] [%(levelname)s] | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)

import procfunc as pf
import procfunc.compute_graph as cg
from procfunc.compute_graph.operators_info import OPERATORS_TO_FUNCTIONS
from procfunc.nodes import NODE_OPERATOR_TABLE
from procfunc.tracer import TraceLevel
from procfunc import codegen

from infinigen2.exporters.util.format import (
    ExportType,
    GT_PASS_DEFAULTS,
    MAINRENDER_PASS_DEFAULTS,
    RenderPass,
    SCENE_PASS_DEFAULTS,
)
from infinigen2.exporters.util.blender_render import DisplacementMode
from infinigen2 import GENERATORS_MANIFEST
from infinigen2.cameras import camera_with_distance_framing_objects
from infinigen2.exporters.realize_mesh import (
    bake_shared_modifier_prefixes,
    realize_scene,
)
from procfunc.util.manifest import import_item
from procfunc.util.teardown import skip_teardown_on_exit
from infinigen2.scenes.placement.retry import PlacementExhausted
from infinigen2.util.hardware_info import get_hardware_info
from infinigen2.util.scene_cleanup import delete_object
from infinigen2.util.codestats import compute_stats
from infinigen2 import graph_json
from infinigen2.util.polycount import estimated_eval_tricount

logger = logging.getLogger(__name__)


def _parse_seed(value: str) -> int:
    return int(value, 0)


def _parse_clutter_level(value: str) -> int:
    level = int(value)
    if not 0 <= level <= 100:
        raise argparse.ArgumentTypeError("clutter level must be between 0 and 100")
    return level


def get_parser():
    """Get the argument parser for the infinigen2 generate command."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "generators",
        nargs="*",
        type=str,
        help=(
            "Any sequence of generators to run, e.g. "
            "`bricks_rand material_sphere render_cycles`. The CLI chains generators "
            "together by connecting outputs to inputs. See the documentation for "
            "function names, or run `infinigen2 --list` for a list."
        ),
    )
    parser.add_argument(
        "--list",
        nargs="*",
        default=None,
        metavar="CATEGORY",
        help=(
            "List the available generators and exit, optionally filtering by category "
            "(e.g. `infinigen2 --list Scene`). Categories are case-insensitive. For "
            "more listing options (presets, custom columns, filtering) run "
            "`python -m infinigen2.list`."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/myresult"),
        help="Output directory for generated scenes and renders",
    )
    parser.add_argument(
        "--seed", type=_parse_seed, help="Random seed for reproducible generation"
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs=2,
        default=(0, 0),
        help="Frame range to render (start, end)",
    )
    parser.add_argument(
        "--exporter_frames",
        type=int,
        nargs=2,
        default=None,
        help="Frame range for Exporter generators only; defaults to --frames. "
        "Lets the scene/camera span the full range while exporters render a subset.",
    )
    parser.add_argument(
        "-d",
        "--debug",
        nargs="*",
        default=None,
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_const",
        dest="loglevel",
        default="INFO",
        const="WARNING",
    )
    parser.add_argument(
        "--loglevel",
        type=str,
        default="INFO",
        choices=logging.getLevelNamesMapping().keys(),
    )
    parser.add_argument(
        "--passes",
        type=ExportType,
        nargs="+",
        default=[ExportType.IMAGE],
        choices=list(ExportType),
        metavar="{" + ",".join(e.value for e in ExportType) + "}",
    )
    parser.add_argument(
        "--save_blend",
        nargs="?",
        default=None,
        const=True,
        help="Save a blender file to a given path, or to the output folder if not provided",
    )

    parser.add_argument(
        "--layout-json",
        action="store_true",
        help="Write layout.json from one room without a render exporter",
    )
    parser.add_argument(
        "--layout-assets",
        type=Path,
        help="JSON object mapping layout instance IDs to normalized GLB references",
    )

    parser.add_argument(
        "--validate-layout",
        action="store_true",
        help="Audit a generated living room and exit with status 1 for invalid layouts",
    )

    parser.add_argument(
        "--require-tv-viewing",
        action="store_true",
        help="Place a living-room TV only when at least one sofa has a suitable view",
    )

    parser.add_argument(
        "--retry-livingroom",
        action="store_true",
        help="Retry the living-room seating and optional TV as a group",
    )

    parser.add_argument(
        "--clutter-level",
        type=_parse_clutter_level,
        help="Adjust supported living-room decoration density from 0 to 100",
    )

    parser.add_argument(
        "--score-layout",
        action="store_true",
        help="Report required layout checks and a separate living-room preference score",
    )

    from infinigen2.scenes.house.room_outline import ROOM_SHAPES

    parser.add_argument(
        "--room-shape",
        type=str.lower,
        choices=ROOM_SHAPES,
        help="Choose a polygon outline for an unfurnished room or living room",
    )

    parser.add_argument("--custom-asset", nargs=3, action="append", metavar=("CATEGORY", "PATH", "FRONT"), default=[])
    parser.add_argument("--custom-sofa", type=Path, default=argparse.SUPPRESS)
    parser.add_argument("--custom-front", choices=["+X", "-X", "+Y", "-Y", "auto"], default=argparse.SUPPRESS)
    parser.add_argument("--adapt-outline", type=Path, help="Explicit wall centerline JSON for room adaptation")

    parser.add_argument(
        "--openings",
        type=Path,
        help="JSON file with explicit door and window placements on indexed room walls",
    )

    parser.add_argument(
        "--bedroom-access",
        action="store_true",
        help="Require a wall-aligned bed and clear storage access during bedroom placement",
    )

    parser.add_argument("--equip-kitchen", action="store_true", help="Place a cooktop and refrigerator")

    parser.add_argument("--dining-access", action="store_true", help="Preserve dining chair pullback space")

    parser.add_argument("--bathroom-access", action="store_true", help="Place an accessible bath or shower")

    parser.add_argument("--mixed-office", action="store_true", help="Require a desk workspace in the living room")

    parser.add_argument("--object-controls", type=Path, help="JSON object counts and source .blend locks")

    parser.add_argument(
        "--displacement_mode",
        type=str,
        choices=[m.name for m in DisplacementMode],
        default=DisplacementMode.DISPLACEMENT.name,
    )
    parser.add_argument(
        "--trace",
        nargs="+",
        default=None,
        choices=["codegen", "codestats", "graph"],
        help="Trace execution pipeline. Specify one or more of: codegen, codestats, graph.",
    )
    parser.add_argument(
        "--trace_level",
        type=str,
        choices=[l.name for l in TraceLevel],
        default=TraceLevel.GENERATORS.name,
        help="Trace granularity. choice() peeks through all options at >= RANDOM_CONTROL, resolves to chosen branch when finer.",
    )
    parser.add_argument(
        "-r",
        "--resolution",
        type=int,
        nargs=2,
        default=(512, 512),
        help="Resolution of the output images",
    )
    parser.add_argument(
        "-s",
        "--samples",
        type=int,
        default=1024,
        help="Number of samples for the rendering",
    )
    parser.add_argument(
        "--cpu_threads",
        type=int,
        default=8,
        help="Number of CPU threads Blender may use",
    )
    parser.add_argument(
        "--focal_length_mm",
        type=float,
        default=15,
        help="Camera focal length in mm",
    )

    parser.add_argument(
        "--cameras",
        type=int,
        nargs="+",
        default=[0],
        help="Camera indices to render (e.g. --cameras 0 1 for stereo)",
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Frames per second (overrides Blender default of 24)",
    )

    parser.add_argument(
        "--on_interrupt",
        type=str,
        choices=["delete", "cleanstate", "exit", "none"],
        default="none",
    )

    parser.add_argument(
        "--error_severity",
        nargs="*",
        default=[],
        metavar="CHECK=MODE",
        help="Set the severity of runtime checks, across the infinigen and procfunc "
        "contexts. MODE is one of " + ", ".join(context.ERROR_MODES) + ". CHECK is one "
        "of: " + ", ".join(context.check_names()),
    )

    parser.add_argument(
        "--sampling_noise_threshold",
        type=float,
        default=0.005,
        help="Cycles adaptive-sampling noise threshold (adaptive_threshold): the "
        "per-pixel noise level below which a pixel stops sampling. Raise it to let "
        "noisier pixels converge sooner; a future noise regression then trips the "
        "unconverged-samples check.",
    )

    return parser


def _make_interrupt_handler(mode: str, output: Path):
    def handler(signum, frame):
        logger.warning(f"Caught interrupt signal {signum}, on_interrupt={mode!r}")
        if mode == "delete":
            shutil.rmtree(output, ignore_errors=True)
            sys.exit(1)
        elif mode == "cleanstate":
            raise NotImplementedError("cleanstate not yet implemented")
        elif mode == "exit":
            sys.exit(1)

    return handler


_FALLBACK_CATEGORY_SEARCH_STRINGS = [
    ("Object", "objects"),
    ("Scene", "scenes"),
    ("Exporter", "exporters"),
    ("Material", "materials"),
    ("Mask", "masks"),
    ("Displacement", "displacements"),
    ("Material", "shaders.composites"),
]


def _resolve_generator(name: str) -> tuple[Callable, str]:
    manifest_varnames = GENERATORS_MANIFEST["name"].str.split(".").str[-1].values
    matches = GENERATORS_MANIFEST[manifest_varnames == name]

    if len(matches) == 1:
        res_name = matches.iloc[0]["name"]
        res_category = matches.iloc[0]["category"]
        return import_item(res_name), res_category

    if len(matches) > 1:
        raise ValueError(
            f"Multiple generators found for {name}: {matches['name'].values}"
        )

    presets = {n.rsplit(".", 1)[-1]: n for n in list_command.preset_dotted_names()}
    if name in presets:
        return import_item(presets[name]), list_command.preset_categories()[name]

    category = next(
        (
            cat
            for cat, search_str in _FALLBACK_CATEGORY_SEARCH_STRINGS
            if search_str in name
        ),
        None,
    )
    if category is None:
        raise ValueError(
            f"No generator found for {name} - no matches in manifest "
            f"and found no fallback category from options {_FALLBACK_CATEGORY_SEARCH_STRINGS}"
        )

    err = None
    try:
        return import_item(name), category
    except Exception as e:
        err = e

    raise ValueError(
        f"No generator found for {name} - no matches in manifest and import had {err=}"
    )


def _resolve_all_generators(
    generator_strs: list[str],
) -> list[tuple[str, str, Callable]]:
    """Pre-resolve all generators, importing them before tracing starts."""
    return [
        (gen_str, category, func)
        for gen_str in generator_strs
        for func, category in [_resolve_generator(gen_str.strip())]
    ]


def _scene_object_roles(return_data: dict):
    valid_objects = list(return_data.get("objects", []))
    valid_objects.extend(return_data.get("cameras", []))
    valid_objects.extend(return_data.get("lights", []))
    valid_objects.extend(return_data.get("curves", []))
    if "obj" in return_data:
        valid_objects.append(return_data["obj"])
    visible_objects = [o.item() for o in valid_objects]
    visible_objects = {
        child for root in visible_objects for child in (root, *root.children_recursive)
    }
    colliders = return_data.get("colliders")
    collider_objects = [] if colliders is None else [o.item() for o in colliders.objs]
    collider_objects = {
        child for root in collider_objects for child in (root, *root.children_recursive)
    }
    return visible_objects, collider_objects


def _record_scene_object_identity(return_data: dict) -> list[dict[str, str | bool]]:
    """Index the final objects and persist their identity in the Blender scene."""
    visible, colliders = _scene_object_roles(return_data)
    categories = {
        obj.item(): category
        for category, objects in return_data.get("semantic_objects", {}).items()
        for obj in objects
    }
    objects = sorted(visible | colliders, key=lambda o: o.name)
    locked = {obj: obj.get("infinigen_locked_id") for obj in objects if obj.get("infinigen_locked_id")}
    if locked:
        reserved = set(locked.values())
        available = (
            key for i in itertools.count(1) if (key := f"obj-{i:06d}") not in reserved
        )
        identities = {
            obj.name: locked[obj] if obj in locked else next(available) for obj in objects
        }
    else:
        identities = {obj.name: f"obj-{i:06d}" for i, obj in enumerate(objects, 1)}
    records = []
    for obj in objects:
        collider_only = obj not in visible
        category = "collider" if collider_only else categories.get(obj)
        if category is None:
            parent = obj.parent
            while parent is not None and category is None:
                category = categories.get(parent)
                parent = parent.parent
        if category is None:
            category = {"CAMERA": "camera", "LIGHT": "light", "CURVE": "curve"}.get(
                obj.type, "unknown"
            )

        instance_id = identities[obj.name]
        obj["infinigen_instance_id"] = instance_id
        obj["infinigen_semantic_category"] = category
        obj["infinigen_is_collider"] = obj in colliders
        obj["infinigen_collider_only"] = collider_only
        record = {
            "instance_id": instance_id,
            "object_name": obj.name,
            "category": category,
            "is_collider": obj in colliders,
            "collider_only": collider_only,
        }
        if obj.get("infinigen_custom_asset"):
            record["custom_asset"] = obj["infinigen_custom_asset"]
            record["custom_dimensions"] = list(obj["infinigen_custom_dimensions"])
        if obj in locked:
            record["locked"] = True
        support = obj.get("infinigen_support_name")
        if support in identities:
            support_id = identities[support]
            record["support_instance_id"] = support_id
            obj["infinigen_support_instance_id"] = support_id
        records.append(record)
    return records


def _hide_collider_viewport(return_data: dict):
    """Hide only collision helpers in saved scenes, after geometry processing."""
    visible_objects, collider_objects = _scene_object_roles(return_data)
    # Synchronize newly linked objects before accessing view-layer bases.
    layers = [layer for scene in bpy.data.scenes for layer in scene.view_layers]
    for layer in layers:
        layer.update()
    for asset in collider_objects - visible_objects:
        asset.hide_render = True
        for layer in layers:
            if layer.objects.get(asset.name) == asset:
                asset.hide_set(True, view_layer=layer)


def _cleanup_except_returnvals(return_data: dict) -> list[str]:
    visible_objects, collider_objects = _scene_object_roles(return_data)
    for asset in collider_objects - visible_objects:
        asset.hide_render = True
    valid_objects = visible_objects | collider_objects

    cleaned = []
    for asset in bpy.data.objects:
        if asset not in valid_objects:
            cleaned.append(asset.name)
            asset.name = asset.name + "_CLEANED"
            delete_object(asset)

    return cleaned


def _dummy_camera(data: dict) -> pf.CameraObject:
    camera = camera_with_distance_framing_objects(
        data["objects"], pf.Vector((1, 1, 0.4)), margin_pct=0.05, use_bbox=True
    )
    camera.item().name = "Camera"
    return camera


def _ensure_cameras_and_lights(data: dict):
    """Create dummy camera/lights if none exist. Mutates data in-place."""
    cameras = data.get("cameras", [])
    if not isinstance(cameras, cg.Proxy) and len(cameras) == 0:
        data["cameras"] = [_dummy_camera(data)]
        cameras = data["cameras"]

    lights = data.get("lights", [])
    has_environment = data.get("environment") is not None
    if not isinstance(lights, cg.Proxy) and len(lights) == 0 and not has_environment:
        light = pf.ops.primitives.point_lamp(energy=1500)
        light.item().name = "fallback_point_light"
        loc = cameras[0].item().matrix_world @ pf.Vector((0, 0.5, -1))
        pf.ops.object.set_transform(light, location=loc)
        data["lights"] = [light]


def _build_func_resolution_map(toplevel_graph) -> tuple[dict, list[str]]:
    func_resolution = {}

    for op_type, op_func in OPERATORS_TO_FUNCTIONS.items():
        func_resolution[op_func] = op_type

    for oprow in NODE_OPERATOR_TABLE:
        func_resolution[oprow.pf_func] = oprow.operator_type

    for name in dir(pf):
        if name.startswith("_"):
            continue
        obj = getattr(pf, name)
        if isinstance(obj, type) and not isinstance(obj, types.ModuleType):
            func_resolution[obj] = f"pf.{name}"

    default_resolution, import_lines = codegen.default_func_resolution_map(
        toplevel_graph, skip_funcs=set(func_resolution.keys())
    )
    func_resolution.update(default_resolution)

    specs = [toplevel_graph.outputs.spec]
    while specs:
        spec = specs.pop()
        specs.extend(spec.items)
        if spec.container is None or spec.container in func_resolution:
            continue
        module = spec.container.__module__
        name = spec.container.__name__
        import_lines.append(f"from {module} import {name}")
        func_resolution[spec.container] = name

    return func_resolution, import_lines


def _execute_trace(
    modes: list[str],
    output_folder: Path,
    generators: list[str],
    seed: int,
    pipeline_parameters: dict,
    trace_level: TraceLevel = TraceLevel.GENERATORS,
):
    resolved_generators = _resolve_all_generators(generators)
    rng = np.random.default_rng(seed)
    rng_node = pf.compute_graph.ConstantNode(value=rng, metadata={"seed": seed})

    graph = pf.trace(
        execute_generators,
        trace_level=trace_level,
        output_folder=output_folder,
        generators=resolved_generators,
        rng=rng_node,
        pipeline_parameters=pipeline_parameters,
    )

    if "codegen" in modes:
        func_resolution, import_lines = _build_func_resolution_map(graph)
        code = codegen.to_python(
            graph,
            func_resolution=func_resolution,
            import_lines=import_lines,
            toplevel_as_maincall=False,
        )
        try:
            ast.parse(code)
        except SyntaxError as e:
            logger.warning(f"Generated code has syntax error: {e}")

        dest = output_folder / "codegen.py"
        dest.write_text(code)
        logger.info(f"Generated code written to {dest}")

    if "graph" in modes:
        json_str = graph_json.to_json(graph)
        dest = output_folder / "graph.json"
        dest.write_text(json_str)
        logger.info(f"Graph JSON written to {dest}")

    if "codestats" in modes:
        stats = compute_stats(graph, trace_level=trace_level)
        pprint.pprint(stats)


def _execute_step(
    generator_str: str,
    category: str,
    generator_func: Callable,
    data: dict,
    rng: np.random.Generator,
) -> Any:
    sig = inspect.signature(generator_func)
    step_kwargs = {k: data[k] for k in sig.parameters if k in data}
    if "rng" in sig.parameters:
        step_kwargs["rng"] = rng

    result = generator_func(**step_kwargs)

    if pf.context.globals.current_trace_level is None:
        return result

    varname = generator_func.__name__.removesuffix("_rand")
    for name, val in pf.util.pytree.PyTree(result).items():
        if not isinstance(val, pf.compute_graph.Proxy):
            continue
        node_varname = f"{varname}_{name}" if name else varname
        val.node = val.node._replace(
            metadata={**val.node.metadata, "varname": node_varname}
        )

    return result


def _as_material(result: Any) -> pf.Material:
    if isinstance(result, pf.Material):
        return result
    surface = getattr(result, "surface", None)
    if surface is not None:
        return pf.Material(surface=surface, displacement=result.displacement)
    return pf.Material(surface=pf.nodes.shader.diffuse_bsdf(color=result))


def _unpack_scene(result, data: dict):
    # all_objects is the full scene set so far, not just this step's additions.
    data["objects"] = result.all_objects
    data["all_objects"] = result.all_objects
    if pf.context.globals.current_trace_level is None:
        data["semantic_objects"] = getattr(result, "semantic_objects", None) or {}
        data["tv_viewing_checks"] = getattr(result, "tv_viewing_checks", None)
        data["seating_attempts"] = getattr(result, "seating_attempts", None)
        data["boundary_rings"] = getattr(result, "boundary_rings", None)
        data["configured_openings"] = getattr(result, "configured_openings", ())
        data["opening_walls"] = getattr(result, "opening_walls", ())
        data["room_dimensions"] = getattr(result, "dimensions", None)
        data["kitchen_equipped"] = getattr(result, "kitchen_equipped", False)
        data["bathroom_requires_wet_area"] = getattr(result, "bathroom_requires_wet_area", False)
    data["cameras"] += getattr(result, "cameras", [])
    data["lights"] += getattr(result, "lights", [])
    if getattr(result, "environment", None) is not None:
        data["environment"] = result.environment
    curves = getattr(result, "curves", None)
    if curves:
        data["curves"] = list(curves)
        data["curve"] = curves[0]
    if hasattr(result, "colliders"):
        data["colliders"] = result.colliders
    if getattr(result, "dimensions", None) is not None:
        data["dimensions"] = result.dimensions
        dims = result.dimensions
        data["bbox"] = (
            np.zeros(3),
            np.array([float(dims.x), float(dims.y), float(dims.z)]),
        )


def _unpack_by_category(category: str, result, data: dict):
    match category:
        case "Material" | "MaterialOverlay":
            data["material"] = _as_material(result)
        case "Mask":
            data["mask"] = result.mask
            data["material"] = pf.Material(
                surface=pf.nodes.shader.diffuse_bsdf(color=result.mask)
            )
        case "Displacement":
            data["displacement"] = result
            data["material"] = pf.Material(
                surface=pf.nodes.shader.diffuse_bsdf(color=(0.35, 0.3, 0.25, 1.0)),
                displacement=result,
            )
        case "Object":
            data["obj"] = result.mesh
            data["objects"].append(result.mesh)
            if hasattr(result, "light") and result.light is not None:
                data.setdefault("lights", []).append(result.light)
        case "Scene":
            _unpack_scene(result, data)
        case "Environment":
            if result.environment is not None:
                data["environment"] = result.environment
            data["lights"] += result.lights
        case "Exporter":
            data["exports"] = data["exports"] + [result]
        case "Cameras":
            data["cameras"] = result if isinstance(result, list) else [result]
        case _:
            raise ValueError(f"Unknown category: {category}")


def _evaluate_layout(
    data: dict, *, score: bool, clutter_level: int | None, scene_objects: list
) -> tuple[dict, dict | None]:
    from infinigen2.scenes.placement.validation import validate_livingroom

    groups = data.get("semantic_objects", {})
    boundary_rings = data.get("boundary_rings")
    if "office_furniture" in groups or "mixed_office" in groups:
        from infinigen2.scenes.placement.office_validation import validate_office

        office = validate_office(groups, data.get("colliders"))
        if "mixed_office" in groups:
            livingroom = validate_livingroom(
                groups, data.get("colliders"), boundary_rings, data.get("configured_openings", ())
            )
            office["checks"].extend(livingroom["checks"])
            if livingroom["status"] == "FAIL":
                office["status"] = "FAIL"
        return office, None
    if "bathroom_furniture" in groups:
        from infinigen2.scenes.placement.bathroom_validation import validate_bathroom

        return validate_bathroom(
            groups, data.get("colliders"), require_wet_area=data.get("bathroom_requires_wet_area", False)
        ), None
    if "dining_furniture" in groups:
        from infinigen2.scenes.placement.dining_validation import validate_diningroom

        return validate_diningroom(groups), None
    if "kitchen_furniture" in groups:
        from infinigen2.scenes.placement.kitchen_validation import validate_kitchen

        return validate_kitchen(groups, data.get("colliders"), equipped=bool(data.get("kitchen_equipped"))), None
    if "bedroom_furniture" in groups:
        from infinigen2.scenes.placement.bedroom_validation import validate_bedroom

        return validate_bedroom(
            groups, data.get("colliders"), boundary_rings, data.get("configured_openings", ())
        ), None
    validation = validate_livingroom(
        groups, data.get("colliders"), boundary_rings, data.get("configured_openings", ())
    )
    if not score:
        return validation, None

    from infinigen2.scenes.placement.quality import score_livingroom

    quality = score_livingroom(
        validation, groups, data.get("tv_viewing_checks"), scene_objects, clutter_level, boundary_rings
    )
    return validation, quality


def _finalize_before_export(
    pipeline_parameters: dict, objects: list[pf.MeshObject]
) -> None:
    bake_shared_modifier_prefixes(objects)
    mode = pipeline_parameters.get("displacement_mode")
    if mode == DisplacementMode.REALIZE_MESH:
        realize_scene()


def execute_generators(
    output_folder: Path,
    generators: list[tuple[str, str, Callable]],
    rng: np.random.Generator,
    pipeline_parameters: dict,
) -> dict[ExportType, list[Path]]:  # noqa: C901
    data = pipeline_parameters.copy()

    data["exports"] = []
    data["lights"] = []
    data["objects"] = []
    data["cameras"] = []
    data["output_folder"] = output_folder

    # Conservative box near origin so an Environment step (which runs before any demo
    # object exists) places lights near a small demo asset, not across a huge default.
    data.setdefault("bbox", (np.array([-1.5, -1.5, 0.3]), np.array([1.5, 1.5, 2.5])))

    uv_generators = {
        "material_torus_uv",
        "material_plane_uv",
        "material_plane_horizontal_uv",
    }
    if any(gen_str in uv_generators for gen_str, _, _ in generators):
        data["vector"] = pf.nodes.shader.coord().uv
    else:
        data["vector"] = pf.nodes.shader.geometry().position

    realized = False
    generator_times = {}
    render_time_sec = 0.0

    for generator_str, category, generator_func in generators:
        gen_rng, rng = rng.spawn(2)
        start_time = time.perf_counter()

        logger.info(f"Executing {generator_str} as {generator_func.__name__}")

        if category == "Exporter" and pipeline_parameters.get("score_layout"):
            validation, quality = _evaluate_layout(
                data,
                score=True,
                clutter_level=pipeline_parameters.get("clutter_level"),
                scene_objects=_record_scene_object_identity(data),
            )
            assessment = validation if quality is None else quality
            if assessment["status"] == "FAIL":
                logger.error("Skipping exports because required layout quality checks failed")
                break

        if category == "Exporter" and not realized:
            _finalize_before_export(pipeline_parameters, data["objects"])
            realized = True

        if category == "Exporter":
            _ensure_cameras_and_lights(data)
            exp_data = dict(data)
            exp_data["frame_start"] = data["exporter_frame_start"]
            exp_data["frame_end"] = data["exporter_frame_end"]
            for cam_idx in data.get("camera_indices", [0]):
                exp_data["camera"] = data["cameras"][cam_idx]
                result = _execute_step(
                    generator_str, category, generator_func, exp_data, gen_rng
                )
                _unpack_by_category(category, result, data)
        else:
            result = _execute_step(
                generator_str, category, generator_func, data, gen_rng
            )
            _unpack_by_category(category, result, data)

        if pf.context.globals.current_trace_level is None:
            cleaned = _cleanup_except_returnvals(data)
            if cleaned:
                logger.info(
                    f"Deleting {cleaned!r}, {generator_str} created them but didnt return them"
                )

        elapsed = time.perf_counter() - start_time
        generator_times[generator_str] = elapsed
        if category == "Exporter":
            render_time_sec += elapsed

        logger.info(f"Finished {generator_str} in {elapsed:.3f}s")

    for name, elapsed in generator_times.items():
        logger.info(f"{name}: {elapsed:.3f}s")

    try:
        objects = data["objects"]
        base_tris = 0
        for obj in objects:
            item = obj.item()
            if item.type != "MESH":
                continue
            mesh = item.data
            base_tris += len(mesh.loops) - 2 * len(mesh.polygons)
        subdiv_tris, _ = estimated_eval_tricount(objects)
    except Exception as e:
        logger.warning(f"Could not count triangles for render metrics: {e}")
        base_tris, subdiv_tris = 0, 0

    data["generator_times"] = generator_times
    data["base_tris"] = base_tris
    data["subdiv_tris"] = subdiv_tris
    data["render_time_sec"] = round(render_time_sec, 3)
    return {k: v for k, v in data.items() if k not in pipeline_parameters}


def resolve_pass_argument(export_type: ExportType) -> RenderPass | None:
    for p in itertools.chain(
        MAINRENDER_PASS_DEFAULTS.values(),
        GT_PASS_DEFAULTS.values(),
        SCENE_PASS_DEFAULTS.values(),
    ):
        if p.type == export_type:
            return p
    raise ValueError(f"No default config found for {export_type}")


class _DebugFilter(logging.Filter):
    """Pass records at/above base_level always; for finer (DEBUG) records, pass only
    those from infinigen/procfunc loggers matching the -d substrings (or all if -d was
    given with no substrings). Applied at the handler so it catches loggers created
    lazily after configuration, which a one-shot per-logger level pass would miss."""

    def __init__(self, base_level: int, substrings: list[str]):
        super().__init__()
        self.base_level = base_level
        self.substrings = substrings

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= self.base_level:
            return True
        if not record.name.startswith(("infinigen", "procfunc")):
            return False
        return not self.substrings or any(s in record.name for s in self.substrings)


def _configure_log_level(args):
    base_level = logging.getLevelNamesMapping()[args.loglevel]
    if args.debug is None:
        logging.root.setLevel(base_level)
        return
    logging.root.setLevel(logging.DEBUG)
    debug_filter = _DebugFilter(base_level, args.debug)
    for handler in logging.root.handlers:
        handler.addFilter(debug_filter)


def _main():  # noqa: C901
    parser = get_parser()
    args = parser.parse_args()
    if args.layout_assets is not None and not args.layout_json:
        parser.error("--layout-assets requires --layout-json")
    if args.layout_json and (
        len(args.generators) != 1
        or not args.generators[0].startswith("room_")
        or args.trace is not None
    ):
        parser.error("--layout-json requires one room generator without tracing")
    asset_references = {}
    if args.layout_assets is not None:
        from infinigen2.exporters.layout_json import read_asset_references

        try:
            asset_references = read_asset_references(args.layout_assets)
        except (OSError, ValueError) as exc:
            parser.error(f"Invalid layout assets: {exc}")
    custom_specs = {}
    os.environ.pop("INFINIGEN2_CUSTOM_ASSETS", None)
    from infinigen2.util.custom_sofa import infer_category, resolve_front, infer_geometry_category, infer_sofa_front
    for category, path, front in args.custom_asset:
        try:
            category = infer_category(path) if category == "auto" else category
            category = infer_geometry_category(path) if category == "geometry" else category
            front = resolve_front(category, front)
        except ValueError as exc:
            parser.error(str(exc))
        if category not in {"coffee_table", "side_table", "storage"} or category in custom_specs or front not in {"+X", "-X", "+Y", "-Y"} or not Path(path).is_file():
            parser.error("Invalid or duplicate custom asset category, path or front")
        custom_specs[category] = [str(Path(path).resolve()), front]
    if custom_specs:
        if (args.generators not in (["room_livingroom_rand"], ["room_bedroom_rand"], ["room_diningroom_rand"]) or (args.generators != ["room_livingroom_rand"] and set(custom_specs) != {"storage"}) or args.trace is not None or args.object_controls is not None or not (args.save_blend or args.layout_json)):
            parser.error("Custom assets require living room or storage in bedroom/dining room, save_blend or layout-json, and no locks/trace")
        os.environ["INFINIGEN2_CUSTOM_ASSETS"] = json.dumps(custom_specs)
        args.validate_layout = True
        if args.generators == ["room_bedroom_rand"]:
            args.bedroom_access = True
    custom = getattr(args, "custom_sofa", None)
    os.environ.pop("INFINIGEN2_CUSTOM_SOFA", None)
    os.environ.pop("INFINIGEN2_CUSTOM_FRONT", None)
    if custom is not None:
        if not custom.is_file() or not getattr(args, "custom_front", None) or args.generators != ["room_livingroom_rand"] or args.trace is not None or args.object_controls is not None or not (args.save_blend or args.layout_json):
            parser.error("Custom sofa requires existing file, explicit front, living room, save_blend or layout-json, and no locks/trace")
        os.environ["INFINIGEN2_CUSTOM_SOFA"] = str(custom.resolve())
        try:
            os.environ["INFINIGEN2_CUSTOM_FRONT"] = infer_sofa_front(custom) if args.custom_front == "auto" else args.custom_front
        except ValueError as exc:
            parser.error(str(exc))
        args.validate_layout = True
    elif hasattr(args, "custom_front"):
        parser.error("--custom-front requires --custom-sofa")

    if args.list is not None:
        forwarded = ["--columns", "shortname"]
        if args.list:
            forwarded += ["--categories", *args.list]
        sys.argv = [sys.argv[0], *forwarded]
        list_command.main()
        return

    if args.trace is not None and (
        args.validate_layout
        or args.require_tv_viewing
        or args.retry_livingroom
        or args.clutter_level is not None
        or args.score_layout
        or args.room_shape is not None
        or args.openings is not None
        or args.bedroom_access
        or args.equip_kitchen
        or args.dining_access
        or args.bathroom_access
        or args.mixed_office
        or args.object_controls is not None
    ):
        parser.error("Layout checks require generated scene geometry")

    if not args.generators:
        parser.error("the following arguments are required: generators")

    args.output.mkdir(parents=True, exist_ok=True)
    _configure_log_level(args)

    try:
        context.set_error_modes(context.parse_error_modes(args.error_severity))
    except ValueError as e:
        parser.error(str(e))

    opening_specs = None
    if args.openings is not None:
        from infinigen2.scenes.house.openings import parse_openings

        try:
            opening_specs = parse_openings(json.loads(args.openings.read_text()))
        except (OSError, TypeError, ValueError) as exc:
            parser.error(f"Invalid --openings file: {exc}")

    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(8), "big")
    rng = np.random.default_rng(seed)
    pf.ops.object.clear_scene()

    if args.cpu_threads > 0:
        bpy.context.scene.render.threads_mode = "FIXED"
        bpy.context.scene.render.threads = args.cpu_threads
    logger.info(
        "Blender render threads: %s (%s mode)",
        bpy.context.scene.render.threads,
        bpy.context.scene.render.threads_mode,
    )
    bpy.context.scene.render.resolution_x = args.resolution[0]
    bpy.context.scene.render.resolution_y = args.resolution[1]
    if args.fps is not None:
        bpy.context.scene.render.fps = args.fps
    bpy.context.scene.frame_start = args.frames[0]
    bpy.context.scene.frame_end = args.frames[1]

    args.output.mkdir(parents=True, exist_ok=True)

    if args.on_interrupt != "none":
        handler = _make_interrupt_handler(args.on_interrupt, args.output)
        signal.signal(signal.SIGUSR1, handler)
        signal.signal(signal.SIGTERM, handler)

    slurm_restart_count = int(os.environ.get("SLURM_RESTART_COUNT", 0))
    exporter_frames = (
        args.exporter_frames if args.exporter_frames is not None else args.frames
    )
    pipeline_parameters = dict(
        output_folder=args.output,
        frame_start=args.frames[0],
        frame_end=args.frames[1],
        exporter_frame_start=exporter_frames[0],
        exporter_frame_end=exporter_frames[1],
        resolution=args.resolution,
        min_samples=32,
        max_samples=args.samples,
        samples_adaptive_threshold=args.sampling_noise_threshold,
        export_passes=args.passes,
        film_exposure=2.0,
        displacement_mode=getattr(DisplacementMode, args.displacement_mode),
        render_passes=[
            resolve_pass_argument(export_type) for export_type in args.passes
        ],
        render_skip_existing=slurm_restart_count > 0,
        focal_length_mm=args.focal_length_mm,
        camera_indices=args.cameras,
        require_tv_viewing=args.require_tv_viewing,
        retry_livingroom=args.retry_livingroom,
        clutter_level=args.clutter_level,
        score_layout=args.score_layout,
        room_shape=args.room_shape,
        opening_specs=opening_specs,
        enforce_bedroom_access=args.bedroom_access,
        equip_kitchen=args.equip_kitchen,
        dining_access=args.dining_access,
        bathroom_access=args.bathroom_access,
        mixed_office=args.mixed_office,
    )

    if args.trace is not None:
        _execute_trace(
            modes=args.trace,
            output_folder=args.output,
            generators=args.generators,
            seed=seed,
            pipeline_parameters=pipeline_parameters,
            trace_level=TraceLevel[args.trace_level],
        )
        return

    resolved_generators = _resolve_all_generators(args.generators)
    controls = None
    if args.object_controls is not None:
        from infinigen2.scenes.placement.object_controls import (
            ObjectControlError,
            apply_object_controls,
            read_object_controls,
        )

        if any(category == "Exporter" for _, category, _ in resolved_generators):
            parser.error("--object-controls currently supports saving .blend scenes without exporters")
        try:
            controls = read_object_controls(args.object_controls)
        except (OSError, ValueError) as exc:
            parser.error(f"Invalid object controls: {exc}")
    if args.adapt_outline is not None:
        if args.generators != ["room_livingroom_rand"] or controls is None or args.room_shape is None:
            parser.error("--adapt-outline requires living room, shape and object controls")
        pipeline_parameters["adapt_outline"] = tuple(tuple(tuple(p) for p in ring) for ring in json.loads(args.adapt_outline.read_text()))
    for option, requested, parameter in (
        ("--room-shape", args.room_shape, "room_shape"),
        ("--openings", args.openings, "opening_specs"),
        ("--bedroom-access", args.bedroom_access or None, "enforce_bedroom_access"),
        ("--equip-kitchen", args.equip_kitchen or None, "equip_kitchen"),
        ("--dining-access", args.dining_access or None, "dining_access"),
        ("--bathroom-access", args.bathroom_access or None, "bathroom_access"),
        ("--mixed-office", args.mixed_office or None, "mixed_office"),
    ):
        if requested is not None and not any(
            parameter in inspect.signature(func).parameters for _, _, func in resolved_generators
        ):
            parser.error(f"{option} requires a compatible room generator")
    try:
        results = execute_generators(
            output_folder=args.output,
            generators=resolved_generators,
            rng=rng,
            pipeline_parameters=pipeline_parameters,
        )
    except PlacementExhausted as exc:
        failure = {
            "seed": hex(seed),
            "status": "FAIL",
            "group": exc.group,
            "attempts": exc.attempts,
        }
        with open(args.output / "layout_generation_failure.json", "w") as f:
            json.dump(failure, f, indent=2)
        logger.error("%s", exc)
        raise SystemExit(1) from exc
    exports = {}
    for d in results.get("exports", []):
        for k, v in d.items():
            exports.setdefault(k, []).extend(v)
    generator_times = results.get("generator_times", {})
    scene_objects = _record_scene_object_identity(results)
    if controls is not None:
        try:
            apply_object_controls(results, scene_objects, controls)
        except ObjectControlError as exc:
            failure = {"seed": hex(seed), "status": "FAIL", "reason": str(exc)}
            with open(args.output / "object_control_failure.json", "w") as f:
                json.dump(failure, f, indent=2)
            logger.error("%s", exc)
            raise SystemExit(1) from exc
        scene_objects = _record_scene_object_identity(results)
    validation = quality = None
    if (
        args.validate_layout or args.score_layout or args.bathroom_access
        or args.mixed_office or controls is not None
    ):
        validation, quality = _evaluate_layout(
            results,
            score=args.score_layout,
            clutter_level=args.clutter_level,
            scene_objects=scene_objects,
        )
    if custom is not None and not any(r.get("custom_asset") == "sofa" and r["category"] == "sofa" and not r["collider_only"] for r in scene_objects):
        validation["status"] = "FAIL"
        validation["checks"].append({"name": "custom_sofa_present", "status": "FAIL"})
        if quality is not None:
            quality["status"] = "FAIL"
    for category in custom_specs:
        semantic_category = {"room_bedroom_rand": "bedroom_storage", "room_diningroom_rand": "dining_storage"}.get(args.generators[0], category)
        rows = [r for r in scene_objects if r["category"] == semantic_category and not r["collider_only"]]
        if not rows or any(r.get("custom_asset") != category for r in rows):
            logger.error("Custom category %s FAIL: visible=%d custom=%d", category, len(rows), sum(r.get("custom_asset") == category for r in rows))
            validation["status"] = "FAIL"
            validation["checks"].append({"name": f"custom_{category}_present", "status": "FAIL"})
            if quality is not None:
                quality["status"] = "FAIL"
    assessment = quality if quality is not None else validation
    quality_failed = (
        (args.score_layout or controls is not None or custom is not None or bool(custom_specs))
        and assessment is not None
        and assessment["status"] == "FAIL"
    )

    layout = None
    if args.layout_json and not quality_failed and (
        validation is None or validation["status"] != "FAIL"
    ):
        from infinigen2.exporters.layout_json import collect_layout

        frame = bpy.context.scene.frame_current
        try:
            layout = collect_layout(
                results, scene_objects, seed, args.frames[0], asset_references
            )
        except ValueError as exc:
            parser.error(str(exc))
        finally:
            if bpy.context.scene.frame_current != frame:
                bpy.context.scene.frame_set(frame)

    if args.save_blend and not quality_failed:
        bake_shared_modifier_prefixes(results["objects"])
        for l in [
            bpy.data.objects,
            bpy.data.materials,
            bpy.data.node_groups,
            bpy.data.meshes,
        ]:
            for obj in l:
                obj.use_fake_user = True
        for obj in bpy.data.objects:
            for mod in obj.modifiers:
                if mod.type == "SUBSURF":
                    mod.show_viewport = False
        output_path = (
            Path(args.save_blend)
            if isinstance(args.save_blend, str)
            else args.output / "scene.blend"
        )
        _hide_collider_viewport(results)
        pf.ops.file.save_blend(output_path=output_path)

    missing = [p for p in args.passes if p not in exports]
    if missing and not args.layout_json:
        logger.warning(f"Requested passes were not produced: {missing}")

    def _serialize_arg(v):
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, (list, tuple)):
            return [_serialize_arg(x) for x in v]
        if hasattr(v, "name"):
            return v.name
        return v

    metadata = {
        "args": {k: _serialize_arg(v) for k, v in vars(args).items() if k != "adapt_outline" or v is not None},
        "seed": hex(seed),
        "hardware": get_hardware_info(),
        "generator_times": generator_times,
        "scene_objects": scene_objects,
        "base_tris": results.get("base_tris"),
        "subdiv_tris": results.get("subdiv_tris"),
        "render_time_sec": results.get("render_time_sec"),
        "exports": {k.value: [str(p) for p in v] for k, v in exports.items()},
    }
    if validation is not None:
        metadata["layout_validation"] = validation
    if results.get("boundary_rings") is not None:
        metadata["room_boundary_rings"] = results["boundary_rings"]
        metadata["room_walls"] = results["opening_walls"]
    if opening_specs is not None:
        metadata["configured_openings"] = results.get("configured_openings", ())
    if results.get("seating_attempts") is not None:
        metadata["seating_attempts"] = results["seating_attempts"]
    tv_viewing_checks = results.get("tv_viewing_checks")
    tv_viewing_failed = False
    if tv_viewing_checks is not None:
        tv_viewing_failed = any(check["status"] == "FAIL" for check in tv_viewing_checks)
        viewing_status = "FAIL" if tv_viewing_failed else "PASS"
        metadata["tv_viewing"] = {
            "status": viewing_status if tv_viewing_checks else "N/A",
            "checks": tv_viewing_checks,
        }
    if quality is not None:
        metadata["layout_quality"] = quality
    with open(args.output / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    for _export_type, frames in exports.items():
        for f in frames:
            print(f)

    if (
        quality_failed
        or tv_viewing_failed
        or (validation is not None and validation["status"] == "FAIL")
    ):
        if validation is not None:
            for check in validation.get("checks", []):
                if check.get("status") == "FAIL":
                    logger.error("Layout check FAIL: %s", json.dumps(check, default=str))
        raise SystemExit(1)

    if layout is not None:
        from infinigen2.exporters.layout_json import write_layout

        write_layout(args.output / "layout.json", layout)


def main():
    with skip_teardown_on_exit():
        _main()


if __name__ == "__main__":
    main()
