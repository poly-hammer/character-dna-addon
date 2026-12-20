"""Native model ownership, input capture and evaluated carrier publication."""

from __future__ import annotations

import hashlib
import logging
import sys
import uuid

from array import array
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import bpy

from ..constants import ToolInfo
from .bindings import (
    CARRIER_MARKER,
    Target,
    add_variable,
    install_targets,
    material_targets,
    mute_targets,
    owned_curve,
    remove_targets,
    resolve_output_target,
    sync_material_targets,
    validate_targets,
)


logger = logging.getLogger(__name__)
NAMESPACE = "character_dna_native_solve_v1"
SOLVE_EXPRESSION = f"{NAMESPACE}(self, depsgraph)"
PREVIEW_EXPRESSION = f"{SOLVE_EXPRESSION} + 0 * frame"
SCHEMA_VERSION = 3
SETTINGS = (
    "auto_evaluate",
    "auto_evaluate_head",
    "auto_evaluate_body",
    "evaluate_bones",
    "evaluate_rbfs",
    "evaluate_shape_keys",
    "evaluate_texture_masks",
)
_records: dict[int, dict[str, Any]] = {}
_models: dict[tuple[str, bool], Any] = {}


@dataclass(frozen=True)
class _ModelFile:
    """Only immutable native data and file identity; never Blender RNA wrappers."""

    signature: tuple[int, ...]
    key: tuple[str, bool]
    model: Any
    module: Any


_model_files: dict[tuple[str, bool], _ModelFile] = {}
_undo_models: dict[tuple[str, bool], _ModelFile] = {}
_restoring_undo = False
_module: Any = None
_generation = 0
_errors: dict[str, str] = {}
_warnings: dict[int, str] = {}
MIGRATION_WARNING = "Legacy data detected. Run Migrate Legacy Data, then save the file."


def capability() -> tuple[bool, str]:
    """Check availability without importing private Blender APIs or development paths."""
    global _module
    if bpy.app.version[:2] not in {(5, 2), (5, 3)} or sys.version_info[:2] != (3, 13):
        return False, "RigLogic requires Blender 5.2 LTS or 5.3 with Python 3.13 bindings"
    try:
        if _module is None:
            from ..bindings import load_native_runtime

            _module = load_native_runtime()
        info = _module.capabilities()
        if info["api_version"] != 1 or info["private_blender_api"]:
            return False, "Incompatible native runtime module"
        if not info.get("blender_coordinates", False):
            return False, "Update the native RigLogic bindings and restart Blender to use native coordinates"
        for name in ("evaluate_frame", "create_frame_plan", "load_model", "create_session", "control_snapshot"):
            if not callable(getattr(_module, name, None)):
                return False, f"Native runtime is missing {name}"
    except (ImportError, OSError, RuntimeError) as error:
        return False, f"Native runtime unavailable: {error}"
    return True, "Native runtime available"


def register_driver_namespace() -> None:
    """Expose the installed callback without changing the file's script permissions.

    Blender clears this namespace on load. Its restricted driver evaluator accepts
    our expression once the callback is present; autoexec_fail can describe an
    earlier failure or an unrelated script and is not a runtime capability check.
    """
    bpy.app.driver_namespace[NAMESPACE] = solve


def _solve_driver(carrier: Any) -> Any:
    """Recognize only our live and frame-dependent preview solve expressions."""
    curve = carrier.animation_data.drivers.find('["epoch"]') if carrier.animation_data else None
    if curve is not None:
        driver = curve.driver
        if (
            driver.type == "SCRIPTED"
            and driver.use_self
            and driver.expression in (SOLVE_EXPRESSION, PREVIEW_EXPRESSION)
        ):
            return driver
    return None


def _refresh_driver(carrier: Any, *, initialized: bool) -> None:
    """Retry a failed owned driver after its callback and native session are ready."""
    driver = _solve_driver(carrier)
    if driver is None:
        return
    failed = not driver.is_valid
    if failed:
        # Restoring the namespace alone does not reset Blender's invalid-driver
        # flag. Reassign the identical expression to discard the failed bytecode.
        # This also works on linked carriers without making them local or overrides.
        driver.expression = driver.expression
    if initialized or failed:
        # An early evaluation may have returned cached outputs before hydration,
        # leaving a valid driver that still needs to run with its new session.
        carrier.update_tag()


def _file_signature(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino


def invalidate_model_file(path: str | Path) -> None:
    """Require a fresh content hash after a DNA write, even if timestamps are preserved."""
    resolved = str(Path(bpy.path.abspath(str(path))).resolve())
    for body in (False, True):
        _model_files.pop((resolved, body), None)
        _undo_models.pop((resolved, body), None)


def _model(path: str, body: bool) -> Any:
    resolved = Path(bpy.path.abspath(path)).resolve(strict=True)
    signature = _file_signature(resolved)
    source_key = (str(resolved), body)
    cached = _undo_models.get(source_key) if _restoring_undo else None
    if cached is not None and cached.module is _module and cached.signature == signature:
        _models[cached.key] = cached.model
        _model_files[source_key] = cached
        return cached.model
    # Ordinary loads/rebuilds always hash. File metadata is only a fast path for
    # undo recovery; same-size external edits can preserve modification times.
    _model_files.pop(source_key, None)
    with resolved.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    key = (digest, body)
    model = _models.get(key)
    if model is None and _restoring_undo:
        model = next(
            (entry.model for entry in _undo_models.values() if entry.key == key and entry.module is _module), None
        )
    if model is None:
        model = _module.load_model(str(resolved), body, False, True)
    if _file_signature(resolved) != signature:
        raise RuntimeError(f"DNA changed while loading: {resolved}. Retry loading the rig.")
    _models[key] = model
    _model_files[source_key] = _ModelFile(signature, key, model, _module)
    return model


def _clear_models() -> None:
    _models.clear()
    _model_files.clear()


def prepare_undo() -> None:
    """Retain only immutable DNA models while releasing all scene-dependent state."""
    snapshot = {key: entry for key, entry in _model_files.items() if _models.get(entry.key) is entry.model}
    invalidate()
    _undo_models.update(snapshot)


def restore_undo() -> None:
    """Rebind restored IDs using checked models; discard recovery state even on failure."""
    global _restoring_undo
    snapshot = _undo_models.copy()
    # Other callbacks may have evaluated during the remap. Retire those records too.
    invalidate()
    _undo_models.update(snapshot)
    _restoring_undo = True
    try:
        hydrate()
    finally:
        _restoring_undo = False
        _undo_models.clear()
        used = {id(record["model"]) for record in _records.values() if "model" in record}
        for key, model in tuple(_models.items()):
            if id(model) not in used:
                del _models[key]
        for key, entry in tuple(_model_files.items()):
            if entry.key not in _models:
                del _model_files[key]


def instance_id(instance: Any) -> str:
    """Return the persisted runtime identity without using mutable display names."""
    return instance.get("native_runtime_id", "")


def carriers(instance: Any = None) -> list[Any]:
    """Resolve original carrier IDs afresh after undo, remapping or loading."""
    return [
        obj
        for obj in bpy.data.objects
        if obj.get(CARRIER_MARKER) == 1 and (instance is None or _belongs_to(obj, instance))
    ]


def _belongs_to(carrier: Any, instance: Any) -> bool:
    component = carrier.get("component")
    if component not in {"head", "body", "switches"}:
        return False
    field = "face_board" if component == "switches" else f"{component}_rig"
    owner = getattr(instance, field, None) if hasattr(instance, "bl_rna") else instance.get(field)
    if isinstance(owner, str):
        owner = bpy.data.objects.get(owner)
    return owner is not None and carrier.get("face" if component == "switches" else "rig") == owner


def _live_records() -> list[dict[str, Any]]:
    """Drop records whose Blender carrier ID was removed outside the add-on."""
    records = []
    for key, record in tuple(_records.items()):
        try:
            record["carrier"].as_pointer()
        except ReferenceError:
            _records.pop(key, None)
            _warnings.pop(key, None)
        else:
            records.append(record)
    if not _records:
        _clear_models()
    return records


def active(instance: Any, component: str | None = None) -> bool:
    """Whether native drivers own outputs for the instance or the specified component."""
    return any(
        not record.get("paused")
        and (component is None or record["component"] == component)
        and _belongs_to(record["carrier"], instance)
        for record in _live_records()
    )


def bound_carriers(instance: Any) -> list[Any]:
    """Read active carrier ownership without traversing scene objects from the UI."""
    return [record["carrier"] for record in _live_records() if _belongs_to(record["carrier"], instance)]


def invalidate() -> None:
    """Release borrowed wrappers and sessions before graph/ID storage can disappear."""
    from .retention import clear
    from .ui_refresh import invalidate_migration

    clear()
    invalidate_migration()
    global _generation, _restoring_undo
    _generation += 1
    _records.clear()
    _clear_models()
    _undo_models.clear()
    _restoring_undo = False
    _warnings.clear()


def clear_contexts() -> None:
    """Retire completed graph sessions without accessing Blender IDs."""
    global _generation
    _generation += 1
    for record in _live_records():
        record["contexts"].clear()
        record.pop("last_context", None)


def discard(instance: Any = None) -> None:
    """Remove only owned drivers and carriers in a write-safe operator/lifecycle context."""
    from . import retention
    from .ui_refresh import invalidate_migration

    retention.clear() if instance is None else retention.forget(instance)
    invalidate_migration()
    _live_records()
    for carrier in carriers(instance):
        if carrier.library or carrier.override_library:
            continue
        remove_targets(carrier)
        _errors.pop(carrier.get("instance_id", ""), None)
        _records.pop(carrier.as_pointer(), None)
        _warnings.pop(carrier.as_pointer(), None)
        bpy.data.objects.remove(carrier, do_unlink=True)
    if not _records:
        _clear_models()
        _errors.clear()


def release_records(instance: Any = None) -> None:
    """Release sessions without removing or modifying persisted driver bindings."""
    if instance is None:
        invalidate()
        return
    _live_records()
    for carrier in carriers(instance):
        _records.pop(carrier.as_pointer(), None)
        _warnings.pop(carrier.as_pointer(), None)
    _warnings.pop(instance.as_pointer(), None)
    _errors.pop(instance_id(instance), None)


def _resolve_instance(carrier: Any, scene: Any = None) -> Any:
    scenes = [scene] if scene is not None else bpy.data.scenes
    if not carrier.library:
        for candidate in scenes:
            if candidate.library:
                continue
            properties = getattr(candidate, ToolInfo.NAME, None)
            for instance in getattr(properties, "rig_instance_list", []):
                if _belongs_to(carrier, instance):
                    return instance
    settings = dict(carrier.get("settings", {}))
    values: dict[str, Any] = {flag: bool(settings.get(flag, True)) for flag in SETTINGS}
    values["view_options"] = SimpleNamespace(active_lod=settings.get("active_lod", "lod0"))
    for component in ("head", "body"):
        path = carrier.get(f"{component}_dna_file_path", "")
        values[f"{component}_dna_file_path"] = bpy.path.abspath(path, library=carrier.library) if path else ""
    values["get"] = lambda key, default=None: carrier.get("instance_id" if key == "native_runtime_id" else key, default)
    values["name"] = carrier.get("character_name", "")
    return SimpleNamespace(**values)


def sync_settings(instance: Any, _context: Any = None) -> None:
    """Publish local evaluation settings without introducing a Scene dependency."""
    for carrier in carriers(instance):
        if carrier.library or carrier.override_library:
            continue
        settings = {flag: bool(getattr(instance, flag)) for flag in SETTINGS}
        settings["active_lod"] = instance.view_options.active_lod
        if dict(carrier.get("settings", {})) != settings:
            carrier["settings"] = settings
            carrier.update_tag()
        component = "head" if carrier["component"] == "switches" else carrier["component"]
        if not carrier.get("authoring_paused"):
            mute_targets(carrier, not (instance.auto_evaluate and getattr(instance, f"auto_evaluate_{component}")))


def sync_material_drivers(instance: Any, carrier: Any) -> None:
    """Update a bound component without rebuilding its native evaluator or other outputs."""
    from ..dna_io import get_dna_reader, release_dna_handle

    kind = carrier["component"]
    component = instance.component(kind)
    material = getattr(instance, f"{kind}_material")
    targets = []
    if material and material.node_tree and material.is_editable and not material.library:
        reader = component.dna_reader
        temporary_reader = None
        try:
            if reader is None:
                # Loading a .blend restores portable drivers before authoring caches.
                path = Path(bpy.path.abspath(component.dna_file_path))
                temporary_reader = get_dna_reader(path, data_layer="Definition")
                reader = temporary_reader
            if reader is None:
                raise ValueError(f"Could not read animated maps from {component.dna_file_path}")
            maps_offset = 9 * carrier["joint_count"] + reader.getBlendShapeChannelCount()
            if maps_offset + reader.getAnimatedMapCount() != len(carrier["outputs"]):
                raise ValueError(f"The {kind} DNA output counts have changed. Rebuild native evaluation.")
            targets = material_targets(component, reader, maps_offset, carrier)
        finally:
            release_dna_handle(temporary_reader)
    muted = not (instance.auto_evaluate and getattr(instance, f"auto_evaluate_{kind}"))
    sync_material_targets(carrier, targets, muted=muted)
    if carrier.as_pointer() not in _records:
        # A deleted driver can prevent hydration on load. Retry this component
        # once the material edit has repaired its persisted targets.
        hydrate([carrier])


def missing_components(instance: Any) -> list[str]:
    """Find enabled components that do not yet have persisted output bindings."""
    found = {carrier["component"] for carrier in carriers(instance)}
    return [
        component
        for component in ("head", "body")
        if getattr(instance, f"{component}_rig")
        and instance.auto_evaluate
        and getattr(instance, f"auto_evaluate_{component}")
        and component not in found
    ]


def _describe_carrier(carrier: Any, instance: Any) -> None:
    carrier["schema_version"] = SCHEMA_VERSION
    carrier["character_name"] = instance.name
    for component in ("head", "body"):
        path = getattr(instance, f"{component}_dna_file_path")
        carrier[f"{component}_dna_file_path"] = bpy.path.abspath(path) if path else ""
    carrier["settings"] = {flag: bool(getattr(instance, flag)) for flag in SETTINGS}
    carrier["settings"]["active_lod"] = instance.view_options.active_lod


def prepare_appended_bindings(instance: Any) -> None:
    """Replace the validated local copy's source metadata before its first solve."""
    # Another import handler may already have evaluated the source identity.
    # Even a readable source path can point at a different character's DNA.
    for carrier in carriers(instance):
        if not carrier.library and not carrier.override_library:
            _records.pop(carrier.as_pointer(), None)
            _describe_carrier(carrier, instance)


def carrier_issues(carrier: Any) -> list[str]:
    """Validate a saved graph without installing drivers or requiring live sessions."""
    issues = []
    if carrier.get("schema_version") != SCHEMA_VERSION:
        return [f"{carrier.name}: incompatible native binding schema; run Migrate Legacy Data"]
    if carrier.get("scene") is not None:
        issues.append(f"{carrier.name}: obsolete source scene dependency")
    if not carrier.is_property_overridable_library('["targets"]'):
        issues.append(f"{carrier.name}: native targets require migration for editable linking")
    if _solve_driver(carrier) is None:
        issues.append(f"{carrier.name}: missing native solve driver")
    owners = {}
    for target in carrier.get("targets", []):
        owner, path = resolve_output_target(carrier, target)
        curve = None
        if owner and owner.animation_data:
            key = owner.as_pointer()
            if key not in owners:
                # Keep RNA wrappers local to this validation, never across undo.
                owners[key] = {(curve.data_path, curve.array_index): curve for curve in owner.animation_data.drivers}
            curve = owners[key].get((path, max(0, target["index"])))
        if curve is None or not owned_curve(curve, carrier):
            issues.append(f"{carrier.name}: missing or conflicting output driver {path}")
    return issues


def requires_migration(carrier: Any) -> bool:
    """Recognize older persisted layouts, not failed sessions or corrupt current bindings."""
    version = carrier.get("schema_version", 1)
    return isinstance(version, int) and (
        version < SCHEMA_VERSION
        or (
            version == SCHEMA_VERSION
            and (carrier.get("scene") is not None or not carrier.is_property_overridable_library('["targets"]'))
        )
    )


def binding_issues(instance: Any) -> list[str]:
    """Report persisted runtime compatibility, independent of current evaluation state."""
    found = carriers(instance)
    issues = [issue for carrier in found for issue in carrier_issues(carrier)]
    issues.extend(f"Missing persisted {component} native runtime" for component in missing_components(instance))
    return issues


def adopt(instance: Any = None) -> int:
    """Hydrate saved bindings and retry failed drivers without replacing their data."""
    from .ui_refresh import invalidate_migration

    invalidate_migration()
    register_driver_namespace()
    available, reason = capability()
    if not available:
        raise RuntimeError(reason)
    _live_records()
    found = carriers(instance)
    issues = (
        binding_issues(instance)
        if instance is not None
        else [issue for carrier in found for issue in carrier_issues(carrier)]
    )
    if issues:
        raise ValueError("; ".join(issues))
    count = 0
    for carrier in found:
        key = carrier.as_pointer()
        initialized = key not in _records
        if initialized:
            _records[key] = make_record(carrier, instance)
        _refresh_driver(carrier, initialized=initialized)
        _warnings.pop(key, None)
        count += 1
    if instance is not None:
        _warnings.pop(instance.as_pointer(), None)
    return count


def native_module() -> Any:
    """Return the required, already validated native module."""
    return _module


def transform_plan(plans: list, component: str) -> array:
    """Pack the common C++ transform plan for live evaluation and authoring."""
    return array(
        "f",
        [
            value
            for item in plans
            for value in (
                item[0],
                2 | (int(item[6]) if component == "head" else 0),
                *item[2],
                *item[3],
                *item[4],
                *(value for row in item[5] for value in row),
            )
        ],
    )


def make_record(carrier: Any, instance: Any = None, *, prepared_model: tuple | None = None) -> dict[str, Any]:
    """Build a native frame plan from persisted bindings or an authoring descriptor."""
    instance = instance if instance is not None else _resolve_instance(carrier)
    component = carrier["component"]
    if component == "switches":
        return {
            "identity": instance_id(instance),
            "instance": instance,
            "carrier": carrier,
            "paused": bool(carrier.get("authoring_paused")),
            "component": component,
            "face": carrier["face"],
            "contexts": {},
            "calls": 0,
            "switches": list(carrier["switches"]),
            "visibility_start": carrier.get("visibility_start", len(carrier["switches"])),
        }
    from ..dna_io.coordinates import validate_rig_basis

    validate_rig_basis(carrier["rig"])
    if prepared_model is None:
        from ..dna_io.packing import resolve_carrier_path

        path = resolve_carrier_path(carrier["rig"], component, getattr(instance, f"{component}_dna_file_path"))
        model = _model(path, component == "body")
        info = _module.describe(_module.create_session(model))
    else:
        # Installation already hashed and loaded this exact immutable model.
        # Reuse it for the frame plan, but abort if the file changed while the
        # Blender drivers were being created. Rebuilds still perform full hashes.
        model, info, path, signature = prepared_model
        if _file_signature(path) != signature:
            raise RuntimeError(f"DNA changed while installing: {path}. Retry loading the rig.")
    record = {
        "identity": instance_id(instance),
        "instance": instance,
        "carrier": carrier,
        "paused": bool(carrier.get("authoring_paused")),
        "rig": carrier["rig"],
        "face": carrier.get("face"),
        "model": model,
        "info": info,
        "component": component,
        "contexts": {},
        "plan": array("f", carrier["plan"]),
        "gui": [(item["index"], item["name"], item["axis"]) for item in carrier.get("gui", [])],
        "raw": [(item["index"], item["name"], item["axis"]) for item in carrier["raw"]],
        "joint_count": carrier["joint_count"],
        "calls": 0,
        "bone_slots": {item["name"]: index for index, item in enumerate(carrier["joints"])},
        "input_bones": {item["name"] for item in carrier["raw"]},
    }
    from .frame import prepare

    record["frame_plan"] = prepare(record, _module)
    return record


def restore() -> None:
    """Reconstruct native sessions from saved carrier metadata without changing IDs."""
    invalidate()
    hydrate()


def hydrate(candidates: list | None = None) -> None:
    """Adopt newly loaded compatible carriers without retiring existing sessions."""
    register_driver_namespace()
    if not capability()[0]:
        return
    _live_records()
    for carrier in carriers() if candidates is None else candidates:
        try:
            if carrier.as_pointer() in _records:
                _refresh_driver(carrier, initialized=False)
                continue
            if requires_migration(carrier):
                warn_unavailable(carrier, MIGRATION_WARNING)
                continue
            issues = carrier_issues(carrier)
            if issues:
                raise ValueError("; ".join(issues))
            record = make_record(carrier)
            _records[carrier.as_pointer()] = record
            _refresh_driver(carrier, initialized=True)
            _warnings.pop(carrier.as_pointer(), None)
            _errors.pop(carrier.get("instance_id", ""), None)
        except FileNotFoundError:
            warn_unavailable(carrier, "DNA file not found. Update the DNA file path, then rebuild evaluation.")
        except Exception as error:
            _errors[carrier.get("instance_id", "")] = str(error)
            logger.exception("Unable to restore native rig runtime")


def _link_carrier(instance: Any, carrier: bpy.types.Object) -> None:
    from ..utilities.reference import has_reference_root

    scene = instance.id_data
    referenced = has_reference_root(instance)
    parent = instance.get_root_collection() if referenced else bpy.data.collections.get((instance.name, None))
    if referenced and parent is None:
        raise ValueError(f"{instance.name}: missing or ambiguous reference collection")
    if parent is None:
        parent = bpy.data.collections.new(instance.name)
    if parent not in scene.collection.children_recursive:
        scene.collection.children.link(parent)
    name = f"{instance.name}_drivers"
    collection = parent.children.get(name) if referenced else bpy.data.collections.get((name, None))
    if referenced and collection is None:
        collection = next((child for child in parent.children if child.get("character_dna_drivers")), None)
    if collection is None:
        collection = bpy.data.collections.new(name)
        if referenced:
            collection["character_dna_drivers"] = True
    if collection not in parent.children.values():
        parent.children.link(collection)
    if collection in scene.collection.children.values():
        scene.collection.children.unlink(collection)
    collection.objects.link(carrier)


def install(instance: Any) -> None:  # noqa: PLR0912, PLR0915
    """Bind initialized rig data; roll back the whole instance on failure."""
    from .eyes import install as install_eye_convergence
    from .ui_refresh import invalidate_migration

    invalidate_migration()
    available, reason = capability()
    if not available:
        raise RuntimeError(reason)
    if active(instance) or carriers(instance):
        raise RuntimeError("Rig already has native bindings; remove them before rebuilding")
    if not instance.auto_evaluate:
        return
    from ..dna_io.shape_migration import migrate_instance

    migrate_instance(instance)
    identity = instance_id(instance) or uuid.uuid4().hex
    instance["native_runtime_id"] = identity
    prepared = []
    all_targets = []
    claimed_sockets = set()
    for component in ("body", "head"):
        rig = getattr(instance, f"{component}_rig")
        if not rig or not getattr(instance, f"auto_evaluate_{component}"):
            continue
        if rig.mode == "EDIT" or rig.library or not rig.is_editable:
            raise ValueError(f"Rig is not writable in object or pose mode: {rig.name}")
        model = _model(getattr(instance, f"{component}_dna_file_path"), component == "body")
        info = _module.describe(_module.create_session(model))
        path = Path(bpy.path.abspath(getattr(instance, f"{component}_dna_file_path"))).resolve(strict=True)
        prepared_model = (model, info, path, _model_files[str(path), component == "body"].signature)
        plans = getattr(instance, f"{component}_bone_transform_plan")
        scaled = None
        if component == "head":
            manager = instance.head_manager
            indices = set().union(
                *(set(manager.getJointVariableAttributeIndices(lod)) for lod in range(info["lod_count"]))
            )
            plans = [item for item in plans if any(item[0] * 9 + axis in indices for axis in range(9))]
            # A joint whose scale no LOD varies keeps its stored scale: its three scale drivers would publish only
            # the neutral scale on every evaluation, and they were a third of the head's drivers.
            scaled = {item[0] for item in plans if any(item[0] * 9 + 6 + axis in indices for axis in range(3))}
        targets = []
        initial = array("d")
        for output_index, item in enumerate(plans):
            bone = rig.pose.bones[item[1]]
            if bone.rotation_mode != "XYZ":
                raise ValueError(f"Native output bone must use XYZ rotation: {bone.name}")
            for offset, property_name in enumerate(("location", "rotation_euler", "scale")):
                for axis in range(3):
                    if property_name != "scale" or scaled is None or item[0] in scaled:
                        targets.append(
                            Target(rig, bone.path_from_id(property_name), axis, output_index * 9 + offset * 3 + axis)
                        )
                    initial.append(getattr(bone, property_name)[axis])
        shapes_offset = len(initial)
        initial.extend([0.0] * sum(info["output_counts"][1:]))
        for blocks, positions, channels, _driven, _buffer in instance.component(component).shape_key_apply_plan:
            for position, channel in zip(positions, channels, strict=True):
                block = blocks[int(position)]
                targets.append(Target(block.id_data, block.path_from_id("value"), -1, shapes_offset + int(channel)))
                initial[shapes_offset + int(channel)] = block.value
        maps_offset = shapes_offset + info["output_counts"][1]
        rig_component = instance.component(component)
        for target in material_targets(rig_component, rig_component.dna_reader, maps_offset):
            key = (target.owner, target.path)
            if key not in claimed_sockets:
                claimed_sockets.add(key)
                targets.append(target)
                initial[target.channel] = target.owner.path_resolve(target.path)
        all_targets.extend(targets)
        prepared.append((component, rig, prepared_model, plans, targets, initial))
    validate_targets(all_targets)
    install_eye_convergence(instance.face_board)
    try:
        for component, rig, prepared_model, plans, targets, initial in prepared:
            carrier = bpy.data.objects.new(f"{instance.name}_{component}_native", None)
            carrier[CARRIER_MARKER] = 1
            carrier["token"] = uuid.uuid4().hex
            carrier["instance_id"] = identity
            _describe_carrier(carrier, instance)
            carrier["rig"] = rig
            carrier["component"] = component
            carrier["joint_count"] = len(plans)
            carrier["joints"] = [{"name": item[1]} for item in plans]
            carrier["outputs"] = initial
            carrier["epoch"] = 0.0
            carrier["preview_revision"] = 0
            carrier["plan"] = transform_plan(plans, component)
            raw_plan = instance.component(component).raw_quat_plan
            carrier["raw"] = [{"index": index, "name": name, "axis": axis} for index, name, axis in raw_plan]
            if instance.component(component).gui_control_plan and instance.face_board:
                carrier["face"] = instance.face_board
                carrier["gui"] = [
                    {"index": index, "name": name, "axis": axis}
                    for index, name, axis in instance.component(component).gui_control_plan
                ]
            _link_carrier(instance, carrier)
            carrier.hide_select = True
            carrier.empty_display_size = 0.001
            install_targets(carrier, targets)
            carrier.property_overridable_library_set('["targets"]', True)
            curve = carrier.driver_add('["epoch"]')
            assert isinstance(curve, bpy.types.FCurve)
            curve.keyframe_points.clear()
            for modifier in tuple(curve.modifiers):
                curve.modifiers.remove(modifier)
            driver = curve.driver
            assert driver is not None
            driver.use_self = True
            add_variable(driver, "preview_revision", carrier, '["preview_revision"]')
            for index, name in enumerate(sorted({name for _index, name, _axis in raw_plan})):
                bone = rig.pose.bones.get(name)
                if not bone:
                    raise ValueError(f"Missing quaternion input bone: {name}")
                for suffix, target in (("bone", bone), ("parent", bone.parent or bone)):
                    variable = driver.variables.new()
                    variable.name = f"input_{index}_{suffix}"
                    variable.type = "TRANSFORMS"
                    variable.targets[0].id = rig
                    variable.targets[0].bone_target = target.name
                    variable.targets[0].transform_type = "LOC_X"
                    variable.targets[0].transform_space = "WORLD_SPACE"
            for index, item in enumerate(carrier.get("gui", [])):
                face = instance.face_board
                bone = face.pose.bones.get(item["name"])
                if bone:
                    add_variable(
                        driver, f"gui_{index}", face, bone.path_from_id("location") + f"[{'xyz'.index(item['axis'])}]"
                    )
            if instance.component(component).gui_control_plan and instance.face_board:
                center = instance.face_board.pose.bones.get("CTRL_C_eye")
                if center:
                    for axis in range(2):
                        add_variable(
                            driver, f"center_{axis}", instance.face_board, center.path_from_id("location") + f"[{axis}]"
                        )
                switch = instance.face_board.pose.bones.get("CTRL_lookAtSwitch")
                if switch:
                    add_variable(driver, "eye_mode", instance.face_board, switch.path_from_id("location") + "[1]")
                for index, name in enumerate(("CTRL_L_eyeAim", "CTRL_R_eyeAim")):
                    if instance.face_board.pose.bones.get(name):
                        variable = driver.variables.new()
                        variable.name = f"eye_target_{index}"
                        variable.type = "TRANSFORMS"
                        variable.targets[0].id = instance.face_board
                        variable.targets[0].bone_target = name
                        variable.targets[0].transform_type = "LOC_X"
                        variable.targets[0].transform_space = "WORLD_SPACE"
            for flag in SETTINGS:
                add_variable(driver, flag, carrier, f'["settings"]["{flag}"]')
            driver.expression = SOLVE_EXPRESSION
            _records[carrier.as_pointer()] = make_record(carrier, instance, prepared_model=prepared_model)
            _warnings.pop(carrier.as_pointer(), None)
        if instance.head_rig and instance.face_board and instance.auto_evaluate_head:
            _install_switches(instance, identity)
        register_driver_namespace()
        _errors.pop(identity, None)
        _warnings.pop(instance.as_pointer(), None)
    except Exception:
        discard(instance)
        raise


def _in_view_layer(record: dict, graph: Any) -> bool:
    """A linked collection can be present through an Empty instead of its individual objects."""
    carrier = record["carrier"]
    objects = graph.view_layer.objects
    if objects.get(carrier.name) == carrier:
        return True
    if not carrier.library:
        return False
    # Cache names and IDs only. Recheck layer membership so exclusion and
    # reassignment stop evaluation without requiring a depsgraph handler.
    key = graph.as_pointer()
    instances = record.setdefault("instancers", {})
    if key in instances:
        name, uid = instances[key]
        obj = objects.get(name)
        collection = obj.instance_collection if obj and obj.instance_type == "COLLECTION" else None
        if collection and collection.session_uid == uid:
            return True
        del instances[key]
    for obj in objects:
        collection = obj.instance_collection
        if obj.instance_type == "COLLECTION" and collection and collection.all_objects.get(carrier.name) == carrier:
            instances[key] = (obj.name, collection.session_uid)
            return True
    return False


def solve(owner: Any, graph: Any) -> float:
    """Publish only the current evaluated carrier buffer, never original scene IDs."""
    from .frame import buffers, capture

    original = owner.original
    _live_records()
    record = _records.get(original.as_pointer())
    if original.get("authoring_paused"):
        return float(owner.get("epoch", 0.0))
    if record is None:
        warn_unavailable(original)
        return float(owner.get("epoch", 0.0))
    try:
        if not owner.is_evaluated or owner == record["carrier"]:
            raise RuntimeError("Native output publication requires evaluated carrier storage")
        if not _in_view_layer(record, graph):
            return float(owner.get("epoch", 0.0))
        instance = _resolve_instance(record["carrier"], graph.scene)
        component = record["component"]
        if component == "switches":
            face = record["face"].evaluated_get(graph)
            values = array(
                "d",
                [
                    float(face.pose.bones[name].location.y < 0.99)
                    if index >= record["visibility_start"]
                    else face.pose.bones[name].location.y
                    for index, name in enumerate(record["switches"])
                ],
            )
            memoryview(owner["outputs"])[:] = memoryview(values)
            record["calls"] += 1
            return float(record["calls"])
        rig = record["rig"].evaluated_get(graph)
        key = (_generation, graph.as_pointer(), owner.as_pointer(), graph.mode)
        context = record["contexts"].get(key)
        info = record["info"]
        if context is None:
            context = {
                "session": _module.create_session(record["model"]),
                "sdk": array("d", [0.0]) * sum(info["output_counts"]),
                "local": array("d", [0.0]) * (record["joint_count"] * 9),
                "published": array("d", record["carrier"]["outputs"]),
            }
            context.update(buffers(record))
            record["contexts"][key] = context
        if (
            not instance.auto_evaluate
            or not getattr(instance, f"auto_evaluate_{component}")
            or rig.data.pose_position == "REST"
        ):
            memoryview(owner["outputs"])[:] = memoryview(context["published"])
            return 0.0
        eye_aim = capture(record, context, graph)
        lod = min(int(instance.view_options.active_lod[-1]), info["lod_count"] - 1)
        _module.evaluate_frame(
            context["session"],
            record["frame_plan"],
            context["poses"],
            context["bases"],
            context["face"],
            context["spatial"],
            context["sdk"],
            context["local"],
            lod,
            instance.evaluate_rbfs,
            eye_aim,
        )
        published = memoryview(context["published"])
        count = record["joint_count"] * 9
        if instance.evaluate_bones:
            published[:count] = memoryview(context["local"])
        shapes = info["output_counts"][1]
        offset = info["output_counts"][0]
        if instance.evaluate_shape_keys:
            published[count : count + shapes] = memoryview(context["sdk"])[offset : offset + shapes]
        if instance.evaluate_texture_masks:
            published[count + shapes :] = memoryview(context["sdk"])[offset + shapes :]
        _apply_preview(record, context, owner, graph, instance)
        memoryview(owner["outputs"])[:] = published
        record["calls"] += 1
        context["revision"] = record["calls"]
        context["lod"] = lod
        record["last_context"] = context
        return float(record["calls"])
    except Exception as error:
        _errors[record["identity"]] = str(error)
        raise


def status(instance: Any) -> str:
    """Expose binding failures instead of silently reporting stale output as success."""
    warning = next(
        (_warnings[owner.as_pointer()] for owner in [instance, *carriers(instance)] if owner.as_pointer() in _warnings),
        None,
    )
    return _errors.get(instance_id(instance), warning or ("Native" if active(instance) else "Inactive"))


def warn_unavailable(carrier: Any, message: str | None = None) -> None:
    """Warn once per carrier and reason while expected runtime setup is unavailable."""
    key = carrier.as_pointer()
    if message is None:
        if key in _warnings:
            return
        message = (
            MIGRATION_WARNING
            if requires_migration(carrier)
            else "Native evaluation is not initialized. Rebuild Native Evaluation."
        )
    if _warnings.get(key) != message:
        _warnings[key] = message
        logger.warning("%s: %s", carrier.name, message)


def errors() -> list[str]:
    """Return current evaluation failures for the preferences status display."""
    return list(_errors.values())


def _component_record(instance: Any, component: str) -> dict[str, Any] | None:
    return next(
        (
            record
            for record in _live_records()
            if _belongs_to(record["carrier"], instance) and record["component"] == component
        ),
        None,
    )


def _graph_context(record: dict[str, Any], graph: Any) -> dict[str, Any]:
    carrier = record["carrier"].evaluated_get(graph)
    key = (_generation, graph.as_pointer(), carrier.as_pointer(), graph.mode)
    return record["contexts"].get(key, {})


def _store_preview(record: dict[str, Any], outputs: array, controls: dict[str, Any], shapes: dict[int, float]) -> None:
    graph = bpy.context.evaluated_depsgraph_get()
    context = _graph_context(record, graph)
    source = _module.control_snapshot(context["session"])
    carrier = record["carrier"]
    carrier["preview"] = {
        "outputs": outputs,
        "raw": array("f", controls["raw"]),
        "gui": array("f", controls["gui"]),
        "source_raw": array("f", source["raw"]),
        "source_gui": array("f", source["gui"]),
        "frame": graph.scene_eval.frame_current_final,
        "lod": context["lod"],
        "shape_overrides": {str(index): value for index, value in shapes.items()},
    }
    carrier["preview_revision"] = carrier.get("preview_revision", 0) + 1
    curve = carrier.animation_data.drivers.find('["epoch"]')
    if curve.driver.expression != PREVIEW_EXPRESSION:
        curve.driver.expression = PREVIEW_EXPRESSION
    carrier.update_tag()


def preview_controls(
    instance: Any, state: Any, component: str = "head", *, shapes: dict[int, float] | None = None
) -> bool:
    """Publish a calculated manual pose through the existing native drivers."""
    record = _component_record(instance, component)
    if (
        record is None
        or record.get("paused")
        or not (instance.auto_evaluate and getattr(instance, f"auto_evaluate_{component}"))
    ):
        return False
    reader = getattr(instance, f"{component}_dna_reader")
    controls = {
        "raw": array("f", (state.getRawControl(index) for index in range(reader.getRawControlCount()))),
        "gui": array("f", (state.getGUIControl(index) for index in range(reader.getGUIControlCount()))),
    }
    outputs = array("d", [0.0]) * (record["joint_count"] * 9)
    _module.transform_into(record["plan"], array("d", state.getJointOutputs()), outputs, component == "body")
    outputs.extend(state.getBlendShapeOutputs())
    outputs.extend(state.getAnimatedMapOutputs())
    for index, value in (shapes or {}).items():
        outputs[record["joint_count"] * 9 + index] = value
    _store_preview(record, outputs, controls, shapes or {})
    return True


def preview_shape(instance: Any, channel: int, value: float, component: str = "head") -> bool:
    """Override one shape channel without changing the currently previewed raw pose."""
    record = _component_record(instance, component)
    if record is None:
        return False
    graph = bpy.context.evaluated_depsgraph_get()
    context = _graph_context(record, graph)
    outputs = array("d", context["published"])
    outputs[record["joint_count"] * 9 + channel] = value
    controls = context.get("preview_controls") or _module.control_snapshot(context["session"])
    shapes = dict(controls.get("shape_overrides", {}))
    shapes[channel] = value
    _store_preview(record, outputs, controls, shapes)
    return True


def visible_preview(instance: Any, component: str, graph: Any) -> dict | None:
    """Return the preview actually displayed in this graph, including manual shape sliders."""
    if not (instance.auto_evaluate and getattr(instance, f"auto_evaluate_{component}")):
        return None
    record = _component_record(instance, component)
    return _graph_context(record, graph).get("preview_controls") if record and not record.get("paused") else None


def _apply_preview(record: dict[str, Any], context: dict[str, Any], owner: Any, graph: Any, instance: Any) -> None:
    context.pop("preview_controls", None)
    revision = owner.get("preview_revision", 0)
    if revision != record.get("preview_revision", 0):
        record["preview_revision"] = revision
        data = owner.get("preview")
        record["preview"] = (
            {
                **{name: array("f", data[name]) for name in ("raw", "gui", "source_raw", "source_gui")},
                "outputs": array("d", data["outputs"]),
                "frame": data["frame"],
                "lod": data["lod"],
                "shape_overrides": {int(index): value for index, value in data.get("shape_overrides", {}).items()},
            }
            if data
            else None
        )
        # Older saved previews recorded only the most recently adjusted shape.
        if data and (channel := data.get("shape_channel", -1)) >= 0:
            record["preview"]["shape_overrides"][channel] = data["outputs"][record["joint_count"] * 9 + channel]
    preview = record.get("preview")
    if preview is None:
        return
    matches = (
        graph.scene_eval.frame_current_final == preview["frame"]
        and int(instance.view_options.active_lod[-1]) == preview["lod"]
    )
    if matches:
        source = _module.control_snapshot(context["session"])
        matches = source["raw"] == preview["source_raw"] and source["gui"] == preview["source_gui"]
    if not matches:
        if graph.mode == "VIEWPORT":
            record["preview"] = None
        return
    count = record["joint_count"] * 9
    shapes = record["info"]["output_counts"][1]
    published = memoryview(context["published"])
    values = memoryview(preview["outputs"])
    for enabled, start, end in (
        (instance.evaluate_bones, 0, count),
        (instance.evaluate_shape_keys, count, count + shapes),
        (instance.evaluate_texture_masks, count + shapes, len(published)),
    ):
        if enabled:
            published[start:end] = values[start:end]
    for channel, value in preview["shape_overrides"].items():
        published[count + channel] = value
    context["preview_controls"] = preview


def ui_raw_control_value(instance: Any, index: int, graph: Any, component: str = "head") -> float | None:
    """Read the visible graph's native controls without solving or syncing the legacy SDK."""
    identity = instance_id(instance)
    if not identity:
        return None
    for record in _live_records():
        if not _belongs_to(record["carrier"], instance) or record["component"] != component:
            continue
        if record.get("paused"):
            return None
        carrier = record["carrier"].evaluated_get(graph)
        key = (_generation, graph.as_pointer(), carrier.as_pointer(), graph.mode)
        context = record["contexts"].get(key)
        if context is None or "revision" not in context:
            return 0.0
        revision = context["revision"]
        if context.get("ui_raw_revision") != revision:
            controls = context.get("preview_controls") or _module.control_snapshot(context["session"])
            context["ui_raw_values"] = controls["raw"]
            context["ui_raw_revision"] = revision
        values = context["ui_raw_values"]
        return float(values[index]) if 0 <= index < len(values) else 0.0
    return None


def mark_authoring_current(instance: Any, component: str) -> None:
    """Keep an explicit tool calculation from being overwritten by a repeated getter."""
    for record in _live_records():
        if _belongs_to(record["carrier"], instance) and record["component"] == component:
            record["authoring_revision"] = record["calls"]
            record["authoring_state"] = instance.data.get(instance.cache_key(component, "instance"))


def synchronize_authoring(instance: Any, component: str, state: Any) -> Any:
    """Populate SDK editing handles on demand, never as a live evaluation backend."""
    identity = instance_id(instance)
    if state is None or not identity:
        return state
    for record in _live_records():
        if not _belongs_to(record["carrier"], instance) or record["component"] != component:
            continue
        if record.get("paused"):
            return state
        context = record.get("last_context")
        # A rebuilt SDK state still needs the current pose even when no native
        # evaluation has occurred since the previous state was synchronized.
        if context is None or (
            record.get("authoring_revision") == record["calls"] and record.get("authoring_state") is state
        ):
            return state
        controls = context.get("preview_controls") or _module.control_snapshot(context["session"])
        for index, value in enumerate(controls["gui"]):
            state.setGUIControl(index, value)
        for index, value in enumerate(controls["raw"]):
            state.setRawControl(index, value)
        state.setLOD(context["lod"])
        manager = instance.data.get(instance.cache_key(component, "manager"))
        manager.calculate(state)
        record["authoring_revision"] = record["calls"]
        record["authoring_state"] = state
        return state
    return state


def switch_targets(instance: Any) -> tuple[list[Target], list[str], int, array]:
    """Describe face switches for both persistent drivers and explicit sampling."""
    face = instance.face_board
    targets = []
    switches = []
    values = array("d")
    for bone_name, switch_name in (
        ("CTRL_faceGUI", "CTRL_faceGUIfollowHead"),
        ("CTRL_C_eyesAim", "CTRL_eyesAimFollowHead"),
    ):
        bone = face.pose.bones.get(bone_name)
        switch = face.pose.bones.get(switch_name)
        constraint = next((item for item in bone.constraints if item.type == "CHILD_OF"), None) if bone else None
        if constraint and switch:
            targets.append(Target(face, constraint.path_from_id("influence"), -1, len(switches)))
            switches.append(switch_name)
            values.append(constraint.influence)
    visibility_start = len(switches)
    aim = face.pose.bones.get("CTRL_C_eyesAim")
    if aim and face.pose.bones.get("CTRL_lookAtSwitch"):
        for bone in [aim, *aim.children_recursive]:
            if bone != aim and bone.name.startswith(("GRP_", "LOC_")):
                continue
            visibility = bone if hasattr(bone, "hide") else bone.bone
            targets.append(Target(visibility.id_data, visibility.path_from_id("hide"), -1, len(switches)))
            switches.append("CTRL_lookAtSwitch")
            values.append(float(visibility.hide))
    return targets, switches, visibility_start, values


def _install_switches(instance: Any, identity: str) -> None:
    face = instance.face_board
    targets, switches, visibility_start, values = switch_targets(instance)
    if not targets:
        return
    validate_targets(targets)
    carrier = bpy.data.objects.new(f"{instance.name}_switches_native", None)
    carrier[CARRIER_MARKER] = 1
    carrier["token"] = uuid.uuid4().hex
    carrier["instance_id"] = identity
    _describe_carrier(carrier, instance)
    carrier["component"] = "switches"
    carrier["face"] = face
    carrier["switches"] = switches
    carrier["visibility_start"] = visibility_start
    carrier["epoch"] = 0.0
    carrier["outputs"] = values
    _link_carrier(instance, carrier)
    carrier.hide_select = True
    carrier.empty_display_size = 0.001
    install_targets(carrier, targets)
    carrier.property_overridable_library_set('["targets"]', True)
    curve = carrier.driver_add('["epoch"]')
    assert isinstance(curve, bpy.types.FCurve)
    curve.keyframe_points.clear()
    for modifier in tuple(curve.modifiers):
        curve.modifiers.remove(modifier)
    assert curve.driver is not None
    curve.driver.use_self = True
    for index, name in enumerate(switches):
        add_variable(curve.driver, f"switch_{index}", face, face.pose.bones[name].path_from_id("location") + "[1]")
    curve.driver.expression = SOLVE_EXPRESSION
    _records[carrier.as_pointer()] = make_record(carrier, instance)
