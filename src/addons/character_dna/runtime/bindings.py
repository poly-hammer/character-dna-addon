"""Transactional ownership of native runtime output drivers."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import bpy


CARRIER_MARKER = "character_dna_native_carrier"
DRIVER_EXPRESSION = "output + 0 * epoch"


def resolve_output_target(carrier: Any, target: Any) -> tuple[Any, str]:
    # Utilities also use the runtime controller. Resolve only when needed so
    # either package can be imported first, without an eager addon bootstrap.
    from ..utilities.reference import resolve_output_target as resolve

    owner, path = resolve(carrier, target)
    if target.get("embedded") and owner is not None:
        curve = _previous_mask_curve(Target(owner, path, target["index"], target["channel"]), carrier)
        if curve is not None:
            path = curve.data_path
    return owner, path


@dataclass(frozen=True)
class Target:
    """An original ID property channel written by one native output slot."""

    owner: Any
    path: str
    index: int
    channel: int


def add_variable(driver: Any, name: str, owner: Any, path: str) -> None:
    """Declare a driver dependency using public RNA paths."""
    variable = driver.variables.new()
    variable.name = name
    # Even assigning the existing RNA value invalidates Blender's dependencies.
    # Most carriers already match the defaults; avoid two updates per output.
    if variable.type != "SINGLE_PROP":
        variable.type = "SINGLE_PROP"
    target = variable.targets[0]
    if target.id_type != owner.id_type:
        target.id_type = owner.id_type
    target.id = owner
    target.data_path = path


def owned_curve(curve: Any, carrier: Any) -> bool:
    """Recognize only the exact runtime expression and carrier dependencies."""
    driver = curve.driver
    if driver.expression != DRIVER_EXPRESSION or len(driver.variables) != 2:
        return False
    variables = {variable.name: variable for variable in driver.variables}
    if set(variables) != {"output", "epoch"}:
        return False
    for variable in variables.values():
        if variable.type != "SINGLE_PROP" or variable.targets[0].id != carrier:
            return False
    return variables["epoch"].targets[0].data_path == '["epoch"]' and variables["output"].targets[
        0
    ].data_path.startswith('["outputs"][')


def validate_targets(targets: list[Target]) -> None:
    """Reject ambiguous writers and invalid or read-only targets before installation."""
    seen = set()
    animated = {}
    for target in targets:
        key = (target.owner.as_pointer(), target.path, target.index)
        if key in seen:
            raise ValueError(f"Duplicate native output target: {target.owner.name}:{target.path}[{target.index}]")
        seen.add(key)
        if target.owner.library or not target.owner.is_editable:
            raise ValueError(f"Native output is not editable: {target.owner.name}")
        target.owner.path_resolve(target.path)
        animation = target.owner.animation_data
        if animation and animation.drivers.find(target.path, index=max(0, target.index)):
            raise ValueError(f"Existing driver on native output: {target.owner.name}:{target.path}[{target.index}]")
        owner_key = target.owner.as_pointer()
        if owner_key not in animated:
            animated[owner_key] = _animated_channels(target.owner)
        if (target.path, max(0, target.index)) in animated[owner_key]:
            raise ValueError(f"Keyframed native output requires Python evaluation: {target.owner.name}:{target.path}")


def install_targets(carrier: Any, targets: list[Target]) -> None:
    """Install owned identity drivers with rollback on any failed write."""
    for _curve in install_targets_iter(carrier, targets):
        pass


def _set_targets(carrier: Any, targets: list) -> None:
    # Blender's array-of-properties IDProperty cannot be resized by assignment.
    if "targets" in carrier:
        del carrier["targets"]
    carrier["targets"] = targets
    carrier.property_overridable_library_set('["targets"]', True)


def _target_record(target: Target) -> dict:
    return {
        "owner": _persistent_owner(target.owner),
        "embedded": bool(target.owner.is_embedded_data),
        "path": target.path,
        "index": target.index,
        "channel": target.channel,
    }


def material_targets(component: Any, reader: Any, maps_offset: int, carrier: Any = None) -> list[Target]:
    """Match writable mask sockets, leaving existing artist drivers and animation alone."""
    material = getattr(component.instance, f"{component.kind}_material")
    if not material or material.library or not material.is_editable or not material.node_tree:
        return []
    tree = material.node_tree
    keyed = _animated_channels(tree)
    drivers = tree.animation_data.drivers if tree.animation_data else None
    targets = []
    for index, socket in component.mask_inputs(reader):
        path = socket.path_from_id("default_value")
        channel = maps_offset + index
        if (path, 0) in keyed:
            continue
        curve = drivers.find(path) if drivers is not None else None
        if curve is None or (carrier is not None and _owns_channel(curve, carrier, channel)):
            targets.append(Target(tree, path, -1, channel))
    return targets


def _owns_channel(curve: Any, carrier: Any, channel: int) -> bool:
    return owned_curve(curve, carrier) and curve.driver.variables["output"].targets[0].data_path == (
        f'["outputs"][{channel}]'
    )


def _previous_mask_curve(target: Target, carrier: Any) -> Any:
    """Blender remaps FCurve paths on a node rename, but not the saved RNA strings."""
    if not target.owner or not target.owner.animation_data:
        return None
    drivers = target.owner.animation_data.drivers
    curve = drivers.find(target.path)
    if curve is not None and _owns_channel(curve, carrier, target.channel):
        return curve
    # A rename changes only the node prefix. Also require an exact carrier and
    # output channel match, and leave ambiguous or artist-edited curves alone.
    _, separator, socket_path = target.path.rpartition("].inputs[")
    if not separator:
        return None
    candidates = [
        curve
        for curve in drivers
        if curve.data_path.endswith(separator + socket_path) and _owns_channel(curve, carrier, target.channel)
    ]
    return candidates[0] if len(candidates) == 1 else None


def sync_material_targets(carrier: Any, desired: list[Target], *, muted: bool) -> None:
    """Reconcile only material entries in a component carrier's persisted binding plan."""
    # The material owns the embedded shader tree. Bone and shape targets use
    # standalone IDs and must retain both their curves and their saved records.
    previous = []
    for item in carrier.get("targets", []):
        if item.get("embedded"):
            material = item.get("owner")
            tree = material.node_tree if material else None
            previous.append(Target(tree, item["path"], item["index"], item["channel"]))
    desired_set = set(desired)
    missing = [
        target
        for target in desired
        if not target.owner.animation_data or target.owner.animation_data.drivers.find(target.path) is None
    ]
    if not missing and len(previous) == len(desired) and set(previous) == desired_set:
        return

    # Publish the new records once. If a socket rejects its driver, roll back
    # before removing drivers from the previously assigned material.
    records = [dict(item) for item in carrier.get("targets", [])]
    retained = [item for item in records if not item.get("embedded")]
    missing_set = set(missing)
    retained.extend(_target_record(target) for target in desired if target not in missing_set)
    for _tree, curve in _install_targets_iter(carrier, missing, previous=records, retain=retained):
        curve.mute = muted
    for target in set(previous) - desired_set:
        curve = _previous_mask_curve(target, carrier)
        if curve and Target(target.owner, curve.data_path, target.index, target.channel) not in desired_set:
            target.owner.animation_data.drivers.remove(curve)


class _DriverValidation:
    """Reuse RNA array validation without skipping per-target ownership checks."""

    def __init__(self):
        self.arrays = {}
        self.bone_properties = set()

    @staticmethod
    def _bone_schema(target: Target) -> tuple | None:
        parent, separator, property_name = target.path.rpartition(".")
        if (
            separator
            and property_name in {"location", "rotation_euler", "scale"}
            and parent.startswith("pose.bones[")
            and isinstance(target.owner.path_resolve(parent), bpy.types.PoseBone)
        ):
            return target.owner.as_pointer(), property_name
        return None

    def validated(self, target: Target) -> bool:
        if target.index < 0:
            return False
        key = target.owner.as_pointer(), target.path
        if key not in self.arrays and self._bone_schema(target) in self.bone_properties:
            self.arrays[key] = 3
        return 0 <= target.index < self.arrays.get(key, 0)

    def remember(self, target: Target) -> None:
        if target.index >= 0:
            value = target.owner.path_resolve(target.path)
            if hasattr(value, "__len__"):
                self.arrays[target.owner.as_pointer(), target.path] = len(value)
                schema = self._bone_schema(target)
                if schema is not None:
                    self.bone_properties.add(schema)


def install_targets_iter(carrier: Any, targets: list[Target], *, append: bool = False) -> Iterator:
    """Install targets in resumable steps, retaining existing drivers when appending."""
    previous = [dict(item) for item in carrier.get("targets", [])] if append else []
    yield from _install_targets_iter(carrier, targets, previous=previous, retain=previous)


def _install_targets_iter(carrier: Any, targets: list[Target], *, previous: list, retain: list) -> Iterator:
    validate_targets(targets)
    installed = []
    records = retain + [_target_record(target) for target in targets]
    _set_targets(carrier, records)
    template_owner = template = None
    validation = _DriverValidation()
    try:
        for target in targets:
            curve = None
            if template is None or not validation.validated(target):
                curve = (
                    target.owner.driver_add(target.path)
                    if target.index < 0
                    else target.owner.driver_add(target.path, target.index)
                )
                installed.append((target, curve))
                validation.remember(target)
            if template is None:
                curve.keyframe_points.clear()
                for modifier in tuple(curve.modifiers):
                    curve.modifiers.remove(modifier)
                add_variable(curve.driver, "output", carrier, f'["outputs"][{target.channel}]')
                add_variable(curve.driver, "epoch", carrier, '["epoch"]')
                curve.driver.expression = DRIVER_EXPRESSION
                if len(targets) > 1:
                    # Keep a private template: callers may mute or edit the
                    # yielded curves before the next resumable step.
                    template_owner = bpy.data.objects.new("NativeOutputTemplate", None)
                    template = template_owner.animation_data_create().drivers.from_existing(src_driver=curve)
            else:
                # driver_add above still performs Blender's property/index
                # validation. Copy the immutable variables in C, then replace
                # that empty curve without repeating their RNA assignments.
                drivers = target.owner.animation_data.drivers
                copied = drivers.from_existing(src_driver=template)
                installed.append((target, copied))
                copied.data_path = target.path
                copied.array_index = max(0, target.index)
                copied.driver.variables["output"].targets[0].data_path = f'["outputs"][{target.channel}]'
                if curve is not None:
                    drivers.remove(curve)
                    installed[-2:] = [(target, copied)]
                curve = copied
            yield target.owner, curve
    except BaseException:
        remaining = {}
        for target, curve in reversed(installed):
            try:
                animation = target.owner.animation_data
                if animation is None:
                    continue
                owner = target.owner.as_pointer()
                if owner not in remaining:
                    remaining[owner] = {item.as_pointer() for item in animation.drivers}
                pointer = curve.as_pointer()
                if pointer in remaining[owner]:
                    animation.drivers.remove(curve)
                    remaining[owner].remove(pointer)
            except ReferenceError:
                # A resumable caller may already have removed its yielded curve.
                pass
        _set_targets(carrier, previous)
        raise
    finally:
        if template_owner is not None:
            bpy.data.objects.remove(template_owner, do_unlink=True)


def remove_shape_targets(carrier: Any) -> set[int]:
    """Detach only Key outputs before an importer replaces their datablocks."""
    remaining, owners = [], set()
    for item in carrier.get("targets", []):
        owner, path = resolve_output_target(carrier, item)
        if owner is not None and owner.id_type == "KEY":
            owners.add(owner.as_pointer())
            curve = (
                owner.animation_data.drivers.find(path, index=max(0, item["index"])) if owner.animation_data else None
            )
            if curve is not None and owned_curve(curve, carrier):
                _remove_driver(owner, path, item["index"])
        else:
            remaining.append(dict(item))
    if owners:
        _set_targets(carrier, remaining)
    return owners


def mute_targets(carrier: Any, muted: bool) -> None:
    """Release output channels immediately without deleting their portable bindings."""
    owners = {}
    for item in carrier.get("targets", []):
        owner, path = resolve_output_target(carrier, item)
        if owner is None or owner.animation_data is None:
            continue
        identity = owner.as_pointer()
        if identity not in owners:
            owners[identity] = {(curve.data_path, curve.array_index): curve for curve in owner.animation_data.drivers}
        curve = owners[identity].get((path, max(0, item["index"])))
        if curve and curve.mute != muted and owned_curve(curve, carrier):
            curve.mute = muted
            owner.update_tag()


def remove_targets(carrier: Any) -> None:
    """Remove only recorded, still-owned drivers; preserve user replacements."""
    for item in carrier.get("targets", []):
        owner, path = resolve_output_target(carrier, item)
        if owner is None or owner.animation_data is None:
            continue
        curve = owner.animation_data.drivers.find(path, index=max(0, item["index"]))
        if curve and owned_curve(curve, carrier):
            _remove_driver(owner, path, item["index"])


def _remove_driver(owner: Any, path: str, index: int) -> None:
    if index < 0:
        owner.driver_remove(path)
    else:
        owner.driver_remove(path, index)


def _persistent_owner(owner: Any) -> Any:
    if not owner.is_embedded_data:
        return owner
    for collection in (bpy.data.materials, bpy.data.worlds, bpy.data.lights, bpy.data.scenes):
        for candidate in collection:
            if getattr(candidate, "node_tree", None) == owner:
                return candidate
    raise ValueError(f"Cannot resolve embedded native output owner: {owner.name}")


def _animated_channels(owner: Any) -> set[tuple[str, int]]:
    animation = owner.animation_data
    if not animation:
        return set()
    assignments = [(animation.action, getattr(animation, "action_slot", None))]
    for track in animation.nla_tracks:
        assignments.extend((strip.action, getattr(strip, "action_slot", None)) for strip in track.strips)
    channels = set()
    for action, slot in assignments:
        if not action:
            continue
        if hasattr(action, "layers") and action.is_action_layered:
            for layer in action.layers:
                for strip in layer.strips:
                    for bag in strip.channelbags:
                        if slot is None or bag.slot_handle == slot.handle:
                            channels.update((curve.data_path, curve.array_index) for curve in bag.fcurves)
        else:
            channels.update((curve.data_path, curve.array_index) for curve in action.fcurves)
    return channels
