"""Discover Character Control Rig's optional import API in the active Blender session."""

from importlib import import_module
from types import ModuleType

import bpy


# Blender retains pointers to the strings returned by dynamic RNA enum callbacks.
_enum_items: dict[tuple, tuple] = {}


def get_api(context: bpy.types.Context) -> ModuleType | None:
    if getattr(context.scene, "character_control_rig", None) is None:
        return None
    for addon in context.preferences.addons:
        if addon.module.rsplit(".", 1)[-1] != "character_control_rig":
            continue
        try:
            api = import_module(f"{addon.module}.api")
        except ImportError:
            continue
        if all(callable(getattr(api, name, None)) for name in ("rig_builder_items", "build_import_control_rig")):
            return api
    return None


def rig_type_items(_operator: bpy.types.Operator, context: bpy.types.Context | None) -> tuple:
    api = get_api(context or bpy.context)
    if api is None:
        return ()
    items = tuple(api.rig_builder_items())
    return _enum_items.setdefault(items, items)
