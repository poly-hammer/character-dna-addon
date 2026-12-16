import contextlib

# third party imports
import bpy

# local imports
from ..constants import ToolInfo
from ..typing import *  # noqa: F403
from ..utilities.head_shader import INPUT_NORMAL_FORMAT


def dna_import_operator_menu_item(self: bpy.types.Menu, _: "Context"):
    if not self.layout:
        return
    self.layout.operator(f"{ToolInfo.NAME}.import_dna", text="MetaHuman DNA (.dna)")
    self.layout.operator(f"{ToolInfo.NAME}.append_or_link_metahuman", text="MetaHuman Append/Link (.blend)")


def add_dna_import_menu():
    try:
        bpy.types.TOPBAR_MT_file_import.remove(dna_import_operator_menu_item)
    finally:
        bpy.types.TOPBAR_MT_file_import.append(dna_import_operator_menu_item)


def remove_dna_import_menu():
    bpy.types.TOPBAR_MT_file_import.remove(dna_import_operator_menu_item)


def dna_packing_menu_items(self: bpy.types.Menu, _: "Context") -> None:
    """Keep manual DNA packing independent of Blender's automatic resource packing."""
    if not self.layout:
        return
    self.layout.separator()
    self.layout.operator(f"{ToolInfo.NAME}.pack_dna_files")
    self.layout.operator(f"{ToolInfo.NAME}.unpack_dna_files")


def add_dna_packing_menu() -> None:
    menu = bpy.types.TOPBAR_MT_file_external_data
    menu.remove(dna_packing_menu_items)
    menu.append(dna_packing_menu_items)


def remove_dna_packing_menu() -> None:
    bpy.types.TOPBAR_MT_file_external_data.remove(dna_packing_menu_items)


class CHARACTER_DNA_MT_rig_logic_add(bpy.types.Menu):
    bl_idname = "CHARACTER_DNA_MT_rig_logic_add"
    bl_label = "Rig Logic"

    def draw(self, _: "Context"):
        if not self.layout:
            return
        self.layout.operator(f"{ToolInfo.NAME}.add_head_texture_logic_node", text="Head Texture Logic")


def rig_logic_add_menu_item(self: bpy.types.Menu, _: "Context"):
    if not self.layout:
        return
    self.layout.menu(CHARACTER_DNA_MT_rig_logic_add.bl_idname)


def upgrade_head_shader_menu_item(self: bpy.types.Menu, context: "Context"):
    node = getattr(context, "active_node", None)
    if (
        self.layout
        and isinstance(node, bpy.types.ShaderNodeGroup)
        and node.inputs.get("wm1.head_wm1_jawOpen_msk")
        and not node.inputs.get(INPUT_NORMAL_FORMAT)
    ):
        self.layout.operator(f"{ToolInfo.NAME}.upgrade_head_texture_logic")


def add_rig_logic_texture_node_menu():
    with contextlib.suppress(ValueError):
        bpy.utils.register_class(CHARACTER_DNA_MT_rig_logic_add)
    try:
        bpy.types.NODE_MT_add.remove(rig_logic_add_menu_item)
    finally:
        bpy.types.NODE_MT_add.append(rig_logic_add_menu_item)
    bpy.types.NODE_MT_context_menu.append(upgrade_head_shader_menu_item)


def remove_rig_logic_texture_node_menu():
    bpy.types.NODE_MT_add.remove(rig_logic_add_menu_item)
    bpy.types.NODE_MT_context_menu.remove(upgrade_head_shader_menu_item)
    with contextlib.suppress(RuntimeError):
        bpy.utils.unregister_class(CHARACTER_DNA_MT_rig_logic_add)
