"""RigLogic shaders keep the mask atlas belonging to the head they shade."""

from pathlib import Path

import bpy

from character_dna import utilities
from character_dna.components.head import CharacterComponentHead
from character_dna.constants import MASKS_TEXTURE, MASKS_TEXTURE_FILE_PATH, UV_MAP_NAME
from character_dna.ui.callbacks import get_head_texture_logic_node


SCAN_STORE = MASKS_TEXTURE_FILE_PATH.parents[2] / "editors/shared/resources/dna/3d_scan_store"


def _mask_paths(material):
    root = get_head_texture_logic_node(material)
    assert root and root.node_tree
    seen = set()
    paths = []
    pending = [root.node_tree]
    while pending:
        tree = pending.pop()
        if tree in seen:
            continue
        seen.add(tree)
        for node in tree.nodes:
            if node.type == "GROUP":
                pending.append(node.node_tree)
            if node.type in ("UVMAP", "NORMAL_MAP"):
                assert node.uv_map == UV_MAP_NAME
            if node.type == "TEX_IMAGE" and node.label == MASKS_TEXTURE:
                paths.append(Path(bpy.path.abspath(node.image.filepath)))
    return paths


def test_operator_isolates_manual_shader_groups_by_head_uv_layout(empty_character_scene):
    props = empty_character_scene.character_dna
    objects = []
    expected = []
    for name in ("head", "full_body", "MetaHuman", "head_again"):
        obj = bpy.data.objects.new(name, bpy.data.meshes.new(name))
        empty_character_scene.collection.objects.link(obj)
        material = utilities.create_new_material(name)
        obj.data.materials.append(material)
        instance = props.rig_instance_list.add()
        instance["name"] = name
        instance["head_mesh"] = obj
        if name != "MetaHuman":
            directory = SCAN_STORE / name.removesuffix("_again")
            instance.head_dna_file_path = str(directory / "head.dna")
            expected.append(directory / "combined_masks.png")
        else:
            expected.append(MASKS_TEXTURE_FILE_PATH)
        objects.append(obj)

    # Keep the rig list parked on MetaHuman while editing each material in the Shader Editor.
    props.rig_instance_list_active_index = 2
    full_body_rig = bpy.data.objects.new("Full Body Armature", bpy.data.armatures.new("Full Body Armature"))
    empty_character_scene.collection.objects.link(full_body_rig)
    props.rig_instance_list[1].head_rig = full_body_rig
    lod = bpy.data.objects.new("Scan LOD1", bpy.data.meshes.new("Scan LOD1"))
    empty_character_scene.collection.objects.link(lod)
    lod.modifiers.new("Armature", "ARMATURE").object = full_body_rig
    lod_material = utilities.create_new_material("Pinned LOD1")
    lod.data.materials.append(lod_material)
    area = next(area for area in bpy.context.screen.areas if area.type == "VIEW_3D")
    area.type = "NODE_EDITOR"
    area.ui_type = "ShaderNodeTree"
    window = next(region for region in area.regions if region.type == "WINDOW")
    try:
        with bpy.context.temp_override(area=area, region=window):
            for obj in objects:
                bpy.context.view_layer.objects.active = obj
                area.spaces.active.path.start(obj.active_material.node_tree)
                assert bpy.ops.character_dna.add_head_texture_logic_node() == {"FINISHED"}
            # Keep the head-only object active while the editor is pinned to a
            # full-body LOD1 shader that is absent from the LOD0 material slots.
            area.spaces.active.pin = True
            area.spaces.active.path.start(lod_material.node_tree)
            assert bpy.ops.character_dna.add_head_texture_logic_node() == {"FINISHED"}
            assert _mask_paths(lod_material) == [expected[1]]
        for obj, path in zip(objects, expected, strict=True):
            assert _mask_paths(obj.active_material) == [path]
        roots = [get_head_texture_logic_node(obj.active_material).node_tree for obj in objects]
        assert len(set(roots)) == 3 and roots[0] == roots[-1]
        assert [root.name for root in roots[:3]] == [
            "Head Texture Logic (3D Scan Store Head)",
            "Head Texture Logic (3D Scan Store Full Body)",
            "Head Texture Logic",
        ]
    finally:
        area.type = "VIEW_3D"


def test_import_configures_scan_store_shader_without_external_maps(empty_character_scene):
    occupied_name = utilities.create_new_material("head_shader")
    instances = []
    for name in ("head", "full_body"):
        source = SCAN_STORE / name / "head.dna"
        instance = empty_character_scene.character_dna.rig_instance_list.add()
        instance["name"] = f"Scan_{name}"
        component = CharacterComponentHead(
            rig_instance=instance, dna_file_path=source, load_texture_maps=False, bulk_scene=(name == "full_body")
        )
        component.import_materials()
        instances.append(instance)
    for instance, name in zip(instances, ("head", "full_body"), strict=True):
        assert _mask_paths(instance.head_material) == [SCAN_STORE / name / "combined_masks.png"]
    assert occupied_name.name == "head_shader" and not get_head_texture_logic_node(occupied_name)


def test_shader_cache_identifies_provider_layouts_by_type(empty_character_scene):
    # Each provider may use head/combined_masks.png; the DNA type distinguishes their layouts.
    prefix = "A long topology type " * 4
    types = ["Provider A Head", "Provider B Head", prefix + "A", prefix + "B"]
    groups = [utilities.import_head_texture_logic_node(name) for name in types]
    assert None not in groups and len(set(groups)) == len(types)
    for name, group in zip(types, groups, strict=True):
        assert utilities.import_head_texture_logic_node(name) == group
