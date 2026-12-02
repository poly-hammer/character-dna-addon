"""The normal convention belongs to each outer head group instance."""

import bpy
import pytest

from character_dna import utilities
from character_dna.components.head import CharacterComponentHead
from character_dna.constants import MATERIALS_FILE_PATH
from character_dna.runtime.bindings import CARRIER_MARKER
from character_dna.utilities.head_shader import INPUT_NORMAL_FORMAT, can_upgrade_head_shader


def _head(material):
    return next(node for node in material.node_tree.nodes if node.inputs.get("wm1.head_wm1_jawOpen_msk"))


def _legacy_material(has_menu=False):
    with bpy.data.libraries.load(str(MATERIALS_FILE_PATH)) as (_, target):
        target.materials = ["head_shader"]
    material = target.materials[0]
    head = _head(material)
    tree = head.node_tree
    menu = tree.interface.items_tree[INPUT_NORMAL_FORMAT]
    if has_menu:
        # Recreate the previous file's trailing selector without changing its socket identifier.
        menu.name = "Input Normal Format"
        tree.interface.move(menu, len(tree.interface.items_tree))
        tree.nodes["Menu Switch"].label = menu.name
        tree["character_dna_head_shader_version"] = 2
        head.inputs[menu.name].default_value = "OpenGL"
        assert head.inputs[-1].name == menu.name
        return material
    # Restore the stock connections from before the selector was introduced.
    switch = next(node for node in tree.nodes if node.bl_idname == "GeometryNodeMenuSwitch")
    converted = switch.inputs["DirectX"].links[0].from_socket
    destinations = [link.to_socket for link in switch.outputs[0].links]
    tree.nodes.remove(switch)
    for socket in destinations:
        tree.links.new(converted, socket)
    tree.interface.remove(menu)
    del tree["character_dna_head_shader_version"]
    return material


def _links(tree):
    return {
        (link.from_node.name, link.from_socket.identifier, link.to_node.name, link.to_socket.identifier)
        for link in tree.links
    }


def test_legacy_texture_filenames_keep_the_normal_map_data_role(empty_character_scene, tmp_path):
    with bpy.data.libraries.load(str(MATERIALS_FILE_PATH)) as (_, target):
        target.materials = ["head_shader"]
    material = target.materials[0]
    head = _head(material)
    image = bpy.data.images.new("PNG for normal map aliases", width=1, height=1)
    for socket in ("Normal_MAIN", "Normal_WM1", "Normal_WM2", "Normal_WM3"):
        placeholder = head.inputs[socket].links[0].from_node.image
        assert placeholder.colorspace_settings.name == "Non-Color"
        image.filepath_raw = str(tmp_path / f"Face{socket}.png")
        image.file_format = "PNG"
        image.save()
    component = CharacterComponentHead.__new__(CharacterComponentHead)
    component.maps_folder = tmp_path
    component._set_image_textures([material])
    for socket in ("Normal_MAIN", "Normal_WM1", "Normal_WM2", "Normal_WM3"):
        loaded = head.inputs[socket].links[0].from_node.image
        assert loaded.filepath.endswith(f"Face{socket}.png")
        assert loaded.colorspace_settings.name == "Non-Color"


def test_head_format_is_saved_per_instance_and_feeds_preview_and_decoder(empty_character_scene, tmp_path):
    group = utilities.import_head_texture_logic_node()
    material = utilities.create_new_material("Normal formats")
    directx, opengl = [material.node_tree.nodes.new("ShaderNodeGroup") for _ in range(2)]
    for node in (directx, opengl):
        node.node_tree = group
        assert [socket.name for socket in node.inputs[:9]] == [
            "Color_MAIN",
            "Color_CM1",
            "Color_CM2",
            "Color_CM3",
            "Normal Format",
            "Normal_MAIN",
            "Normal_WM1",
            "Normal_WM2",
            "Normal_WM3",
        ]
        assert node.inputs[INPUT_NORMAL_FORMAT].default_value == "DirectX"
    opengl.inputs[INPUT_NORMAL_FORMAT].default_value = "OpenGL"
    path = tmp_path / "two-formats.blend"
    bpy.data.libraries.write(str(path), {material})
    with bpy.data.libraries.load(str(path)) as (_, target):
        target.materials = [material.name]
    restored = target.materials[0].node_tree
    assert restored.nodes[directx.name].inputs[4].default_value == "DirectX"
    assert restored.nodes[opengl.name].inputs[4].default_value == "OpenGL"
    tree = restored.nodes[directx.name].node_tree
    assert tree == restored.nodes[opengl.name].node_tree
    switch = next(node for node in tree.nodes if node.bl_idname == "GeometryNodeMenuSwitch")
    assert [item.name for item in switch.enum_items] == ["DirectX", "OpenGL"]
    assert switch.inputs["Menu"].links[0].from_socket.name == INPUT_NORMAL_FORMAT
    assert switch.inputs["DirectX"].links[0].from_node == tree.nodes["DirectXtoOpenGL"]
    assert switch.inputs["OpenGL"].links[0].from_socket == tree.nodes["head_shader_logic"].outputs["Normal"]
    assert {link.to_socket for link in switch.outputs[0].links} == {
        tree.nodes["Bright/Contrast"].inputs["Color"],
        tree.nodes["Normal Map"].inputs["Color"],
    }


@pytest.mark.parametrize("shared", [False, True], ids=["single", "shared"])
@pytest.mark.parametrize("has_menu", [False, True], ids=["original", "trailing-menu"])
def test_upgrade_preserves_legacy_animation_and_material_links(empty_character_scene, shared, has_menu):
    material = _legacy_material(has_menu)
    node = _head(material)
    legacy = node.node_tree
    original_inputs = [
        (socket.name, socket.identifier) for socket in node.inputs if socket.name != "Input Normal Format"
    ]
    menu_identifier = node.inputs["Input Normal Format"].identifier if has_menu else None
    nested = legacy.nodes["head_shader_logic"].node_tree
    legacy.name = "Artist-renamed head group"
    links = _links(material.node_tree)
    jaw = node.inputs[20]
    assert jaw.name == "wm1.head_wm1_jawOpen_msk"
    curve = jaw.driver_add("default_value")
    curve.driver.expression = "0.375"
    keyed = node.inputs[21]
    keyed.default_value = 0.25
    keyed.keyframe_insert("default_value", frame=1)
    keyed_name = keyed.name
    other = material.copy() if shared else None
    material.node_tree.nodes.active = node
    with bpy.context.temp_override(active_node=node):
        assert bpy.ops.character_dna.upgrade_head_texture_logic.poll()
        assert bpy.ops.character_dna.upgrade_head_texture_logic() == {"FINISHED"}
        assert not bpy.ops.character_dna.upgrade_head_texture_logic.poll()
    assert [
        (socket.name, socket.identifier) for socket in node.inputs if socket.name != INPUT_NORMAL_FORMAT
    ] == original_inputs
    assert _links(material.node_tree) == links
    assert [socket.name for socket in node.inputs[3:6]] == ["Color_CM3", "Normal Format", "Normal_MAIN"]
    assert node.inputs[4].default_value == ("OpenGL" if has_menu else "DirectX")
    if has_menu:
        assert node.inputs[4].identifier == menu_identifier
    assert node.node_tree.nodes["head_shader_logic"].node_tree == nested
    jaw = node.inputs["wm1.head_wm1_jawOpen_msk"]
    assert curve.data_path == jaw.path_from_id("default_value") and curve.driver.expression == "0.375"
    animation = material.node_tree.animation_data
    keys = animation.action.layers[0].strips[0].channelbag(animation.action_slot).fcurves
    assert keys.find(node.inputs[keyed_name].path_from_id("default_value")).evaluate(1) == 0.25
    if other:
        sibling = _head(other)
        assert sibling.node_tree == legacy and not sibling.inputs.get(INPUT_NORMAL_FORMAT)
        sibling_animation = other.node_tree.animation_data
        sibling_keys = sibling_animation.action.layers[0].strips[0].channelbag(sibling_animation.action_slot).fcurves
        assert sibling_keys.find(sibling.inputs[keyed_name].path_from_id("default_value")).evaluate(1) == 0.25
        sibling_jaw = sibling.inputs["wm1.head_wm1_jawOpen_msk"]
        assert sibling_animation.drivers.find(sibling_jaw.path_from_id("default_value")).driver.expression == "0.375"
        if has_menu:
            assert sibling.inputs[-1].name == "Input Normal Format"
            assert sibling.inputs[-1].default_value == "OpenGL"


def test_upgrade_remaps_nla_external_driver_and_rig_mask_target(empty_character_scene):
    material = _legacy_material(has_menu=True)
    node = _head(material)
    normal = node.inputs["Normal_MAIN"]
    jaw = "wm1.head_wm1_jawOpen_msk"
    normal.keyframe_insert("default_value", index=2, frame=1)
    animation = material.node_tree.animation_data
    strip = animation.nla_tracks.new().strips.new("Normal map channel", 5, animation.action)
    strip.action_slot = animation.action_slot
    animation.action = None

    carrier = bpy.data.objects.new("Head mask carrier", None)
    carrier[CARRIER_MARKER] = 1
    old_path = node.inputs[jaw].path_from_id("default_value")
    carrier["targets"] = [{"owner": material, "embedded": True, "path": old_path, "index": -1, "channel": 0}]
    carrier["normal_channel"] = 0.0
    target = carrier.driver_add('["normal_channel"]').driver.variables.new().targets[0]
    target.id_type = "MATERIAL"
    target.id = material
    target.data_path = f"node_tree.{normal.path_from_id('default_value')}[2]"

    with bpy.context.temp_override(active_node=node):
        assert bpy.ops.character_dna.upgrade_head_texture_logic() == {"FINISHED"}

    normal_path = node.inputs["Normal_MAIN"].path_from_id("default_value")
    curves = strip.action.layers[0].strips[0].channelbag(strip.action_slot).fcurves
    assert curves.find(normal_path, index=2) is not None
    assert target.data_path == f"node_tree.{normal_path}[2]"
    jaw_path = node.inputs[jaw].path_from_id("default_value")
    assert old_path != jaw_path and carrier["targets"][0]["path"] == jaw_path


def test_cached_custom_legacy_group_is_preserved_on_add(empty_character_scene):
    material = _legacy_material()
    legacy = _head(material).node_tree
    legacy.name = "Head Texture Logic (Custom UV Layout)"
    decoder = legacy.nodes["Normal Map"].inputs["Color"]
    legacy.links.new(legacy.nodes["head_shader_logic"].outputs["Normal"], decoder)
    assert not can_upgrade_head_shader(legacy)
    current = utilities.import_head_texture_logic_node("Custom UV Layout")
    assert current != legacy and utilities.import_head_texture_logic_node("Custom UV Layout") == current
    assert current.interface.items_tree[INPUT_NORMAL_FORMAT].default_value == "DirectX"
    assert not _head(material).inputs.get(INPUT_NORMAL_FORMAT)
