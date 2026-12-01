"""Assigning a material or adding its RigLogic node connects its scalar mask channels."""

import shutil

import bpy
import pytest

from character_dna import utilities
from character_dna.dna_io import merged_graph
from character_dna.runtime import controller, engine, retention
from character_dna.runtime.bindings import owned_curve
from character_dna.ui.callbacks import get_head_texture_logic_node
from fixtures.compact_dna import STATE_BONES
from fixtures.rigs import RigProfile


JAW = "wm1.head_wm1_jawOpen_msk"
BLINK = "wm1.head_wm1_blink_L_msk"


@pytest.fixture
def mask_rig(rig_factory, compact_dna_asset, tmp_path):
    profile = RigProfile(asset=str(compact_dna_asset), components=("head",), face_board=True, pose_bones=STATE_BONES)
    with rig_factory.lease(profile, tmp_path / "rig") as instance:
        yield instance


def _shader(name):
    material = utilities.create_new_material(name)
    node = material.node_tree.nodes.new("ShaderNodeGroup")
    node.node_tree = utilities.import_head_texture_logic_node()
    return material, node


def _curve(socket):
    animation = socket.id_data.animation_data
    return animation.drivers.find(socket.path_from_id("default_value")) if animation else None


def _assert_live_jaw(instance, material, node):
    instance.face_board.pose.bones["CTRL_C_jaw"].location.y = 0.8
    instance.face_board.update_tag()
    bpy.context.view_layer.update()
    evaluated = material.evaluated_get(bpy.context.evaluated_depsgraph_get())
    # Ada's jaw-open animated map evaluates to 2/3 with the jaw control at 0.8.
    assert evaluated.node_tree.nodes[node.name].inputs[JAW].default_value == pytest.approx(2 / 3, abs=1e-5)


@pytest.mark.parametrize("assign_before_node", [True, False], ids=["assigned_before_node", "assigned_after_node"])
def test_adding_node_connects_live_masks_only_for_the_assigned_material(mask_rig, assign_before_node):
    material = utilities.create_new_material("New shader")
    if assign_before_node:
        mask_rig.head_material = material
    mask_rig.head_mesh.data.materials.clear()
    mask_rig.head_mesh.data.materials.append(material)
    bpy.context.view_layer.objects.active = mask_rig.head_mesh
    area = next(area for area in bpy.context.screen.areas if area.type == "VIEW_3D")
    area.type = "NODE_EDITOR"
    area.ui_type = "ShaderNodeTree"
    window = next(region for region in area.regions if region.type == "WINDOW")
    try:
        with bpy.context.temp_override(area=area, region=window):
            area.spaces.active.path.start(material.node_tree)
            assert bpy.ops.character_dna.add_head_texture_logic_node() == {"FINISHED"}
    finally:
        area.type = "VIEW_3D"
    node = get_head_texture_logic_node(material)
    assert node is not None
    if not assign_before_node:
        assert _curve(node.inputs[JAW]) is None
        mask_rig.head_material = material
    carrier = next(item for item in engine.carriers(mask_rig) if item["component"] == "head")
    assert _curve(node.inputs[JAW]) is not None
    assert owned_curve(_curve(node.inputs[JAW]), carrier)
    _assert_live_jaw(mask_rig, material, node)
    assert not engine.binding_issues(mask_rig)


def test_head_slot_repairs_missing_mask_and_preserves_artist_driver(mask_rig):
    material, node = _shader("Existing shader")
    artist = node.inputs[BLINK].driver_add("default_value")
    artist.driver.expression = "0.375"
    keyed = node.inputs["wm1.head_wm1_blink_R_msk"]
    keyed.default_value = 0.625
    assert keyed.keyframe_insert("default_value", frame=1)
    animation = material.node_tree.animation_data
    keys = animation.action.layers[0].strips[0].channelbag(animation.action_slot).fcurves
    mask_rig.head_material = material
    carrier = next(item for item in engine.carriers(mask_rig) if item["component"] == "head")
    assert _curve(node.inputs[JAW]) is not None and owned_curve(_curve(node.inputs[JAW]), carrier)
    assert _curve(node.inputs[BLINK]) == artist and artist.driver.expression == "0.375"
    assert _curve(keyed) is None

    target_count = len(carrier["targets"])
    drivers = animation.drivers
    driver_count = len(drivers)
    existing = _curve(node.inputs[JAW])
    node.name = "Renamed by the artist"
    assert not engine.binding_issues(mask_rig)
    mask_rig.head_material = material
    assert _curve(node.inputs[JAW]) == existing
    assert len(carrier["targets"]) == target_count and len(drivers) == driver_count
    drivers.remove(existing)
    mask_rig.head_material = material
    assert _curve(node.inputs[JAW]) is not None and owned_curve(_curve(node.inputs[JAW]), carrier)
    assert len(carrier["targets"]) == target_count and len(drivers) == driver_count
    assert not engine.binding_issues(mask_rig)

    replacement, replacement_node = _shader("Replacement")
    mask_rig.head_material = replacement
    assert _curve(replacement_node.inputs[JAW]) is not None and owned_curve(
        _curve(replacement_node.inputs[JAW]), carrier
    )
    assert _curve(node.inputs[JAW]) is None
    assert _curve(node.inputs[BLINK]) == artist and artist.driver.expression == "0.375"
    assert _curve(keyed) is None and keys.find(keyed.path_from_id("default_value")).evaluate(1) == 0.625
    mask_rig.head_material = None
    assert _curve(replacement_node.inputs[JAW]) is None
    assert not engine.binding_issues(mask_rig)


def test_head_material_changed_during_editor_suspension_binds_on_resume(mask_rig):
    original, old_node = _shader("Before editing")
    replacement, new_node = _shader("Chosen while editing")
    mask_rig.head_material = original
    carrier = next(item for item in engine.carriers(mask_rig) if item["component"] == "head")
    old_driver = _curve(old_node.inputs[JAW])
    assert old_driver is not None and owned_curve(old_driver, carrier)

    active = controller.suspend(mask_rig, preserve_bindings=True)
    try:
        assert active and retention.retained(mask_rig)
        mask_rig.head_material = replacement
        assert _curve(new_node.inputs[JAW]) is None
        assert _curve(old_node.inputs[JAW]) == old_driver and old_driver.mute
    finally:
        controller.resume(mask_rig, active)

    assert next(item for item in engine.carriers(mask_rig) if item["component"] == "head") == carrier
    assert _curve(old_node.inputs[JAW]) is None
    new_driver = _curve(new_node.inputs[JAW])
    assert new_driver is not None and owned_curve(new_driver, carrier) and not new_driver.mute
    _assert_live_jaw(mask_rig, replacement, new_node)
    assert not engine.binding_issues(mask_rig)


def test_assigning_linked_material_keeps_its_mask_inputs_readonly(mask_rig, tmp_path):
    material, _ = _shader("Linked shader")
    source = tmp_path / "material.blend"
    bpy.data.libraries.write(str(source), {material})
    with bpy.data.libraries.load(str(source), link=True) as (_, target):
        target.materials = [material.name]
    linked = target.materials[0]
    assert linked.library
    carrier = next(item for item in engine.carriers(mask_rig) if item["component"] == "head")
    targets = len(carrier["targets"])
    mask_rig.head_material = linked
    assert mask_rig.head_material == linked
    assert _curve(get_head_texture_logic_node(linked).inputs[JAW]) is None
    assert len(carrier["targets"]) == targets


@pytest.mark.parametrize("with_animated_maps", [True, False], ids=["custom_channels", "no_channels"])
def test_body_slot_uses_the_body_dna_animated_maps(rig_factory, compact_dna_asset, tmp_path, with_animated_maps):
    folder = compact_dna_asset
    if with_animated_maps:
        folder = tmp_path / "custom_body"
        folder.mkdir()
        shutil.copyfile(compact_dna_asset / "ExportManifest.json", folder / "ExportManifest.json")
        graph = merged_graph.from_bytes((compact_dna_asset / "body.dna").read_bytes())
        graph["defn1.1"]["animatedMapNames"] = ["flexion", "extension"]
        graph["defn1.1"]["lodAnimatedMapMapping"]["indices"] = [[0, 1]]
        graph["bhvr1.1"]["animatedMaps"] = {
            "lods": [2] * graph["desc1.1"]["lodCount"],
            "conditionals": {
                "inputIndices": [0, 1],
                "outputIndices": [0, 1],
                "fromValues": [0.0, 0.0],
                "toValues": [1.0, 1.0],
                "slopeValues": [1.0, 1.0],
                "cutValues": [0.0, 0.0],
            },
        }
        (folder / "body.dna").write_bytes(merged_graph.to_bytes(graph))
    profile = RigProfile(asset=str(folder), components=("body",), pose_bones=STATE_BONES)
    with rig_factory.lease(profile, tmp_path / "body_rig") as instance:
        material = utilities.create_new_material("Body")
        shader = bpy.data.node_groups.new("Body texture logic", "ShaderNodeTree")
        shader.interface.new_socket(name="Color_MAIN", in_out="INPUT", socket_type="NodeSocketColor")
        shader.interface.new_socket(name="Normal_MAIN", in_out="INPUT", socket_type="NodeSocketVector")
        material.node_tree.nodes.new("ShaderNodeGroup").node_tree = shader
        group = bpy.data.node_groups.new("Muscle masks", "ShaderNodeTree")
        for name in ("flexion", "extension"):
            group.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketFloat")
        node = material.node_tree.nodes.new("ShaderNodeGroup")
        node.node_tree = group
        instance.body_material = material
        carrier = next(item for item in engine.carriers(instance) if item["component"] == "body")
        for index, name in enumerate(("flexion", "extension")):
            curve = _curve(node.inputs[name])
            if with_animated_maps:
                assert curve is not None and owned_curve(curve, carrier)
                output = curve.driver.variables["output"].targets[0]
                assert output.data_path == f'["outputs"][{len(carrier["outputs"]) - 2 + index}]'
            else:
                assert curve is None
        assert not engine.binding_issues(instance)
