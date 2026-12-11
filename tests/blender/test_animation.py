from typing import Any, cast

import bpy
import pytest

from character_dna.constants import IS_BLENDER_5
from character_dna.ui.callbacks import get_active_rig_instance
from character_dna.utilities.action import FACE_BOARD_EXCLUDED_CONTROLS, get_channel_bag
from constants import TEST_ANIMATION_FOLDER
from fixtures.rigs import RigProfile


@pytest.fixture
def animated_body(load_full_dna_for_animation):
    # Imported body animation owns channels that native evaluation normally
    # drives. Exercise that handoff immediately before baking, without relying
    # on a preceding import test or persisting an intermediate runtime state.
    assert bpy.ops.character_dna.import_component_animation(
        component_type="body", filepath=str(TEST_ANIMATION_FOLDER / "body/MHC_BodyROM.fbx")
    ) == {"FINISHED"}
    yield


@pytest.fixture
def animated_face_board(rig_factory, tmp_path, compact_dna):
    profile = RigProfile(asset=str(compact_dna), face_board=True, materials=True, face_board_animation=True)
    with rig_factory.lease(profile, tmp_path):
        yield


@pytest.mark.parametrize(
    ("component", "file_name"),
    [
        ("body", "MHC_BodyROM.fbx"),
        ("head", "MHC_HeadROM.fbx"),
    ],
)
def test_import_component_animation(load_full_dna_for_animation, component: str, file_name: str):
    instance = get_active_rig_instance()
    file_path = TEST_ANIMATION_FOLDER / component / file_name

    bpy.ops.character_dna.import_component_animation(component_type=component, filepath=str(file_path))

    if component == "body":
        assert instance.body_rig.animation_data.action.name == f"{instance.name}_{component}_{file_path.stem}"
    elif component == "head":
        assert instance.head_rig.animation_data.action.name == f"{instance.name}_{component}_{file_path.stem}"


@pytest.mark.parametrize(
    ("file_name"),
    [
        ("MHC_FaceBoardROM.fbx"),
    ],
)
def test_import_face_board_animation(load_full_dna_for_animation, file_name: str, caplog):
    instance = get_active_rig_instance()
    assert instance is not None
    file_path = TEST_ANIMATION_FOLDER / "head" / file_name

    bpy.ops.character_dna.import_face_board_animation(filepath=str(file_path))

    assert instance.face_board.animation_data.action.name == f"{instance.name}_face_board_{file_path.stem}"
    assert not any("no matching face board bone" in record.getMessage() for record in caplog.records)
    action = instance.face_board.animation_data.action
    curves = cast("Any", get_channel_bag(action, instance.face_board.name)).fcurves
    assert len(curves) > 0
    for curve in curves:
        name = curve.data_path.split('"', 2)[1]
        assert name.startswith("CTRL_")
        assert not name.endswith("_grp")
        assert name not in FACE_BOARD_EXCLUDED_CONTROLS


def test_body_animation_onto_face_board_is_rejected(load_full_dna_for_animation):
    instance = get_active_rig_instance()
    file_path = TEST_ANIMATION_FOLDER / "body" / "MHC_BodyROM.fbx"
    action_before = instance.face_board.animation_data.action if instance.face_board.animation_data else None

    # Headless runs have nobody to answer the confirmation dialog, so the import
    # refuses instead of guessing.
    with pytest.raises(RuntimeError, match="face board"):
        bpy.ops.character_dna.import_face_board_animation(filepath=str(file_path))

    action_after = instance.face_board.animation_data.action if instance.face_board.animation_data else None
    assert action_after == action_before


def test_targeted_face_board_import_keeps_existing_actions_and_selection(load_full_dna_for_animation):
    target = get_active_rig_instance()
    board = target.face_board
    # Adding to the collection can reallocate it and leave `target` pointing at freed memory.
    target_name = target.name
    file_path = TEST_ANIMATION_FOLDER / "head" / "MHC_FaceBoardROM.fbx"
    artist_action = bpy.data.actions.new(f"{target_name}_face_board_{file_path.stem}")
    board.animation_data_create().action = artist_action
    properties = bpy.context.scene.character_dna
    other = properties.rig_instance_list.add()
    other["name"] = "Other"
    other_board = board.copy()
    bpy.context.scene.collection.objects.link(other_board)
    other.face_board = other_board
    properties.rig_instance_list_active_index = len(properties.rig_instance_list) - 1
    selected = set(bpy.context.selected_objects)
    active, mode = bpy.context.active_object, bpy.context.mode
    options = {
        "target_instance": target_name,
        "target_face_board_uid": str(board.session_uid),
        "filepath": str(file_path),
    }
    result = bpy.ops.character_dna.import_face_board_animation("EXEC_DEFAULT", **options)
    assert result == {"FINISHED"}
    first_action = board.animation_data.action
    assert first_action != artist_action
    assert board.animation_data.action_slot == first_action.slots[0]
    assert bpy.ops.character_dna.import_face_board_animation("EXEC_DEFAULT", **options) == {"FINISHED"}
    second_action = board.animation_data.action
    assert second_action not in (artist_action, first_action)
    assert board.animation_data.action_slot == second_action.slots[0]
    assert bpy.data.actions.get(first_action.name) == first_action
    assert other_board.animation_data.action == artist_action
    assert get_active_rig_instance() == other
    assert set(bpy.context.selected_objects) == selected
    assert (bpy.context.active_object, bpy.context.mode) == (active, mode)


def test_targeted_face_board_import_rejects_stale_target_and_wrong_fbx(load_full_dna_for_animation):
    instance = get_active_rig_instance()
    board = instance.face_board
    original = board.animation_data.action if board.animation_data else None
    previous_actions = set(bpy.data.actions)
    options = {"target_instance": instance.name, "filepath": str(TEST_ANIMATION_FOLDER / "body" / "MHC_BodyROM.fbx")}
    with pytest.raises(RuntimeError, match="require an FBX file"):
        bpy.ops.character_dna.import_face_board_animation(
            target_instance=instance.name, target_face_board_uid=str(board.session_uid), filepath="wrong.wav"
        )
    with pytest.raises(RuntimeError, match="missing or has changed"):
        bpy.ops.character_dna.import_face_board_animation(target_face_board_uid="stale", **options)
    with pytest.raises(RuntimeError, match="face board"):
        bpy.ops.character_dna.import_face_board_animation(
            target_face_board_uid=str(board.session_uid), ignore_validation=True, **options
        )
    instance["reference_mode"] = "LINK"
    with pytest.raises(RuntimeError, match="read-only"):
        bpy.ops.character_dna.import_face_board_animation(target_face_board_uid=str(board.session_uid), **options)
    assert (board.animation_data.action if board.animation_data else None) == original
    assert set(bpy.data.actions) == previous_actions


def test_targeted_face_board_import_restores_slot_on_failure(load_full_dna_for_animation, monkeypatch):
    from character_dna.utilities import action as action_utils

    instance = get_active_rig_instance()
    board = instance.face_board
    original = bpy.data.actions.new("Artist action")
    original.slots.new("OBJECT", "Other object")
    slot = original.slots.new("OBJECT", board.name)
    data = board.animation_data_create()
    data.action = original
    if data.action_slot != slot:
        data.action_slot = slot
    previous_actions = set(bpy.data.actions)
    assign = action_utils.assign_action

    def interrupted(owner, action):
        assign(owner, action)
        raise RuntimeError("Interrupted assignment")

    monkeypatch.setattr(action_utils, "assign_action", interrupted)
    wm = bpy.context.window_manager.character_dna
    evaluating = wm.evaluate_dependency_graph
    with pytest.raises(RuntimeError, match="Interrupted assignment"):
        bpy.ops.character_dna.import_face_board_animation(
            target_instance=instance.name,
            target_face_board_uid=str(board.session_uid),
            filepath=str(TEST_ANIMATION_FOLDER / "head" / "MHC_FaceBoardROM.fbx"),
        )
    assert (data.action, data.action_slot) == (original, slot)
    assert set(bpy.data.actions) == previous_actions
    assert wm.evaluate_dependency_graph == evaluating


def test_face_board_animation_onto_body_is_rejected(load_full_dna_for_animation):
    instance = get_active_rig_instance()
    file_path = TEST_ANIMATION_FOLDER / "head" / "MHC_FaceBoardROM.fbx"
    action_before = instance.body_rig.animation_data.action if instance.body_rig.animation_data else None

    with pytest.raises(RuntimeError, match="body"):
        bpy.ops.character_dna.import_component_animation(component_type="body", filepath=str(file_path))

    action_after = instance.body_rig.animation_data.action if instance.body_rig.animation_data else None
    assert action_after == action_before


def test_validation_can_be_overridden(load_full_dna_for_animation):
    instance = get_active_rig_instance()
    file_path = TEST_ANIMATION_FOLDER / "body" / "MHC_BodyROM.fbx"

    result = bpy.ops.character_dna.import_face_board_animation(filepath=str(file_path), ignore_validation=True)

    assert result == {"FINISHED"}
    assert instance.face_board.animation_data.action.name == f"{instance.name}_face_board_{file_path.stem}"


@pytest.mark.parametrize(
    ("component", "action_name", "prefix_instance_name", "prefix_component_name", "replace_action"),
    [
        ("body", "test", True, True, False),
        ("body", "test", True, True, True),
    ],
)
def test_bake_component_animation(
    animated_body,
    component: str,
    action_name: str,
    prefix_instance_name: bool,
    prefix_component_name: bool,
    replace_action: bool,
):
    instance = get_active_rig_instance()
    bpy.context.window_manager.character_dna.current_component_type = component

    if IS_BLENDER_5:
        previous_object_action_names = [a.name for a in bpy.data.actions if a.slots[0].target_id_type == "OBJECT"]
        [a.name for a in bpy.data.actions if a.slots[0].target_id_type == "NODETREE"]
    else:
        previous_object_action_names = [a.name for a in bpy.data.actions if a.id_root == "OBJECT"]
        [a.name for a in bpy.data.actions if a.id_root == "NODETREE"]

    bpy.ops.character_dna.bake_component_animation(
        start_frame=1,
        end_frame=10,
        component_type=component,
        action_name=action_name,
        prefix_instance_name=prefix_instance_name,
        prefix_component_name=prefix_component_name,
        replace_action=replace_action,
    )

    if IS_BLENDER_5:
        expected_object_action_names = [a.name for a in bpy.data.actions if a.slots[0].target_id_type == "OBJECT"]
        [a.name for a in bpy.data.actions if a.slots[0].target_id_type == "NODETREE"]
    else:
        expected_object_action_names = [a.name for a in bpy.data.actions if a.id_root == "OBJECT"]
        [a.name for a in bpy.data.actions if a.id_root == "NODETREE"]

    new_object_actions = set(expected_object_action_names) - set(previous_object_action_names)

    if not replace_action:
        assert len(new_object_actions) == 1, "A new action should be created when not replacing an existing action."
        assert new_object_actions.pop() == f"{instance.name}_{component}_{action_name}", (
            "The baked action name is not as expected."
        )


@pytest.mark.parametrize(
    ("action_name", "prefix_instance_name", "prefix_component_name", "replace_action"),
    [
        ("face_board_test", True, True, False),
        ("face_board_test", True, True, True),
    ],
)
def test_bake_face_board_animation(
    animated_face_board,
    action_name: str,
    prefix_instance_name: bool,
    prefix_component_name: bool,
    replace_action: bool,
):
    instance = get_active_rig_instance()

    if IS_BLENDER_5:
        previous_object_action_names = [
            a.name
            for a in bpy.data.actions
            if a.slots[0].target_id_type == "OBJECT" and a.name != f"{instance.name}_head_{action_name}"
        ]
        previous_node_tree_action_names = [
            a.name
            for a in bpy.data.actions
            if a.slots[0].target_id_type == "NODETREE"
            and a.name != f"{instance.name}_head_{action_name}_texture_logic_node"
        ]
    else:
        previous_object_action_names = [
            a.name
            for a in bpy.data.actions
            if a.id_root == "OBJECT" and a.name != f"{instance.name}_head_{action_name}"
        ]
        previous_node_tree_action_names = [
            a.name
            for a in bpy.data.actions
            if a.id_root == "NODETREE" and a.name != f"{instance.name}_head_{action_name}_texture_logic_node"
        ]

    bpy.ops.character_dna.bake_face_board_animation(
        start_frame=1,
        end_frame=10,
        action_name=action_name,
        prefix_instance_name=prefix_instance_name,
        prefix_component_name=prefix_component_name,
        replace_action=replace_action,
    )

    if IS_BLENDER_5:
        expected_object_action_names = [a.name for a in bpy.data.actions if a.slots[0].target_id_type == "OBJECT"]
        expected_node_tree_action_names = [a.name for a in bpy.data.actions if a.slots[0].target_id_type == "NODETREE"]
    else:
        expected_object_action_names = [a.name for a in bpy.data.actions if a.id_root == "OBJECT"]
        expected_node_tree_action_names = [a.name for a in bpy.data.actions if a.id_root == "NODETREE"]

    new_object_actions = set(expected_object_action_names) - set(previous_object_action_names)
    new_node_tree_action_names = set(expected_node_tree_action_names) - set(previous_node_tree_action_names)

    if not replace_action:
        assert len(new_object_actions) == 1, "A new action should be created when not replacing an existing action."

        assert new_object_actions.pop() == f"{instance.name}_head_{action_name}", (
            "The baked action name is not as expected."
        )

    assert len(new_node_tree_action_names) == 1, (
        "A new node tree action should always be created for face board baking."
    )
    assert any(
        name == f"{instance.name}_head_{action_name}_texture_logic_node" for name in expected_node_tree_action_names
    ), "The baked node tree action name is not as expected."


def test_bake_face_board_animation_ignores_unrelated_channels(animated_face_board):
    instance = get_active_rig_instance()
    action = instance.face_board.animation_data.action
    channel_bag = get_channel_bag(action, action.name)
    # The face board can carry channels that are not pose bone transforms at all.
    channel_bag.fcurves.new(data_path="hide_viewport")

    result = bpy.ops.character_dna.bake_face_board_animation(
        start_frame=1,
        end_frame=3,
        action_name="stray_channel_test",
        prefix_instance_name=True,
        prefix_component_name=True,
        replace_action=False,
    )

    assert result == {"FINISHED"}


@pytest.mark.parametrize("rounded", [None, False, True], ids=["default", "fractional", "rounded"])
@pytest.mark.parametrize("component", ["head", "body", "face_board"])
def test_fbx_import_operator_preserves_or_rounds_source_times(load_full_dna_for_animation, component, rounded):
    import numpy as np

    from character_dna.utilities.action import load_animation_clip

    instance = get_active_rig_instance()
    file_names = {
        "head": "head/MHC_HeadROM.fbx",
        "body": "body/MHC_BodyROM.fbx",
        "face_board": "head/MHC_FaceBoardROM.fbx",
    }
    path = TEST_ANIMATION_FOLDER / file_names[component]
    clip = load_animation_clip(path)
    scene = bpy.context.scene
    previous = scene.render.fps, scene.render.fps_base
    scene.render.fps, scene.render.fps_base = 24, 1.0
    options = {"filepath": str(path), "match_frame_rate": True}
    if rounded is not None:
        options["round_sub_frames"] = rounded
    try:
        if component == "face_board":
            status = bpy.ops.character_dna.import_face_board_animation(**options)
            armature = instance.face_board
        else:
            status = bpy.ops.character_dna.import_component_animation(component_type=component, **options)
            armature = getattr(instance, f"{component}_rig")
        assert status == {"FINISHED"}
    finally:
        scene.render.fps, scene.render.fps_base = previous
    expected = 1 + clip.sample_times * 24
    expected = (np.rint(expected) if rounded else expected).astype(np.float32)
    expected = np.unique(expected)
    curves = get_channel_bag(armature.animation_data.action, armature.name).fcurves
    assert len(curves) > 0
    assert np.any(expected != np.rint(expected)) if not rounded else np.all(expected == np.rint(expected))
    for curve in curves:
        np.testing.assert_array_equal([key.co.x for key in curve.keyframe_points], expected)
