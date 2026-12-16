"""Importing a second character into a scene that already has an animated one.

The second character's face board is duplicated from the first, so it arrives carrying that
character's animation, expression and head constraint. All three have to be cleared before the
board is measured, or it gets placed relative to where it sat on the character it was copied
from rather than beside its own head.
"""

from pathlib import Path

import bpy
import pytest

from mathutils import Quaternion, Vector

from character_dna.runtime import engine, eyes
from character_dna.runtime.bindings import owned_curve
from character_dna.utilities.mesh import get_bounding_box_center, get_bounding_box_left_x, get_bounding_box_right_x
from constants import TEST_DNA_FOLDER


def import_dna(file_path: Path):
    lods = {f"import_lod{index}": index == 0 for index in range(8)}
    bpy.ops.character_dna.import_dna(  # type: ignore[attr-defined]
        filepath=str(file_path),
        import_mesh=True,
        import_bones=True,
        import_shape_keys=False,
        import_vertex_groups=True,
        import_materials=False,
        import_face_board=True,
        include_body=True,
        **lods,
    )


def animate_character(instance):
    """Move, bend and key the character, so its face board is far from where it was imported."""
    body_rig = instance.body_rig
    bpy.context.view_layer.objects.active = body_rig  # type: ignore[union-attr]
    bpy.ops.object.mode_set(mode="POSE")

    for bone_name, quaternion in (
        ("spine_04", Quaternion((0.5, 0.866, 0.0, 0.0))),
        ("neck_01", Quaternion((0.7071, 0.0, 0.7071, 0.0))),
        ("head", Quaternion((0.6, 0.4, 0.5, 0.47))),
    ):
        pose_bone = body_rig.pose.bones.get(bone_name)
        if pose_bone:
            pose_bone.rotation_mode = "QUATERNION"
            pose_bone.rotation_quaternion = quaternion
            pose_bone.keyframe_insert(data_path="rotation_quaternion", frame=1)

    body_rig.location = (3.0, 2.0, 0.5)
    body_rig.keyframe_insert(data_path="location", frame=1)

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.objects.active = instance.face_board  # type: ignore[union-attr]
    bpy.ops.object.mode_set(mode="POSE")
    for control_name, value in (("CTRL_C_jaw", 0.8), ("CTRL_L_mouth_cornerPull", 1.0), ("CTRL_C_eye", 0.5)):
        pose_bone = instance.face_board.pose.bones.get(control_name)
        if pose_bone:
            pose_bone.location.y = value
            pose_bone.keyframe_insert(data_path="location", frame=1)

    # Blender 4.5 stores native eye visibility drivers on the armature data.
    # Exercise copied data animation on newer Blender versions as well.
    data = instance.face_board.data
    data["authored_signal"] = 0.5
    data.keyframe_insert(data_path='["authored_signal"]', frame=1)
    data["driven_signal"] = 0.0
    data.driver_add('["driven_signal"]').driver.expression = "0.5"

    bpy.context.scene.frame_set(1)  # type: ignore[union-attr]
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()  # type: ignore[union-attr]


@pytest.fixture(scope="module")
def animated_scene_with_a_second_character(rig_factory, tmp_path_factory):
    from fixtures.rigs import RigProfile

    # The first complete character is preparation, while the second import
    # exercises duplication, placement and native ownership in every run.
    profile = RigProfile(face_board=True, materials=True)
    with rig_factory.lease(profile, tmp_path_factory.mktemp("second_character")) as first:
        animate_character(first)
        import_dna(TEST_DNA_FOLDER / "default" / "head.dna")
        yield bpy.context.scene.character_dna.rig_instance_list


def test_second_import_places_the_head_at_the_body_origin(animated_scene_with_a_second_character):
    instance = animated_scene_with_a_second_character[1]
    head, body = instance.head_rig, instance.body_rig
    origin = body.matrix_world.translation
    assert abs(origin.x) > 0.1
    assert tuple(head.location) == pytest.approx(tuple(body.location), abs=1e-5)
    for obj in (head, instance.head_mesh, instance.body_mesh, instance.face_board):
        assert tuple(obj.matrix_world.translation) == pytest.approx(tuple(origin), abs=1e-5), obj.name

    # World-space constraints can make the two heads coincide even with a misplaced rig.
    # The root must also agree in armature space, without compensating for the scene offset.
    assert tuple(head.pose.bones["root"].head) == pytest.approx(tuple(body.pose.bones["root"].head), abs=1e-5)


def test_second_import_places_eye_aim_in_front_of_its_own_eyes(animated_scene_with_a_second_character):
    instance = animated_scene_with_a_second_character[1]
    head, board = instance.head_rig, instance.face_board
    eyes = head.pose.bones["FACIAL_L_Eye"].head + head.pose.bones["FACIAL_R_Eye"].head
    expected = head.matrix_world @ (eyes / 2 + Vector((0, -0.3, 0)))
    aim = board.matrix_world @ board.pose.bones["CTRL_C_eyesAim"].head
    assert tuple(aim) == pytest.approx(tuple(expected), abs=1e-5)


def test_second_import_places_the_face_board_beside_its_own_head(animated_scene_with_a_second_character):
    instance = animated_scene_with_a_second_character[1]
    head_mesh = instance.head_mesh
    face_board = instance.face_board

    horizontal_gap = get_bounding_box_left_x(face_board) - get_bounding_box_right_x(head_mesh)
    vertical_offset = get_bounding_box_center(face_board).z - get_bounding_box_center(head_mesh).z

    assert horizontal_gap == pytest.approx(0.0, abs=1e-3), "face board is not flush with the right of the head"
    assert vertical_offset == pytest.approx(0.0, abs=1e-3), "face board is not centered on the head"


def test_duplicated_face_board_does_not_inherit_the_source_animation(animated_scene_with_a_second_character):
    source_instance, new_instance = animated_scene_with_a_second_character[:2]

    assert source_instance.face_board.animation_data.action is not None
    assert source_instance.face_board.data.animation_data.action is not None
    assert source_instance.face_board.data.animation_data.drivers.find('["driven_signal"]') is not None
    own_carriers = engine.carriers(new_instance)
    source_carriers = engine.carriers(source_instance)
    assert own_carriers
    convergence_paths = {
        new_instance.face_board.pose.bones[f"GRP_{side}_eyeAim"]
        .constraints[eyes.CONSTRAINT_NAME]
        .path_from_id("influence")
        for side in ("L", "R")
    }
    for owner in (new_instance.face_board, new_instance.face_board.data):
        animation = owner.animation_data
        if animation is None:
            continue
        assert animation.action is None
        assert not animation.nla_tracks
        for curve in animation.drivers:
            if owner == new_instance.face_board and curve.data_path in convergence_paths:
                assert curve.driver.is_simple_expression
                assert len(curve.driver.variables) == 1
                variable = curve.driver.variables[0]
                assert variable.name == "convergence"
                assert variable.targets[0].id == new_instance.face_board
                assert variable.targets[0].data_path == (
                    new_instance.face_board.pose.bones[eyes.SWITCH_NAME].path_from_id("location") + "[0]"
                )
                continue
            assert any(owned_curve(curve, carrier) for carrier in own_carriers)
            assert not any(owned_curve(curve, carrier) for carrier in source_carriers)

    for control_name in ("CTRL_C_jaw", "CTRL_L_mouth_cornerPull", "CTRL_C_eye"):
        pose_bone = new_instance.face_board.pose.bones.get(control_name)
        assert pose_bone.location.length == pytest.approx(0.0, abs=1e-5), (
            f"'{control_name}' kept the expression it was copied from"
        )


def test_duplicated_face_board_follows_its_own_head(animated_scene_with_a_second_character):
    instance = animated_scene_with_a_second_character[1]

    for control_name in ("CTRL_faceGUI", "CTRL_C_eyesAim"):
        pose_bone = instance.face_board.pose.bones[control_name]
        constraints = [constraint for constraint in pose_bone.constraints if constraint.type == "CHILD_OF"]
        assert len(constraints) == 1
        assert constraints[0].target == instance.body_rig
        assert constraints[0].subtarget == "head"


def test_second_import_leaves_the_first_face_board_alone(animated_scene_with_a_second_character):
    """Positioning the new board must not drag the animated one it was copied from."""
    instance = animated_scene_with_a_second_character[0]
    face_board = instance.face_board

    assert tuple(face_board.location) == pytest.approx((0.0, 0.0, 0.0), abs=1e-5)
    assert face_board.animation_data.action is not None
