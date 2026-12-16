"""Edits and backup restores publish to the packed owner without touching the sender's files."""

from pathlib import Path

import bpy
import pytest

from test_dna_operation_backups import configure_backups
from test_swing_twist_editor import swing_twist_state_bones  # noqa: F401 - imported pytest fixture

from character_dna.bindings import dna
from character_dna.dna_io import document, get_dna_reader, get_dna_writer, packing, release_dna_handle
from character_dna.editors.backup_manager import core as backups
from character_dna.editors.swing_twist_editor.editor import SwingTwistEditor
from character_dna.runtime import controller
from character_dna.utilities import get_active_rig_instance
from character_dna.utilities.reference import PACKED_DNA_KEY
from fixtures.rigs import RigProfile


@pytest.fixture(params=["separate", "combined"])
def character(request, rig_factory, compact_dna, tmp_path, swing_twist_state_bones):  # noqa: F811
    profile = RigProfile(asset=str(compact_dna), document_mode=request.param, pose_bones=swing_twist_state_bones)
    with rig_factory.lease(profile, tmp_path / "source") as instance:
        yield instance


def source(instance):
    return Path(bpy.path.abspath(instance.get("combined_dna_path") or instance.head_dna_file_path))


def rename_head(instance):
    path = Path(bpy.path.abspath(instance.head_dna_file_path))
    reader = get_dna_reader(path)
    writer = get_dna_writer(path)
    try:
        writer.setFrom(reader, dna.DataLayer_All, dna.UnknownLayerPolicy_Preserve, None)
        writer.setName("edited_head")
    finally:
        release_dna_handle(reader)
    try:
        instance.destroy()
        writer.write()
    finally:
        release_dna_handle(writer)


def test_edit_survives_save_reopen_and_unpack(character, tmp_path):
    original = source(character)
    before = original.read_bytes()
    assert bpy.ops.character_dna.pack_dna_files() == {"FINISHED"}
    body = character.body_rig[PACKED_DNA_KEY]["sha256"]
    assert source(character) != original
    with controller.authoring_operation(character):
        rename_head(character)
    blob = character.head_rig[PACKED_DNA_KEY]
    edited = source(character).read_bytes()
    assert blob["payload"] == edited != before
    if character.get("combined_dna_path"):
        assert character.body_rig[PACKED_DNA_KEY] == blob
        assert document.read_document(source(character))[1]["body"] == document.read_document(original)[1]["body"]
    else:
        assert character.body_rig[PACKED_DNA_KEY]["sha256"] == body
    scene = tmp_path / "portable.blend"
    assert bpy.ops.wm.save_as_mainfile(filepath=str(scene)) == {"FINISHED"}
    assert bpy.ops.wm.open_mainfile(filepath=str(scene)) == {"FINISHED"}
    restored = get_active_rig_instance()
    with controller.preserve_bindings():
        restored.head_initialize(update_raw_control_list=False)
    assert restored.head_dna_reader.getName() == "edited_head"
    assert bpy.ops.character_dna.unpack_dna_files(method="LOCAL") == {"FINISHED"}
    assert source(restored).read_bytes() == edited
    if restored.get("combined_dna_path"):
        assert restored["combined_dna_path"].startswith("//")
        document.collect_scene_bridges(restored)
        document.publish_scene_bridges(restored)
    assert original.read_bytes() == before


def test_failed_editor_and_publication_restore_packed_bytes(character, monkeypatch):
    assert bpy.ops.character_dna.pack_dna_files() == {"FINISHED"}
    character.editor_component = "head"
    component = Path(character.head_dna_file_path)
    before = component.read_bytes()
    document_before = source(character).read_bytes()
    block = character.head_rig[PACKED_DNA_KEY]

    def fail(_paths):
        raise RuntimeError("injected failure")

    with controller.authoring_operation(character):
        with pytest.raises(RuntimeError, match="injected failure"), document.edit_transaction(character):
            rename_head(character)
            assert character.head_rig[PACKED_DNA_KEY] == block
            raise RuntimeError("injected failure")
        assert component.read_bytes() == before
        monkeypatch.setattr(packing, "publish_paths", fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            rename_head(character)
    assert component.read_bytes() == before
    assert source(character).read_bytes() == document_before
    assert character.head_rig[PACKED_DNA_KEY] == block
    assert block["payload"] == document_before


def test_body_editor_commit_updates_packed_owner(character, tmp_path, monkeypatch):
    configure_backups(monkeypatch, tmp_path)
    external = Path(character.get("combined_dna_path") or character.body_dna_file_path)
    before = external.read_bytes()
    assert bpy.ops.character_dna.pack_dna_files() == {"FINISHED"}
    character.editor_component = "body"
    editor = SwingTwistEditor.for_instance(character)
    editor.enter(bpy.context)
    character.swing_twist_editor.setups[0].outputs[0].weight = 0.25
    editor.commit(bpy.context)
    working = Path(character.get("combined_dna_path") or character.body_dna_file_path)
    assert character.body_rig[PACKED_DNA_KEY]["payload"] == working.read_bytes() != before
    assert external.read_bytes() == before


def test_backup_restores_new_working_copy_after_reopen(character, tmp_path, monkeypatch):
    configure_backups(monkeypatch, tmp_path)
    original = source(character)
    before = original.read_bytes()
    assert bpy.ops.character_dna.pack_dna_files() == {"FINISHED"}
    backup_id = backups.create_backup(character, backups.BackupType.MANUAL)
    assert backup_id
    with controller.authoring_operation(character):
        rename_head(character)
    assert character.head_rig[PACKED_DNA_KEY]["payload"] != before
    scene = tmp_path / "edited.blend"
    assert bpy.ops.wm.save_as_mainfile(filepath=str(scene)) == {"FINISHED"}
    assert bpy.ops.wm.open_mainfile(filepath=str(scene)) == {"FINISHED"}
    restored = get_active_rig_instance()
    assert backups.restore_backup(restored, backup_id)
    assert packing.restore_instance(restored)
    assert restored.head_rig[PACKED_DNA_KEY]["payload"] == source(restored).read_bytes() == before
    if restored.get("combined_dna_path"):
        assert Path(restored.head_dna_file_path).read_bytes() == document.read_document(original)[1]["head"]
    assert original.read_bytes() == before


def test_edited_cache_cannot_replace_embedded_copy(character):
    assert bpy.ops.character_dna.pack_dna_files() == {"FINISHED"}
    block = character.head_rig[PACKED_DNA_KEY]
    cache = source(character)
    character.destroy()
    if character.get("combined_dna_path"):
        component = Path(character.head_dna_file_path)
        component.write_bytes(b"edited disposable partition")
        with pytest.raises(ValueError, match="component changed"):
            document.validate_write(component)
    cache.write_bytes(b"changed by another process")
    with pytest.raises(ValueError, match="changed"):
        document.validate_write(Path(character.head_dna_file_path))
    assert character.head_rig[PACKED_DNA_KEY] == block
    assert block["payload"] != cache.read_bytes()


def test_reimport_guard_and_duplicate_preserve_packed_owners(character, tmp_path):
    original = source(character)
    name = character.name
    if not character.get("combined_dna_path"):
        target = tmp_path / f"{name}.dna"
        target.write_bytes(original.read_bytes())
    else:
        target = original
    assert bpy.ops.character_dna.pack_dna_files() == {"FINISHED"}
    blob = character.head_rig[PACKED_DNA_KEY]
    with pytest.raises(RuntimeError, match="Unpack DNA Files"):
        bpy.ops.character_dna.import_dna(filepath=str(target))
    assert bpy.ops.character_dna.duplicate_rig_instance(new_folder=str(tmp_path), copy_face_board=False) == {"FINISHED"}
    instances = bpy.context.scene.character_dna.rig_instance_list
    duplicate = instances[f"{name}_copy"]
    assert instances[name].head_rig[PACKED_DNA_KEY] == blob
    for kind in document.PARTITIONS:
        assert not packing.is_packed(duplicate, kind)
        assert (tmp_path / duplicate.name / f"{kind}.dna").read_bytes() == Path(
            instances[name].component(kind).dna_file_path
        ).read_bytes()


def test_explicit_conversion_creates_external_files(character, tmp_path, monkeypatch):
    configure_backups(monkeypatch, tmp_path)
    original = source(character)
    before = original.read_bytes()
    assert bpy.ops.character_dna.pack_dna_files() == {"FINISHED"}
    character.converter_merge_mode = "DNA"
    operation = (
        bpy.ops.character_dna.split_components
        if character.get("combined_dna_path")
        else bpy.ops.character_dna.merge_components
    )
    character.output.folder_path = ""
    with pytest.raises(RuntimeError, match="output folder"):
        operation()
    assert packing.is_packed(character, "head")
    directory = tmp_path / "published"
    character.output.folder_path = str(directory)
    assert operation() == {"FINISHED"}
    assert source(character).parent == directory
    assert not any(packing.is_packed(character, kind) for kind in document.PARTITIONS)
    assert original.read_bytes() == before
