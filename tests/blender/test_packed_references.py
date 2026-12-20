"""Object-only references must carry their DNA to a destination with no source files."""

import hashlib
import shutil

from pathlib import Path

import bpy
import pytest

from test_reference_blend_file import _sample_playback

from character_dna import utilities
from character_dna.dna_io import document, packing
from character_dna.runtime import engine
from character_dna.utilities import reference
from fixtures.compact_dna import STATE_BONES
from fixtures.rigs import RigProfile, reset_scene
from fixtures.scene import _add_reference_control_rig


@pytest.fixture(scope="module")
def packed_character(setup_reference_blend_file, tmp_path_factory):
    """Pack the animated character from private inputs, then take those inputs offline."""
    root = tmp_path_factory.mktemp("packed_reference")
    external = root / "external"
    external.mkdir()
    blend = root / "packed.blend"
    bpy.ops.wm.open_mainfile(filepath=str(setup_reference_blend_file))
    try:
        instance = utilities.get_active_rig_instance()
        poses = _sample_playback(instance)
        hashes = {}
        for kind in ("head", "body"):
            original = external / f"{kind}.dna"
            shutil.copyfile(setup_reference_blend_file.parent / original.name, original)
            instance[f"{kind}_dna_file_path"] = str(original)
            hashes[kind] = hashlib.sha256(original.read_bytes()).hexdigest()
        assert bpy.ops.character_dna.pack_dna_files() == {"FINISHED"}
        # Simulate opening the character in an unrelated session on another machine.
        for kind in hashes:
            path = f"//unavailable/{kind}.dna"
            instance[f"{kind}_dna_file_path"] = path
            for carrier in engine.carriers(instance):
                carrier[f"{kind}_dna_file_path"] = path
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True)
    finally:
        reset_scene()
    external.rename(root / "offline")
    return blend, hashes, poses


def test_packed_reference_inspector(packed_character):
    """The file browser's standalone process transmits digests, never the DNA or old cache paths."""
    blend, hashes, _poses = packed_character
    data, error = utilities.extract_rig_instance_data_from_blend_file(blend)
    assert not error, error
    (descriptor,) = reference.validate_descriptors(data, ["ada"])
    assert descriptor["packed_dna"] == hashes
    assert descriptor["head_dna_file_path"] == descriptor["body_dna_file_path"] == ""
    with pytest.raises(ValueError, match="missing body DNA file"):
        reference.validate_descriptors({"ada": {**descriptor, "packed_dna": {"head": hashes["head"]}}}, ["ada"])


@pytest.mark.parametrize("mode", ["APPEND", "LINK", "EDITABLE_LINK"])
def test_reference_packed_combined_document(rig_factory, compact_dna, tmp_path, mode):
    """The merged surface and its two detached canonical meshes must travel with their document."""
    profile = RigProfile(
        asset=str(compact_dna), pose_bones=(*STATE_BONES, "hand_l"), face_board=True, document_mode="combined"
    )
    blend = tmp_path / "combined.blend"
    with rig_factory.lease(profile, tmp_path / "source") as instance:
        name = instance.name
        original = Path(instance["combined_dna_path"])
        expected = original.read_bytes()
        jaw = instance.face_board.pose.bones["CTRL_C_jaw"]
        for frame, value in ((1, 0.0), (10, 0.8), (25, 0.2)):
            jaw.location.y = value
            jaw.keyframe_insert(data_path="location", index=1, frame=frame)
        _add_reference_control_rig(instance, bpy.data.collections[name])
        poses = _sample_playback(instance)
        assert bpy.ops.character_dna.pack_dna_files() == {"FINISHED"}
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True)
    original.rename(tmp_path / "offline.dna")
    try:
        data, error = utilities.extract_rig_instance_data_from_blend_file(blend)
        assert not error, error
        assert not data[name]["issues"], data[name]["issues"]
        assert bpy.ops.character_dna.append_or_link_metahuman(
            filepath=str(blend),
            operation_type="APPEND" if mode == "APPEND" else "LINK",
            editable_rig=mode == "EDITABLE_LINK",
            meta_human_names=name,
        ) == {"FINISHED"}
        imported = utilities.get_active_rig_instance()
        assert _sample_playback(imported) == pytest.approx(poses, abs=1e-5)
        shot = tmp_path / "shot.blend"
        assert bpy.ops.wm.save_as_mainfile(filepath=str(shot)) == {"FINISHED"}
        reset_scene()
        if mode == "APPEND":
            blend.rename(tmp_path / "offline.blend")
        assert bpy.ops.wm.open_mainfile(filepath=str(shot), use_scripts=False) == {"FINISHED"}
        instance = utilities.get_active_rig_instance()
        assert _sample_playback(instance) == pytest.approx(poses, abs=1e-5)
        block = instance.head_rig[reference.PACKED_DNA_KEY]
        assert block == instance.body_rig[reference.PACKED_DNA_KEY]
        assert bool(block.library) == (mode != "APPEND")
        restored = Path(instance["combined_dna_path"])
        assert restored.read_bytes() == expected
        if hasattr(instance, "converter_merge_mode"):
            assert instance.converter_merge_mode == "DNA"
        proxy = instance["dna_merged_surfaces"]["0"]
        root = instance.get_root_collection()
        assert proxy == instance["dna_merge_proxy"] and proxy in set(root.all_objects)
        for kind in ("head", "body"):
            path = Path(instance.component(kind).dna_file_path)
            assert document._leases[path][:2] == (restored, kind)
            source = proxy[f"dna_merge_{kind}"]
            assert source == getattr(instance, f"{kind}_mesh") and not source.users_scene
            (collection,) = source["dna_source_collections"]
            if mode == "APPEND":
                assert collection in set(root.children_recursive)
            else:
                assert collection.library == block.library
        assert engine.active(instance) and not engine.binding_issues(instance)
    finally:
        reset_scene()


def test_combined_archive_rejects_unrelated_collection(rig_factory, compact_dna, tmp_path):
    """An archived mesh's collection list is not a general exception for external dependencies."""
    profile = RigProfile(asset=str(compact_dna), pose_bones=STATE_BONES, document_mode="combined")
    with rig_factory.lease(profile, tmp_path / "source") as instance:
        assert bpy.ops.character_dna.pack_dna_files() == {"FINISHED"}
        inspected = reference.describe_instance(bpy.context.scene, "character_dna", instance)
        source = instance["dna_merge_proxy"]["dna_merge_head"]
        external = bpy.data.collections.new("Unrelated")
        source["dna_source_collections"] = [*source["dna_source_collections"], external]
        descriptor = reference.describe_instance(bpy.context.scene, "character_dna", instance)
        assert descriptor["issues"] == [f"Unsupported scene/collection dependency: {source.name} -> Unrelated"]
        with pytest.raises(reference.LegacyDataError, match="Unrelated"):
            reference.validate_descriptors({instance.name: descriptor}, [instance.name])
        # Simulate a library edited after the file browser inspected it.
        for kind in ("head", "body"):
            instance["dna_merge_proxy"][f"dna_merge_{kind}"]["dna_source_collections"] = [external]
        blend = tmp_path / "changed.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True)
    before = set(bpy.data.user_map())
    with pytest.raises(ValueError, match="outside the inspected character hierarchy"):
        reference.import_characters(bpy.context, str(blend), [inspected], "APPEND", False)
    assert set(bpy.data.user_map()) == before


def test_packed_mesh_reference_metadata():
    """A mesh-only character can carry a packed resource without an armature."""
    reset_scene()
    try:
        root = bpy.data.collections.new("MeshOnly")
        bpy.context.scene.collection.children.link(root)
        mesh = bpy.data.objects.new("MeshOnly_head", bpy.data.meshes.new("MeshOnly"))
        root.objects.link(mesh)
        block = bpy.data.texts.new(".mesh-only")
        mesh[reference.PACKED_DNA_KEY] = block
        payload = b"DNA\0test"
        digest = hashlib.sha256(payload).hexdigest()
        block["schema_version"] = reference.PACKED_DNA_SCHEMA
        block["kind"] = "head"
        block["payload"] = payload
        block["size"] = len(payload)
        block["sha256"] = digest
        record = {"name": root.name, "head_mesh": mesh, "head_dna_file_path": "//missing.dna"}
        descriptor = reference.describe_instance(bpy.context.scene, "character_dna", record)
        assert descriptor["packed_dna"] == {"head": digest}
        assert descriptor["head_dna_file_path"] == ""
        block["kind"] = "body"
        invalid = reference.describe_instance(bpy.context.scene, "character_dna", record)
        with pytest.raises(ValueError, match="invalid packed head DNA metadata"):
            reference.validate_descriptors({"MeshOnly": invalid}, ["MeshOnly"])
    finally:
        reset_scene()


@pytest.mark.parametrize(
    ("mode", "pack_library"),
    [("APPEND", False), ("LINK", False), ("LINK", True), ("EDITABLE_LINK", False), ("EDITABLE_LINK", True)],
)
def test_packed_reference_playback(packed_character, tmp_path, mode, pack_library, caplog):
    """Check the real operator, object ownership, native playback, and a cold destination reload."""
    blend, hashes, poses = packed_character
    source = tmp_path / "source.blend"
    shutil.copyfile(blend, source)
    shot = tmp_path / "shot.blend"
    reset_scene()
    try:
        bpy.ops.wm.save_as_mainfile(filepath=str(shot))
        caplog.clear()
        assert bpy.ops.character_dna.append_or_link_metahuman(
            filepath=str(source),
            operation_type="APPEND" if mode == "APPEND" else "LINK",
            editable_rig=mode == "EDITABLE_LINK",
            relative_path=True,
            meta_human_names="ada",
        ) == {"FINISHED"}
        for reload in (False, True):
            if reload:
                if pack_library:
                    assert bpy.ops.file.pack_libraries() == {"FINISHED"}
                bpy.ops.wm.save_as_mainfile(filepath=str(shot))
                reset_scene()
                if mode == "APPEND" or pack_library:
                    source.rename(tmp_path / "offline.blend")
                bpy.ops.wm.open_mainfile(filepath=str(shot), use_scripts=False)
            instance = utilities.get_active_rig_instance()
            assert engine.active(instance) and not engine.binding_issues(instance)
            for kind, expected in hashes.items():
                rig = getattr(instance, f"{kind}_rig")
                block = rig[reference.PACKED_DNA_KEY]
                assert bool(block.library) == (mode != "APPEND")
                assert reference.packed_digest(rig, kind) == expected
                path = Path(bpy.path.abspath(getattr(instance, f"{kind}_dna_file_path")))
                assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
            assert _sample_playback(instance) == pytest.approx(poses, abs=1e-5)
            assert "DNA file not found" not in caplog.text
        assert packing.unpack_all() == (2 if mode == "APPEND" else 0)
        assert _sample_playback(instance) == pytest.approx(poses, abs=1e-5)
        for kind in hashes:
            assert packing.is_packed(instance, kind) == (mode != "APPEND")
    finally:
        reset_scene()


def test_invalid_packed_reference_rolls_back_before_adoption(tmp_path, monkeypatch):
    """Distinguish metadata errors from corruption found only when the object is read."""
    reset_scene()
    try:
        root = bpy.data.collections.new("Broken")
        bpy.context.scene.collection.children.link(root)
        rig = bpy.data.objects.new("Broken_head_rig", bpy.data.armatures.new("Broken"))
        root.objects.link(rig)
        block = bpy.data.texts.new(".broken")
        rig[reference.PACKED_DNA_KEY] = block
        record = {"name": root.name, "head_rig": rig, "auto_evaluate": False}
        descriptor = reference.describe_instance(bpy.context.scene, "character_dna", record)
        with pytest.raises(ValueError, match="invalid packed head DNA metadata"):
            reference.validate_descriptors({"Broken": descriptor}, ["Broken"])

        block["schema_version"] = reference.PACKED_DNA_SCHEMA
        block["kind"] = "head"
        block["payload"] = b"invalid"
        block["size"] = len(block["payload"])
        block["sha256"] = "0" * 64
        descriptor = reference.describe_instance(bpy.context.scene, "character_dna", record)
        selected = reference.validate_descriptors({"Broken": descriptor}, ["Broken"])
        path = tmp_path / "corrupt.blend"
        bpy.data.libraries.write(str(path), {root})
        reset_scene()
        before = set(bpy.data.user_map())
        monkeypatch.setattr(engine, "adopt", lambda _instance: pytest.fail("Cannot adopt corrupted DNA"))
        with pytest.raises(ValueError, match=r"(?i)(packed|checksum|digest)"):
            reference.import_characters(bpy.context, str(path), selected, "APPEND", False)
        assert not utilities.get_addon_scene_properties().rig_instance_list
        assert set(bpy.data.user_map()) == before
    finally:
        reset_scene()
