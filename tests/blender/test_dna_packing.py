"""Exercise stored bytes and recovery through real Blender IDs and the two public commands."""

import hashlib
import shutil
import subprocess
import sys
import textwrap

from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace

import bpy
import pytest

from character_dna import utilities
from character_dna.dna_io import packing
from character_dna.runtime import engine
from character_dna.utilities.reference import PACKED_DNA_KEY, PACKED_DNA_ORIGINAL
from constants import REPO_ROOT
from fixtures.compact_dna import STATE_BONES
from fixtures.rigs import RigProfile


def _character(scene, name, folder, kinds=("head", "body")):
    instance = scene.character_dna.rig_instance_list.add()
    instance["name"] = name
    instance["auto_evaluate"] = False
    for kind in kinds:
        rig = bpy.data.objects.new(f"{name}_{kind}", bpy.data.armatures.new(kind))
        scene.collection.objects.link(rig)
        instance[f"{kind}_rig"] = rig
        instance[f"{kind}_dna_file_path"] = str(folder / f"{kind}.dna")
    return instance


def test_standalone_round_trip_and_driver_recovery(rig_factory, compact_dna, tmp_path, monkeypatch):
    folder = tmp_path / "sources"
    profile = RigProfile(asset=str(compact_dna), face_board=True, pose_bones=STATE_BONES, materials=True)
    with rig_factory.lease(profile, folder) as instance:
        originals = {kind: folder / f"{kind}.dna" for kind in ("head", "body")}
        expected = {kind: path.read_bytes() for kind, path in originals.items()}
        assert bpy.ops.character_dna.pack_dna_files() == {"FINISHED"}
        assert bpy.ops.character_dna.pack_dna_files() == {"CANCELLED"}
        for kind, data in expected.items():
            block = instance.component(kind).rig[PACKED_DNA_KEY]
            assert block["payload"] == data
            assert block["sha256"] == hashlib.sha256(data).hexdigest()
            assert not block.use_module and not block.use_fake_user
            assert Path(instance.component(kind).dna_file_path) != originals[kind]
        old = Path(instance.head_dna_file_path)
        path = tmp_path / "portable.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(path))
        for file in originals.values():
            file.rename(file.with_suffix(".offline"))
        bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
        restored = utilities.get_active_rig_instance()
        assert engine.active(restored) and not engine.errors()
        assert not old.exists()
        assert Path(restored.head_dna_file_path).read_bytes() == expected["head"]
        with monkeypatch.context() as patch:

            def unexpected_read(*_args):
                pytest.fail("Playback must reuse the loaded DNA")

            patch.setattr(packing, "_payload", unexpected_read)
            patch.setattr(packing, "_materialize", unexpected_read)
            for frame in range(2, 12):
                bpy.context.scene.frame_set(frame)
            assert engine.active(restored) and not engine.errors()
        assert bpy.ops.character_dna.force_evaluate() == {"FINISHED"}
        assert engine.active(restored)
        assert bpy.ops.character_dna.unpack_dna_files(method="ORIGINAL") == {"FINISHED"}
        for kind, original in originals.items():
            assert original.read_bytes() == expected[kind]
            assert Path(restored.component(kind).dna_file_path) == original
            assert not packing.is_packed(restored, kind)
        assert bpy.ops.character_dna.unpack_dna_files(method="ORIGINAL") == {"CANCELLED"}
        assert engine.active(restored) and not engine.binding_issues(restored)


def test_identical_data_gets_private_working_copies(empty_character_scene, compact_dna_asset, tmp_path):
    first = _character(empty_character_scene, "Ada", compact_dna_asset, ("head",))
    second = _character(bpy.data.scenes.new("Another scene"), "Double", compact_dna_asset, ("head",))
    assert packing.pack_all() == 2
    original = first.head_rig[PACKED_DNA_KEY]
    assert second.head_rig[PACKED_DNA_KEY] == original
    assert first.head_dna_file_path != second.head_dna_file_path
    working = Path(first.head_dna_file_path)
    data = working.read_bytes()
    # A second revision contains NUL bytes. In-place byte assignment would truncate it in Blender.
    changed = data + b"\x00revision two"
    working.write_bytes(changed)
    packing.publish_path(working)
    assert first.head_rig[PACKED_DNA_KEY] != original
    assert first.head_rig[PACKED_DNA_KEY]["payload"] == changed
    assert second.head_rig[PACKED_DNA_KEY]["payload"] == data
    assert Path(second.head_dna_file_path).read_bytes() == data
    assert (compact_dna_asset / "head.dna").read_bytes() == data
    with pytest.raises(ValueError, match="overwrite each other"):
        packing.unpack_all("ORIGINAL", overwrite=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(tmp_path / "both.blend"))
    assert packing.unpack_all() == 2
    for instance, expected in ((first, changed), (second, data)):
        assert instance.head_dna_file_path.replace("\\", "/") == f"//DNA/{instance.name}/head.dna"
        assert (tmp_path / "DNA" / instance.name / "head.dna").read_bytes() == expected


def test_missing_or_invalid_sources_never_pack_a_subset(empty_character_scene, compact_dna_asset, tmp_path):
    instance = _character(empty_character_scene, "Missing", tmp_path)
    shutil.copyfile(compact_dna_asset / "head.dna", tmp_path / "head.dna")
    for error in ("Missing body", "Invalid binary"):
        with pytest.raises(ValueError, match=error):
            packing.pack_all()
        assert PACKED_DNA_KEY not in instance.head_rig
        assert PACKED_DNA_KEY not in instance.body_rig
        assert Path(instance.head_dna_file_path).parent == tmp_path
        (tmp_path / "body.dna").write_bytes(b"not DNA")


def test_corruption_never_falls_back_or_overwrites_originals(empty_character_scene, compact_dna_asset, tmp_path):
    instance = _character(empty_character_scene, "Corrupt", compact_dna_asset)
    packing.pack_all()
    block = instance.body_rig[PACKED_DNA_KEY]
    block["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checksum"):
        packing.restore_instance(instance)
    with pytest.raises(ValueError, match="checksum"):
        packing.unpack_all("ORIGINAL", overwrite=True)
    packing.restore_scene()
    assert not instance.body_dna_file_path
    assert packing.is_packed(instance, "body")
    assert not (tmp_path / "DNA").exists()


def test_unpack_protects_existing_files_and_rolls_back(empty_character_scene, compact_dna_asset, tmp_path, monkeypatch):
    instance = _character(empty_character_scene, "Ada", compact_dna_asset)
    bpy.ops.wm.save_as_mainfile(filepath=str(tmp_path / "shot.blend"))
    packing.pack_all()
    folder = tmp_path / "DNA" / "Ada"
    folder.mkdir(parents=True)
    head = folder / "head.dna"
    head.write_bytes(b"keep this")
    with pytest.raises(ValueError, match="already exists"):
        packing.unpack_all()
    assert head.read_bytes() == b"keep this"
    assert not (folder / "body.dna").exists()
    write = packing.document.replace_file

    def fail_second(path, data):
        if path.name == "body.dna":
            raise OSError("no space")
        write(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(packing.document, "replace_file", fail_second)
        with pytest.raises(OSError, match="no space"):
            packing.unpack_all(overwrite=True)
    assert head.read_bytes() == b"keep this"
    assert not (folder / "body.dna").exists()
    assert packing.is_packed(instance, "head") and packing.is_packed(instance, "body")
    assert packing.unpack_all(overwrite=True) == 2
    assert head.read_bytes() == (compact_dna_asset / "head.dna").read_bytes()


def test_unpack_preserves_concurrently_created_file(empty_character_scene, compact_dna_asset, tmp_path, monkeypatch):
    instance = _character(empty_character_scene, "Ada", compact_dna_asset)
    bpy.ops.wm.save_as_mainfile(filepath=str(tmp_path / "shot.blend"))
    packing.pack_all()
    folder = tmp_path / "DNA" / "Ada"
    body = folder / "body.dna"
    original_open = Path.open

    def interleaved_open(path, mode="r", *args, **kwargs):
        if mode == "xb" and path == body:
            path.write_bytes(b"another artist's file")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", interleaved_open)
    with pytest.raises(FileExistsError):
        packing.unpack_all()
    assert body.read_bytes() == b"another artist's file"
    assert not (folder / "head.dna").exists()
    assert packing.is_packed(instance, "head") and packing.is_packed(instance, "body")


@pytest.mark.parametrize(
    ("path_type", "absolute"),
    [(PurePosixPath, "/assets/Ada/body.dna"), (PureWindowsPath, r"\\assets\Ada\body.dna")],
)
def test_original_destination_distinguishes_blender_paths(monkeypatch, path_type, absolute):
    """Exercise both path conventions without accessing a filesystem root or network share."""
    monkeypatch.setattr(packing, "Path", path_type)
    monkeypatch.setattr(packing, "is_working_path", lambda _path: False)
    instance = SimpleNamespace(name="Ada")
    owner = {PACKED_DNA_ORIGINAL: absolute}
    destination = packing._destination  # pyright: ignore[reportPrivateUsage]
    assert destination(instance, "body", owner, "ORIGINAL") == path_type(absolute)
    owner[PACKED_DNA_ORIGINAL] = "//assets/Ada/body.dna"
    with pytest.raises(ValueError, match="invalid original"):
        destination(instance, "body", owner, "ORIGINAL")


def test_unpack_rejects_untrusted_original_path(empty_character_scene, compact_dna_asset, tmp_path):
    instance = _character(empty_character_scene, "Ada", compact_dna_asset, ("body",))
    packing.pack_all()
    for target in ("//relative.dna", str(tmp_path / "other.txt")):
        instance.body_rig[PACKED_DNA_ORIGINAL] = target
        with pytest.raises(ValueError, match="invalid original"):
            packing.unpack_all("ORIGINAL", overwrite=True)
        assert not (tmp_path / "other.txt").exists()
        assert packing.is_packed(instance, "body")


def test_real_undo_redo_of_pack_and_unpack(tmp_path, compact_dna_asset):
    """Use isolated global undo so the test process never retains invalid Blender wrappers."""
    source = tmp_path / "body.dna"
    shutil.copyfile(compact_dna_asset / "body.dna", source)
    script = textwrap.dedent(
        f"""
        import sys, bpy
        from pathlib import Path
        sys.path.insert(0, {str(REPO_ROOT / "src/addons")!r})
        bpy.ops.preferences.addon_enable(module='character_dna')
        bpy.ops.wm.read_homefile(use_empty=True)
        from character_dna.dna_io import packing
        bpy.context.preferences.edit.use_global_undo = True
        scene = bpy.context.scene
        item = scene.character_dna.rig_instance_list.add()
        item['name'] = 'Ada'
        item['auto_evaluate'] = False
        obj = bpy.data.objects.new('Body', bpy.data.armatures.new('Body'))
        scene.collection.objects.link(obj)
        item['body_rig'] = obj
        item['body_dna_file_path'] = {str(source)!r}
        bpy.ops.ed.undo_push(message='External')
        assert bpy.ops.character_dna.pack_dna_files() == {{'FINISHED'}}
        bpy.ops.ed.undo_push(message='Packed')
        assert bpy.ops.character_dna.unpack_dna_files(method='ORIGINAL') == {{'FINISHED'}}
        bpy.ops.ed.undo_push(message='Unpacked')
        for op, packed in [('undo', True), ('undo', False), ('redo', True), ('redo', False)]:
            assert getattr(bpy.ops.ed, op)() == {{'FINISHED'}}
            item = bpy.context.scene.character_dna.rig_instance_list[0]
            assert packing.is_packed(item, 'body') == packed, (op, packed, item.body_dna_file_path)
            assert Path(item.body_dna_file_path).read_bytes() == Path({str(source)!r}).read_bytes()
        assert bpy.ops.ed.undo() == {{'FINISHED'}}
        item = bpy.context.scene.character_dna.rig_instance_list[0]
        working = Path(item.body_dna_file_path)
        original = working.read_bytes()
        updated = original + bytes([0]) + b'edited'
        working.write_bytes(updated)
        packing.publish_path(working)
        bpy.ops.ed.undo_push(message='Edited')
        for op, expected in [('undo', original), ('redo', updated)]:
            assert getattr(bpy.ops.ed, op)() == {{'FINISHED'}}
            item = bpy.context.scene.character_dna.rig_instance_list[0]
            assert Path(item.body_dna_file_path).read_bytes() == expected
        assert Path({str(source)!r}).read_bytes() == original
        print('PACKING_UNDO_OK', flush=True)
        """
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(REPO_ROOT / "tests/utilities/process.py"), script],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0 and "PACKING_UNDO_OK" in result.stdout, (result.stdout + result.stderr)[-3000:]
