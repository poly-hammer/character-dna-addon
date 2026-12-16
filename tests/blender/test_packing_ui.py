"""Manual DNA packing belongs to the core add-on and does not change Blender's resource policy."""

import hashlib
import shutil
import subprocess
import sys
import textwrap

from types import SimpleNamespace
from unittest.mock import Mock, call

import bpy
import pytest

from character_dna import dna_io, operators, registration
from character_dna.dna_io import document, merged_graph
from character_dna.ui import menus, view_3d
from constants import HEAD_DNA_FILE, REPO_ROOT


@pytest.mark.parametrize("combined", [False, True])
def test_free_edition_packs_reopens_and_unpacks_offline(tmp_path, compact_dna_asset, combined, monkeypatch):
    """Exercise both file operators in a clean process where Pro modules cannot be imported."""
    source = tmp_path / "ada" / ("ada.dna" if combined else "head.dna")
    source.parent.mkdir()
    if combined:
        monkeypatch.setattr(merged_graph, "HEAD_TO_BODY_EDGE_LOOP_FILE_PATH", compact_dna_asset / "necklines.json")
        document.merge_files({kind: compact_dna_asset / f"{kind}.dna" for kind in document.PARTITIONS}, source, "ada")
    else:
        shutil.copyfile(HEAD_DNA_FILE, source)
        shutil.copyfile(HEAD_DNA_FILE.with_name("ExportManifest.json"), source.with_name("ExportManifest.json"))
    expected = hashlib.sha256(source.read_bytes()).digest()
    script = textwrap.dedent(
        f"""
        import sys
        from pathlib import Path
        import bpy
        import addon_utils

        sys.path.insert(0, {str(REPO_ROOT / "src/addons")!r})
        sys.modules["character_dna.editors"] = None
        from character_dna import registration, properties, utilities
        properties.CharacterWindowManagerProperties.data["editors_available"] = False
        assert addon_utils.enable("character_dna", default_set=True) is not None
        assert utilities.get_editors() is None
        from character_dna.dna_io import packing

        source = Path({str(source)!r})
        blend = source.parent.parent / "packed.blend"
        bpy.ops.wm.read_homefile(use_empty=True)
        assert bpy.ops.character_dna.import_dna(
            filepath=str(source), include_body={combined!r}, import_mesh=False, import_bones=True,
            import_face_board=True, import_shape_keys=False, import_materials=False,
        ) == {{"FINISHED"}}
        assert bpy.ops.character_dna.pack_dna_files() == {{"FINISHED"}}
        assert bpy.ops.wm.save_as_mainfile(filepath=str(blend), relative_remap=False) == {{"FINISHED"}}
        bpy.ops.wm.read_homefile(use_empty=True)
        source.parent.rename(blend.parent / "offline")
        bpy.ops.wm.open_mainfile(filepath=str(blend), use_scripts=False)
        instance = utilities.get_active_rig_instance()
        assert not instance.is_pro and packing.is_packed(instance, "head")
        assert Path(instance.head_dna_file_path).is_file()
        if {combined!r}:
            assert packing.is_packed(instance, "body") and Path(instance.body_dna_file_path).is_file()
        assert bpy.ops.character_dna.unpack_dna_files() == {{"FINISHED"}}
        assert not packing.is_packed(instance, "head")
        saved = instance.get("combined_dna_path") or instance.head_dna_file_path
        assert saved.startswith("//")
        path = Path(bpy.path.abspath(saved))
        assert path == blend.parent / "DNA" / "ada" / source.name, path
        bpy.ops.wm.read_homefile(use_empty=True)
        addon_utils.disable("character_dna", default_set=False)
        print("DNA_ROUND_TRIP_OK", flush=True)
        """
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(REPO_ROOT / "tests/utilities/process.py"), script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0 and "DNA_ROUND_TRIP_OK" in result.stdout, result.stdout + result.stderr
    restored = tmp_path / "DNA" / "ada" / source.name
    assert hashlib.sha256(restored.read_bytes()).digest() == expected


def test_external_data_menu_registers_only_manual_dna_commands():
    menu = bpy.types.TOPBAR_MT_file_external_data
    draw = menus.dna_packing_menu_items
    assert menu.draw._draw_funcs.count(draw) == 1
    assert not {"save_pre", "save_post", "save_post_fail"}.intersection(registration.app_handlers)
    layout = Mock()
    draw(SimpleNamespace(layout=layout), bpy.context)
    assert layout.method_calls == [
        call.separator(),
        call.operator("character_dna.pack_dna_files"),
        call.operator("character_dna.unpack_dna_files"),
    ]
    assert bpy.ops.character_dna.pack_dna_files.get_rna_type().name == "Pack DNA Files"
    assert bpy.ops.character_dna.unpack_dna_files.get_rna_type().name == "Unpack DNA Files"
    try:
        menus.remove_dna_packing_menu()
        assert draw not in menu.draw._draw_funcs
    finally:
        menus.add_dna_packing_menu()
    menus.add_dna_packing_menu()
    assert menu.draw._draw_funcs.count(draw) == 1


def test_manual_packing_does_not_follow_or_change_auto_pack(monkeypatch):
    packing = SimpleNamespace(pack_all=Mock(return_value=2), unpack_all=Mock(return_value=2))
    monkeypatch.setattr(dna_io, "packing", packing, raising=False)
    previous = bpy.data.use_autopack
    try:
        for enabled in (False, True):
            bpy.data.use_autopack = enabled
            assert bpy.ops.character_dna.pack_dna_files() == {"FINISHED"}
            assert bpy.data.use_autopack == enabled
            assert bpy.ops.character_dna.unpack_dna_files() == {"FINISHED"}
            assert bpy.data.use_autopack == enabled
        assert packing.pack_all.call_count == 2
        assert packing.unpack_all.call_args_list == [call(method="LOCAL", overwrite=False)] * 2
    finally:
        bpy.data.use_autopack = previous


def test_unpack_dialog_never_reuses_overwrite_consent():
    operator = SimpleNamespace(method="ORIGINAL", overwrite=True)
    dialog = Mock(return_value={"RUNNING_MODAL"})
    context = SimpleNamespace(window_manager=SimpleNamespace(invoke_props_dialog=dialog))
    assert operators.UnpackDNAFiles.invoke(operator, context, None) == {"RUNNING_MODAL"}
    assert operator.method == "LOCAL"
    assert operator.overwrite is False
    dialog.assert_called_once()


@pytest.mark.parametrize("kind", ["head", "body"])
@pytest.mark.parametrize("path", [r"C:\Characters\Ada\hero.dna", "/characters/ada/hero.dna"])
def test_packed_path_row_does_not_expose_a_working_file(monkeypatch, kind, path):
    instance = SimpleNamespace(**{f"{kind}_dna_file_path": "/temp/private/working.dna"})
    packing = SimpleNamespace(is_packed=Mock(return_value=True), original_path=Mock(return_value=path))
    monkeypatch.setattr(dna_io, "packing", packing, raising=False)
    layout = Mock()
    view_3d._draw_dna_file(layout, instance, kind)
    packing.original_path.assert_called_once_with(instance, kind)
    layout.row.return_value.label.assert_called_once_with(text="Packed · hero.dna", icon="PACKAGE")
    layout.row.return_value.prop.assert_not_called()


def test_failed_packed_restore_is_visible(monkeypatch):
    instance = SimpleNamespace(head_dna_file_path="")
    monkeypatch.setattr(dna_io, "packing", SimpleNamespace(is_packed=Mock(return_value=True)), raising=False)
    layout = Mock()
    view_3d._draw_dna_file(layout, instance, "head")
    row = layout.row.return_value
    assert row.alert
    row.label.assert_called_once_with(text="Could not restore packed DNA.", icon="ERROR")
    row.prop.assert_not_called()
