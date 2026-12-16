"""Exercise Blender's own library operators, without the add-on's reference importer."""

import os
import shutil

from types import SimpleNamespace

import bpy
import pytest

from test_packed_references import packed_character as packed_character_fixture
from test_reference_blend_file import _sample_playback

from character_dna import utilities
from character_dna.runtime import engine
from character_dna.utilities import reference
from fixtures.rigs import reset_scene


packed_character = packed_character_fixture


def _assert_collection_playback(hashes, poses, linked, instanced):
    assert not utilities.get_addon_scene_properties().rig_instance_list
    assert any(obj.instance_collection for obj in bpy.context.scene.objects) == instanced
    carriers = {carrier["component"]: carrier for carrier in engine.carriers()}
    rigs = {}
    for kind, expected in hashes.items():
        carrier = carriers[kind]
        assert carrier.as_pointer() in engine._records
        rig = carrier["rig"]
        assert bool(rig.library) == linked
        assert bool(rig[reference.PACKED_DNA_KEY].library) == linked
        assert reference.packed_digest(rig, kind) == expected
        rigs[f"{kind}_rig"] = rig
    # The sampler only needs a way to look up the two rigs. This does not
    # install an instance or touch Blender's native driver bindings.
    assert _sample_playback(SimpleNamespace(get=rigs.get, **rigs)) == pytest.approx(poses, abs=1e-5)


@pytest.mark.parametrize(
    ("operation", "options", "instanced"),
    [
        pytest.param("append", {}, False, id="append"),
        pytest.param("link", {"instance_collections": False}, False, id="link-direct"),
        pytest.param("link", {}, True, id="link-default-instance"),
    ],
)
def test_native_packed_collection(packed_character, operation, options, instanced, tmp_path, caplog):
    """An imported collection has no destination RigInstance to supply its DNA paths."""
    blend, hashes, poses = packed_character
    source = tmp_path / "source.blend"
    shutil.copyfile(blend, source)
    shot = tmp_path / "shot.blend"
    reset_scene()
    try:
        caplog.clear()
        operator = getattr(bpy.ops.wm, operation)
        assert operator(directory=str(source / "Collection") + os.sep, filename="ada", **options) == {"FINISHED"}
        _assert_collection_playback(hashes, poses, operation == "link", instanced)
        assert bpy.ops.wm.save_as_mainfile(filepath=str(shot)) == {"FINISHED"}
        reset_scene()
        if operation == "append":
            source.rename(tmp_path / "offline.blend")
        assert bpy.ops.wm.open_mainfile(filepath=str(shot), use_scripts=False) == {"FINISHED"}
        _assert_collection_playback(hashes, poses, operation == "link", instanced)
        if instanced:
            # A cached instancer must not keep evaluating a collection it no longer displays.
            empty = next(obj for obj in bpy.context.scene.objects if obj.instance_collection)
            original = empty.instance_collection
            empty.instance_collection = bpy.data.collections.new("Different")
            bpy.context.view_layer.update()
            assert not any(
                engine._in_view_layer(record, bpy.context.view_layer.depsgraph) for record in engine._records.values()
            )
            empty.instance_collection = original
            bpy.context.view_layer.update()
            _assert_collection_playback(hashes, poses, True, True)
        assert "DNA file not found" not in caplog.text
    finally:
        reset_scene()
