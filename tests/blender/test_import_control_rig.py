"""Character DNA can offer a rig build without importing a rig framework itself."""

from types import SimpleNamespace
from unittest.mock import Mock

import bpy
import pytest

from character_dna import control_rig_integration
from character_dna.dna_io import document
from character_dna.ui import importer


class PanelLayout:
    def __init__(self, fields, parent=None, kind="root"):
        self.fields = fields
        self.parent = parent
        self.kind = kind
        self.controls = parent.controls if parent else {}
        self.enabled = True

    def row(self, **options):
        return PanelLayout(self.fields, self, "row")

    def column(self, **options):
        return PanelLayout(self.fields, self, "column")

    def prop(self, operator, field, **options):
        enabled = self.enabled
        parent = self.parent
        while parent:
            enabled &= parent.enabled
            parent = parent.parent
        self.fields[field] = enabled
        self.controls[field] = (self, options)

    def label(self, **options):
        pass


@pytest.mark.parametrize(
    ("kind", "include_body", "mesh", "bones", "build", "provider", "expected"),
    [
        ("head", True, True, True, False, True, [True, False]),
        ("head", False, True, True, True, True, []),
        ("head_only", True, True, True, True, True, []),
        ("body", False, True, True, True, True, [True, True]),
        ("combined", False, True, True, True, True, [True, True]),
        ("combined", False, False, True, True, True, [False, False]),
        ("body", False, True, False, True, True, [False, False]),
        ("body", True, True, True, True, False, []),
    ],
)
def test_import_panel_rig_controls(
    compact_dna, tmp_path, monkeypatch, kind, include_body, mesh, bones, build, provider, expected
):
    path = compact_dna / f"{kind}.dna"
    if kind == "combined":
        path = tmp_path / "Character.dna"
        document.merge_files({part: compact_dna / f"{part}.dna" for part in document.PARTITIONS}, path, "Character")
    elif kind == "head_only":
        path = tmp_path / "CharacterHead.dna"
        path.write_bytes((compact_dna / "head.dna").read_bytes())
    operator = SimpleNamespace(
        filepath=str(path),
        include_body=include_body,
        import_mesh=mesh,
        import_bones=bones,
        build_control_rig=build,
        import_face_board=False,
        alternate_maps_folder="",
    )
    context = SimpleNamespace(space_data=SimpleNamespace(active_operator=operator))
    cache = {}
    monkeypatch.setattr(
        importer.utilities, "get_addon_window_manager_properties", lambda *_: SimpleNamespace(dna_info=cache)
    )
    monkeypatch.setattr(control_rig_integration, "get_api", lambda _: provider)
    fields = {}
    panel = SimpleNamespace(layout=PanelLayout(fields), _get_path_error=lambda _: "")
    try:
        importer.CHARACTER_DNA_EXTRAS_PT_panel.draw(panel, context)
        assert [fields[name] for name in ("build_control_rig", "control_rig_type") if name in fields] == expected
        if expected:
            toggle, options = panel.layout.controls["build_control_rig"]
            framework, enum_options = panel.layout.controls["control_rig_type"]
            props = bpy.ops.character_dna.import_dna.get_rna_type().properties
            assert options.get("text", props["build_control_rig"].name) == "Control Rig"
            assert toggle.kind == "row" and framework.parent is toggle
            assert enum_options["text"] == ""
        if expected and kind == "head":
            assert list(fields)[:4] == ["include_body", "build_control_rig", "control_rig_type", "reuse_face_board"]
    finally:
        importer.release_dna_handle(cache.get("_dna_reader"))


@pytest.mark.parametrize("module", ["character_control_rig", "bl_ext.poly_hammer.character_control_rig"])
def test_only_enabled_compatible_providers_are_discovered(monkeypatch, module):
    api = SimpleNamespace(rig_builder_items=Mock(), build_import_control_rig=Mock())
    load = Mock(return_value=api)
    monkeypatch.setattr(control_rig_integration, "import_module", load)
    context = SimpleNamespace(
        scene=SimpleNamespace(character_control_rig=object()), preferences=SimpleNamespace(addons=[])
    )
    assert control_rig_integration.get_api(context) is None
    load.assert_not_called()
    context.preferences.addons.append(SimpleNamespace(module=module))
    assert control_rig_integration.get_api(context) is api
    load.assert_called_once_with(f"{module}.api")
    del api.build_import_control_rig
    assert control_rig_integration.get_api(context) is None


@pytest.mark.parametrize(("mesh", "bones", "provider"), [(False, True, True), (True, False, True), (True, True, False)])
def test_stale_build_flag_preserves_ordinary_body_import(
    empty_character_scene, compact_dna_asset, monkeypatch, mesh, bones, provider
):
    api = Mock()
    monkeypatch.setattr(control_rig_integration, "get_api", lambda _: api if provider else None)
    assert bpy.ops.character_dna.import_dna(
        filepath=str(compact_dna_asset / "body.dna"),
        import_mesh=mesh,
        import_bones=bones,
        include_body=False,
        build_control_rig=True,
        import_face_board=False,
        import_materials=False,
    ) == {"FINISHED"}
    api.build_import_control_rig.assert_not_called()
    instance = empty_character_scene.character_dna.rig_instance_list[0]
    assert (instance.body_mesh is not None) == mesh
    assert (instance.body_rig is not None) == bones
    assert instance.control_rig is None


@pytest.mark.parametrize("kind", ["body", "head", "combined"])
def test_build_reimport_preserves_bound_body(empty_character_scene, compact_dna, tmp_path, monkeypatch, kind):
    options = {"import_face_board": False, "import_materials": False, "import_mesh": True, "import_bones": True}
    assert bpy.ops.character_dna.import_dna(filepath=str(compact_dna / "body.dna"), **options) == {"FINISHED"}
    instance = empty_character_scene.character_dna.rig_instance_list[0]
    body = instance.body_rig
    control = bpy.data.objects.new("Existing controls", bpy.data.armatures.new("Existing controls"))
    empty_character_scene.collection.objects.link(control)
    instance.control_rig = control
    constraint = body.pose.bones[0].constraints.new("COPY_TRANSFORMS")
    constraint.target = control
    mesh = instance.body_mesh
    paths = (instance.head_dna_file_path, instance.body_dna_file_path)
    if kind == "combined":
        path = tmp_path / "Document.dna"
        document.merge_files({part: compact_dna / f"{part}.dna" for part in document.PARTITIONS}, path, instance.name)
    else:
        path = tmp_path / f"{kind}.dna"
        for filename in ("head.dna", "body.dna", "ExportManifest.json"):
            (tmp_path / filename).write_bytes((compact_dna / filename).read_bytes())
    api = Mock()
    monkeypatch.setattr(control_rig_integration, "get_api", lambda _: api)
    graph = bpy.context.window_manager.character_dna
    evaluation = graph.evaluate_dependency_graph
    assert bpy.ops.character_dna.import_dna(
        filepath=str(path), include_body=kind == "head", build_control_rig=True, **options
    ) == {"CANCELLED"}
    assert graph.evaluate_dependency_graph == evaluation
    assert (instance.head_dna_file_path, instance.body_dna_file_path) == paths
    assert instance.control_rig == control and instance.body_rig == body and instance.body_mesh == mesh
    assert body.pose.bones[0].constraints.get(constraint.name).target == control
    api.build_import_control_rig.assert_not_called()


@pytest.mark.parametrize(("build", "enabled"), [(False, True), (True, False)])
def test_ordinary_reimport_still_replaces_body(
    empty_character_scene, compact_dna, tmp_path, monkeypatch, build, enabled
):
    options = {"import_face_board": False, "import_materials": False, "import_mesh": True, "import_bones": True}
    assert bpy.ops.character_dna.import_dna(filepath=str(compact_dna / "body.dna"), **options) == {"FINISHED"}
    instance = empty_character_scene.character_dna.rig_instance_list[0]
    instance.body_rig["original_armature"] = True
    control = bpy.data.objects.new("Existing controls", bpy.data.armatures.new("Existing controls"))
    empty_character_scene.collection.objects.link(control)
    instance.control_rig = control
    for filename in ("body.dna", "ExportManifest.json"):
        (tmp_path / filename).write_bytes((compact_dna / filename).read_bytes())
    api = Mock()
    monkeypatch.setattr(control_rig_integration, "get_api", lambda _: api if enabled else None)
    path = tmp_path / "body.dna"
    assert bpy.ops.character_dna.import_dna(filepath=str(path), build_control_rig=build, **options) == {"FINISHED"}
    assert path.samefile(bpy.path.abspath(instance.body_dna_file_path))
    assert "original_armature" not in instance.body_rig
    api.build_import_control_rig.assert_not_called()


def test_build_failure_leaves_imported_body_usable(empty_character_scene, compact_dna_asset, monkeypatch):
    api = SimpleNamespace(
        rig_builder_items=lambda: [("RIGIFY", "Rigify", "")],
        build_import_control_rig=Mock(side_effect=ValueError("Unsupported body landmarks")),
    )
    monkeypatch.setattr(control_rig_integration, "get_api", lambda _: api)
    result = bpy.ops.character_dna.import_dna(
        filepath=str(compact_dna_asset / "body.dna"), build_control_rig=True, import_materials=False
    )
    assert result == {"FINISHED"}
    instance = empty_character_scene.character_dna.rig_instance_list[0]
    api.build_import_control_rig.assert_called_once_with(bpy.context, instance, "RIGIFY")
    assert instance.component("body").mesh and instance.component("body").rig
    assert instance.control_rig is None
    assert bpy.context.window_manager.character_dna.evaluate_dependency_graph
