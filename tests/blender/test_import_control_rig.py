"""Character DNA can offer a rig build without importing a rig framework itself."""

from types import SimpleNamespace
from unittest.mock import Mock

import bpy
import pytest

from character_dna import control_rig_integration, operators
from character_dna.dna_io import document
from character_dna.dna_io.importer import DNAImporter
from character_dna.runtime import engine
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


def test_new_instance_name_avoids_existing_rigs_before_import(empty_character_scene, compact_dna):
    options = {
        "filepath": str(compact_dna / "body.dna"),
        "import_face_board": False,
        "import_materials": False,
    }
    rigs = empty_character_scene.character_dna.rig_instance_list
    assert bpy.ops.character_dna.import_dna(**options) == {"FINISHED"}
    name = rigs[0].name
    body = rigs[0].body_rig
    control = bpy.data.objects.new("Existing controls", bpy.data.armatures.new("Existing controls"))
    empty_character_scene.collection.objects.link(control)
    rigs[0].control_rig = control
    for suffix in ("_001", "_002"):
        assert bpy.ops.character_dna.import_dna(**options, new_instance_name=name) == {"FINISHED"}
        assert rigs[-1].name == name + suffix
        assert rigs[-1].body_rig != body and rigs[-1].control_rig is None
        assert rigs[0].body_rig == body and rigs[0].control_rig == control
    assert len({rig.body_rig for rig in rigs}) == 3


def test_duplicate_prompt_carries_file_browser_settings():
    settings = {"filepath": "head.dna", "include_body": False, "import_lod3": True, "import_materials": False}
    properties = SimpleNamespace(
        bl_rna=SimpleNamespace(properties=[SimpleNamespace(identifier=k) for k in (*settings, "control_rig_type")]),
        is_property_set=settings.__contains__,
    )
    operator = SimpleNamespace(properties=properties, **settings)
    menu = Mock()
    replace, create = SimpleNamespace(), SimpleNamespace()
    menu.layout.operator.side_effect = [replace, create]
    context = Mock()
    operators.ImportCharacterDna._prompt_duplicate(operator, context, "Ada")
    draw = context.window_manager.popup_menu.call_args.args[0]
    draw(menu, context)
    assert menu.layout.operator_context == "EXEC_DEFAULT"
    assert vars(replace) == {**settings, "replace_instance": "Ada"}
    assert vars(create) == {**settings, "new_instance_name": "Ada"}


@pytest.mark.parametrize("include_body", [False, True])
def test_confirmed_head_reimport_keeps_animation_and_bindings(
    empty_character_scene, compact_dna, tmp_path, monkeypatch, include_body
):
    options = {"import_face_board": False, "import_materials": False}
    assert bpy.ops.character_dna.import_dna(filepath=str(compact_dna / "head.dna"), **options) == {"FINISHED"}
    instances = empty_character_scene.character_dna.rig_instance_list
    instance = instances[0]
    head, body = instance.head_rig, instance.body_rig
    old_head, old_body = instance.head_mesh.session_uid, instance.body_mesh.session_uid
    control = bpy.data.objects.new("Existing controls", bpy.data.armatures.new("Existing controls"))
    empty_character_scene.collection.objects.link(control)
    instance.control_rig = control
    control.keyframe_insert(data_path="location", frame=1)
    action = control.animation_data.action
    bone = body.pose.bones[0].name
    constraint = body.pose.bones[bone].constraints.new("COPY_TRANSFORMS")
    constraint.target = control
    constraint_name = constraint.name
    api = Mock()
    monkeypatch.setattr(control_rig_integration, "get_api", lambda _: api)
    for filename in ("head.dna", "body.dna", "ExportManifest.json"):
        (tmp_path / filename).write_bytes((compact_dna / filename).read_bytes())
    assert bpy.ops.character_dna.import_dna(
        filepath=str(tmp_path / "head.dna"),
        replace_instance=instance.name,
        include_body=include_body,
        build_control_rig=True,
        **options,
    ) == {"FINISHED"}
    assert len(instances) == 1
    assert instance.head_rig == head and instance.body_rig == body
    assert instance.head_mesh.session_uid != old_head
    assert (instance.body_mesh.session_uid != old_body) == include_body
    assert instance.control_rig == control and control.animation_data.action == action
    assert body.pose.bones[bone].constraints[constraint_name].target == control
    assert not engine.errors()
    assert engine.active(instance) and len(engine.carriers(instance)) == len(engine.carriers())
    api.build_import_control_rig.assert_not_called()


def test_stale_replace_choice_cannot_target_a_different_rig(empty_character_scene, compact_dna):
    options = {"filepath": str(compact_dna / "body.dna"), "import_face_board": False, "import_materials": False}
    assert bpy.ops.character_dna.import_dna(**options) == {"FINISHED"}
    instances = empty_character_scene.character_dna.rig_instance_list
    original = instances[0].body_rig
    with pytest.raises(RuntimeError, match="no longer matches"):
        bpy.ops.character_dna.import_dna(replace_instance="Another character", **options)
    assert len(instances) == 1 and instances[0].body_rig == original


def test_reimport_releases_native_drivers_before_removing_the_rig(empty_character_scene, compact_dna, monkeypatch):
    options = {"filepath": str(compact_dna / "head.dna"), "import_face_board": False, "import_materials": False}
    assert bpy.ops.character_dna.import_dna(**options) == {"FINISHED"}
    instance = empty_character_scene.character_dna.rig_instance_list[0]
    original = instance.body_rig
    assert engine.active(instance) and engine.carriers(instance)
    create_rig = DNAImporter.create_rig_object

    def check_release(importer):
        if importer._component_type == "body":
            assert instance.body_rig == original
            assert not engine.carriers(instance)
        return create_rig(importer)

    monkeypatch.setattr(DNAImporter, "create_rig_object", check_release)
    assert bpy.ops.character_dna.import_dna(**options) == {"FINISHED"}
    assert engine.active(instance) and not engine.errors()
    assert len(engine.carriers(instance)) == len(engine.carriers())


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
