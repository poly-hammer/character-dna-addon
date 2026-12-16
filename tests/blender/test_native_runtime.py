"""Native backend integration with the real add-on and head-only fixture."""

from __future__ import annotations

import logging

from array import array
from types import SimpleNamespace

import bpy
import pytest

from character_dna.runtime import controller, engine
from character_dna.utilities import get_active_rig_instance, get_addon_preferences
from fixtures.compact_dna import STATE_BONES


@pytest.mark.parametrize("schema", [1, 2, engine.SCHEMA_VERSION])
def test_missing_runtime_warns_once_without_changing_outputs(monkeypatch, caplog, schema):
    """Unmigrated or temporarily unbound drivers must not emit evaluation exceptions."""
    data = {"schema_version": schema, "epoch": 7.0, "outputs": array("d", [0.2, 0.8])}
    original = SimpleNamespace(
        name="MissingRuntime",
        as_pointer=lambda: 123,
        get=data.get,
        is_property_overridable_library=lambda _path: True,
    )
    owner = SimpleNamespace(original=original, get=data.get)
    monkeypatch.setattr(engine, "_records", {})
    monkeypatch.setattr(engine, "_warnings", {})
    with caplog.at_level(logging.WARNING, logger=engine.__name__):
        for _ in range(3):
            assert engine.solve(owner, None) == 7.0
    assert list(data["outputs"]) == [0.2, 0.8]
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.WARNING
    assert caplog.records[0].exc_info is None
    assert ("Migrate Legacy Data" if schema < engine.SCHEMA_VERSION else "Rebuild Native Evaluation") in caplog.text


def test_runtime_still_rejects_original_output_storage(monkeypatch):
    """An actual unsafe write attempt remains an error, not an initialization warning."""
    original = SimpleNamespace(as_pointer=lambda: 123, get={}.get)
    owner = SimpleNamespace(original=original, is_evaluated=False)
    monkeypatch.setattr(engine, "_records", {123: {"carrier": original, "identity": "unsafe"}})
    monkeypatch.setattr(engine, "_errors", {})
    with pytest.raises(RuntimeError, match="evaluated carrier storage"):
        engine.solve(owner, None)
    assert "unsafe" in engine._errors


def test_removed_carrier_record_is_pruned(monkeypatch):
    """Deleting a character hierarchy outside the add-on must not break panel lookups."""
    carrier = bpy.data.objects.new("RemovedNativeCarrier", None)
    pointer = carrier.as_pointer()
    monkeypatch.setattr(engine, "_records", {pointer: {"carrier": carrier}})
    monkeypatch.setattr(engine, "_warnings", {pointer: "stale"})
    monkeypatch.setattr(engine, "_models", {("model", False): object()})
    bpy.data.objects.remove(carrier)

    instance = {"head_rig": None, "body_rig": None, "face_board": None}
    assert engine.bound_carriers(instance) == []
    assert not engine.active(instance)
    assert engine._records == {}
    assert engine._warnings == {}
    assert engine._models == {}


@pytest.mark.parametrize("problem", ["legacy", "missing_dna", "corrupt_bindings", "native_failure"])
def test_runtime_hydration_classifies_expected_states(monkeypatch, caplog, problem):
    """Migration and moved files warn; broken current bindings and native failures error."""
    data = {"schema_version": 1 if problem == "legacy" else engine.SCHEMA_VERSION, "instance_id": "test-rig"}
    carrier = SimpleNamespace(
        name="HydrationTest",
        get=data.get,
        as_pointer=lambda: 123,
        is_property_overridable_library=lambda _path: True,
    )
    monkeypatch.setattr(engine, "_records", {})
    monkeypatch.setattr(engine, "_warnings", {})
    monkeypatch.setattr(engine, "_errors", {})
    monkeypatch.setattr(engine, "capability", lambda: (True, "Available"))
    monkeypatch.setattr(engine, "carriers", lambda: [carrier])
    monkeypatch.setattr(
        engine,
        "carrier_issues",
        lambda _carrier: ["Conflicting output driver"] if problem == "corrupt_bindings" else [],
    )

    def make_record(_carrier):
        if problem == "legacy":
            pytest.fail("Legacy data must not attempt native initialization")
        if problem == "missing_dna":
            raise FileNotFoundError("head.dna")
        raise RuntimeError("Native frame plan failed")

    monkeypatch.setattr(engine, "make_record", make_record)
    with caplog.at_level(logging.WARNING):
        engine.hydrate()
        if problem in {"legacy", "missing_dna"}:
            engine.hydrate()
            assert len(caplog.records) == 1
            assert caplog.records[0].levelno == logging.WARNING
            assert caplog.records[0].exc_info is None
            assert engine._errors == {}
        else:
            assert len(caplog.records) == 1
            assert caplog.records[0].levelno == logging.ERROR
            assert caplog.records[0].exc_info is not None
            assert "test-rig" in engine._errors


def test_runtime_adoption_clears_initialization_warning(monkeypatch):
    """Successful adoption removes the temporary warning rather than leaving stale status."""
    carrier = SimpleNamespace(as_pointer=lambda: 123, animation_data=None)
    instance = SimpleNamespace(as_pointer=lambda: 456)
    monkeypatch.setattr(engine, "_records", {})
    monkeypatch.setattr(engine, "_warnings", {123: "Not initialized", 456: "Not initialized"})
    monkeypatch.setattr(engine, "capability", lambda: (True, "Available"))
    monkeypatch.setattr(engine, "carriers", lambda _instance: [carrier])
    monkeypatch.setattr(engine, "binding_issues", lambda _instance: [])
    monkeypatch.setattr(engine, "make_record", lambda _carrier, _instance: {"component": "head"})
    assert engine.adopt(instance) == 1
    assert engine._warnings == {}


def test_append_retires_only_early_local_sessions(monkeypatch):
    """A second import handler may have created a session from the source metadata."""
    instance = object()
    local = SimpleNamespace(as_pointer=lambda: 1, library=None, override_library=None)
    linked = SimpleNamespace(as_pointer=lambda: 2, library=object(), override_library=None)
    override = SimpleNamespace(as_pointer=lambda: 3, library=None, override_library=object())
    records = {1: "stale", 2: "linked", 3: "override", 4: "other character"}
    described = []
    monkeypatch.setattr(engine, "_records", records)
    monkeypatch.setattr(engine, "carriers", lambda _instance: [local, linked, override])
    monkeypatch.setattr(engine, "_describe_carrier", lambda carrier, owner: described.append((carrier, owner)))
    engine.prepare_appended_bindings(instance)
    assert records == {2: "linked", 3: "override", 4: "other character"}
    assert described == [(local, instance)]


@pytest.mark.parametrize("include_body", [False, True], ids=["head_only", "full_character"])
def test_import_uses_runtime_without_opt_in(include_body: bool) -> None:
    """An ordinary import installs the only evaluator without a preferences toggle."""
    from constants import TEST_DNA_FOLDER
    from fixtures.scene import load_dna

    load_dna(TEST_DNA_FOLDER / "ada" / "head.dna", import_lods=["lod0"], include_body=include_body)
    instance = get_active_rig_instance()
    assert engine.active(instance), controller.status()
    assert "experimental_native_riglogic" not in get_addon_preferences().bl_rna.properties
    drivers = bpy.data.collections.get(f"{instance.name}_drivers")
    assert drivers is not None
    assert drivers in bpy.data.collections[instance.name].children.values()
    assert drivers not in bpy.context.scene.collection.children.values()
    expected_components = {"head", "switches"}
    if include_body:
        expected_components.add("body")
    assert {carrier["component"] for carrier in engine.carriers(instance)} == expected_components
    for carrier in engine.carriers(instance):
        assert tuple(carrier.users_collection) == (drivers,)
    instance.face_board.pose.bones["CTRL_C_jaw"].location.y = 0.8
    instance.face_board.update_tag()
    bpy.context.view_layer.update()
    reader = instance.head_dna_reader
    index = next(
        index
        for index in range(reader.getRawControlCount())
        if reader.getRawControlName(index) == "CTRL_expressions.jawOpen"
    )
    assert engine.ui_raw_control_value(instance, index, bpy.context.view_layer.depsgraph) == pytest.approx(0.8)


@pytest.fixture
def native_head(rig_factory, tmp_path, request):
    """Full matrix/shape oracles retain the complete original scene skeleton."""
    from fixtures.rigs import RigProfile

    marker = request.node.get_closest_marker("rig_profile")
    profile = RigProfile(
        components=("head",),
        face_board=True,
        meshes="native_shape" in request.fixturenames,
        **(marker.kwargs if marker else {}),
    )
    with rig_factory.lease(profile, tmp_path) as instance:
        assert engine.active(instance), controller.status()
        yield instance


@pytest.mark.rig_profile(pose_bones=STATE_BONES)
def test_native_head_only(native_head):
    """Head-only rigs retain their driver inputs and update without a body."""
    assert native_head.body_rig is None
    head = native_head.head_rig
    native_head.face_board.pose.bones["CTRL_C_jaw"].location.y = 0.0
    native_head.face_board.update_tag()
    bpy.context.view_layer.update()
    before = head.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose.bones["FACIAL_C_Jaw"].matrix.copy()
    native_head.face_board.pose.bones["CTRL_C_jaw"].location.y = 0.8
    native_head.face_board.update_tag()
    bpy.context.view_layer.update()
    after = head.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose.bones["FACIAL_C_Jaw"].matrix.copy()
    assert before != after
    assert engine.status(native_head) == "Native"
    reader = native_head.head_dna_reader
    channel = next(
        index
        for index in range(reader.getRawControlCount())
        if reader.getRawControlName(index) == "CTRL_expressions.jawOpen"
    )
    assert native_head.head_instance.getRawControl(channel) > 0.5


def test_native_head_drives_only_the_scale_some_lod_varies(native_head):
    """On Ada's whole head every output joint has location and rotation drivers, and scale drivers exactly where some
    LOD varies its scale; a joint whose scale no LOD varies keeps its stored scale through a pose change."""
    manager, reader, rig = native_head.head_manager, native_head.head_dna_reader, native_head.head_rig
    indices = set().union(*(set(manager.getJointVariableAttributeIndices(lod)) for lod in range(reader.getLODCount())))
    plans = [
        item for item in native_head.head_bone_transform_plan if any(item[0] * 9 + axis in indices for axis in range(9))
    ]
    scaled = {item[1] for item in plans if any(item[0] * 9 + 6 + axis in indices for axis in range(3))}
    carrier = next(found for found in engine.carriers(native_head) if found["component"] == "head")
    assert [joint["name"] for joint in carrier["joints"]] == [item[1] for item in plans]
    driven = {(curve.data_path, curve.array_index) for curve in rig.animation_data.drivers}
    for item in plans:
        bone = rig.pose.bones[item[1]]
        for property_name in ("location", "rotation_euler"):
            assert all((bone.path_from_id(property_name), axis) in driven for axis in range(3)), bone.name
        assert all(((bone.path_from_id("scale"), axis) in driven) == (bone.name in scaled) for axis in range(3))
    unscaled = [item[1] for item in plans if item[1] not in scaled]
    assert scaled and unscaled
    stored = {name: tuple(rig.pose.bones[name].scale) for name in unscaled}
    native_head.face_board.pose.bones["CTRL_C_jaw"].location.y = 0.8
    native_head.face_board.update_tag()
    bpy.context.view_layer.update()
    evaluated = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
    assert {name: tuple(evaluated.pose.bones[name].scale) for name in unscaled} == stored


@pytest.mark.parametrize("layout", ["legacy_carriers", "handler"])
@pytest.mark.rig_profile(pose_bones=STATE_BONES)
def test_reconcile_legacy_runtime_reports_warning(native_head, monkeypatch, caplog, layout):
    """Opening older rigs must not escalate expected migration to an operator error."""
    if layout == "legacy_carriers":
        for carrier in engine.carriers(native_head):
            carrier["schema_version"] = 1
        engine.release_records(native_head)
    else:
        engine.discard(native_head)
        native_head.data[native_head.cache_key("head", "initialized")] = False
    monkeypatch.setattr(engine, "_warnings", {})
    monkeypatch.setattr(controller, "_status", "Runtime ready")
    monkeypatch.setattr(controller, "_warning", "")
    monkeypatch.setattr(controller, "rebuild", lambda _instance: pytest.fail("Migration must remain explicit"))
    reports = []
    operator = SimpleNamespace(report=lambda level, message: reports.append((level, message)))
    with caplog.at_level(logging.WARNING):
        assert controller.CHARACTER_DNA_OT_sync_native_runtime.execute(operator, bpy.context) == {"FINISHED"}
        initial_count = len(caplog.records)
        assert controller.CHARACTER_DNA_OT_sync_native_runtime.execute(operator, bpy.context) == {"FINISHED"}
    assert initial_count > 0
    assert len(caplog.records) == initial_count
    assert all(record.levelno == logging.WARNING and record.exc_info is None for record in caplog.records)
    assert reports == [({"WARNING"}, engine.MIGRATION_WARNING)] * 2
    assert engine.status(native_head) == engine.MIGRATION_WARNING


@pytest.mark.rig_profile(pose_bones=STATE_BONES)
def test_native_without_face_board(native_head):
    """No-face-board bindings can still consume constrained/raw joint inputs."""
    engine.discard(native_head)
    native_head.face_board = None
    native_head.evaluate()
    native_head.head_rig.pose.bones["head"].rotation_quaternion = (0.9238795, 0, 0, 0.3826834)
    native_head.head_rig.update_tag()
    bpy.context.view_layer.update()
    assert engine.active(native_head)
    assert engine.status(native_head) == "Native"


@pytest.fixture
def pro_editors():
    """The native runtime remains testable in Free-only checkouts."""
    pytest.importorskip("character_dna.editors.raw_control_editor.callbacks")


@pytest.mark.usefixtures("pro_editors")
@pytest.mark.rig_profile(pose_bones=STATE_BONES)
def test_native_raw_slider_preview(native_head):
    """A manual raw preview must survive evaluation of the native output drivers."""
    from character_dna.editors.raw_control_editor.callbacks import (
        get_raw_control_item_value,
        set_raw_control_item_value,
    )

    native_head.face_board.pose.bones["CTRL_C_jaw"].location.y = 0.0
    native_head.face_board.update_tag()
    bpy.context.view_layer.update()
    reader = native_head.head_dna_reader
    index = next(
        index
        for index in range(reader.getRawControlCount())
        if reader.getRawControlName(index) == "CTRL_expressions.jawOpen"
    )
    item = SimpleNamespace(name="CTRL_expressions.jawOpen", raw_control_index=index)
    rig = native_head.head_rig.evaluated_get(bpy.context.view_layer.depsgraph)
    before = rig.pose.bones["FACIAL_C_Jaw"].matrix.copy()
    set_raw_control_item_value(item, 0.8)
    bpy.context.view_layer.update()
    rig = native_head.head_rig.evaluated_get(bpy.context.view_layer.depsgraph)
    after = rig.pose.bones["FACIAL_C_Jaw"].matrix.copy()
    assert get_raw_control_item_value(item) == pytest.approx(0.8)
    assert before != after
    assert engine.active(native_head)
    assert engine.binding_issues(native_head) == []


@pytest.mark.usefixtures("pro_editors")
@pytest.mark.parametrize("release", ["frame", "face_board"])
@pytest.mark.rig_profile(pose_bones=STATE_BONES)
def test_native_raw_preview_returns_to_live_inputs(native_head, release):
    """Successive slider edits persist, but playback and face-board posing take over."""
    from character_dna.editors.raw_control_editor.callbacks import update_head_raw_control_list

    update_head_raw_control_list(native_head)
    item = native_head.raw_control_editor.raw_controls["CTRL_expressions.jawOpen"]
    carriers = {carrier.as_pointer() for carrier in engine.carriers(native_head)}
    for value in (0.8, 0.3, 0.6):
        item.value = value
        bpy.context.view_layer.update()
        assert item.value == pytest.approx(value)
    if release == "frame":
        record = engine._component_record(native_head, "head")
        assert record is not None
        preview = record["preview"]
        assert preview is not None
        bpy.context.scene.frame_set(bpy.context.scene.frame_current + 1)
        assert item.value == pytest.approx(0.0)
        graph = bpy.context.evaluated_depsgraph_get()
        owner = record["carrier"].evaluated_get(graph)
        outputs = array("d", owner["outputs"])
        assert preview["frame"] != graph.scene_eval.frame_current_final
        assert preview["outputs"] != outputs
        # Replay the real previous-frame payload through a direct native solve.
        # Its rejection must not depend on coverage tracing driver callbacks.
        record["preview"] = preview
        assert engine.solve(owner, graph) > 0
        assert record["preview"] is None
        assert array("d", owner["outputs"]) == outputs
        assert "preview_controls" not in record["last_context"]
    else:
        native_head.face_board.pose.bones["CTRL_C_jaw"].location.y = 0.2
        native_head.face_board.update_tag()
        bpy.context.view_layer.update()
        assert item.value == pytest.approx(0.2)
    assert {carrier.as_pointer() for carrier in engine.carriers(native_head)} == carriers
    assert engine.active(native_head)


def _head_matrices(instance):
    rig = instance.head_rig.evaluated_get(bpy.context.view_layer.depsgraph)
    return [value for bone in rig.pose.bones for row in bone.matrix for value in row]


@pytest.mark.usefixtures("pro_editors")
@pytest.mark.parametrize("control", ["jawOpen", "jawOpenExtreme"])
def test_native_raw_activate_on_click_matches_authoring(native_head, control):
    """Selection, prerequisite chains and the neutral row match the authoring pose."""
    from character_dna.editors.raw_control_editor.callbacks import update_head_raw_control_list

    update_head_raw_control_list(native_head)
    editor = native_head.raw_control_editor
    editor.activate_on_click = True
    index = editor.raw_controls.find(f"CTRL_expressions.{control}")
    editor.raw_controls_active_index = index
    bpy.context.view_layer.update()
    assert engine.binding_issues(native_head) == []
    assert editor.raw_controls[index].value == pytest.approx(1.0)
    native_pose = _head_matrices(native_head)
    editor.activate_on_click = False
    editor.raw_controls_active_index = 0
    bpy.context.view_layer.update()
    assert editor.raw_controls[index].value == pytest.approx(1.0)
    editor.activate_on_click = True
    editor.raw_controls_active_index = 0
    bpy.context.view_layer.update()
    assert editor.raw_controls[index].value == pytest.approx(0.0)
    with controller.authoring_operation(native_head):
        editor.raw_controls_active_index = index
        bpy.context.view_layer.update()
        assert native_pose == pytest.approx(_head_matrices(native_head), abs=1e-5)


@pytest.fixture
def native_shape(native_head, request):
    """Use a real DNA shape channel with a small deterministic vertex displacement."""
    from character_dna.utilities import remove_instance_prefix

    pytest.importorskip("character_dna.editors.shape_key_editor.callbacks")
    engine.discard(native_head)
    mesh = native_head.head_mesh
    if mesh.data.shape_keys is None:
        mesh.shape_key_add(name="Basis")
    channel = getattr(request, "param", "brow_down_L")
    name = f"{remove_instance_prefix(mesh.name, native_head.name)}__{channel}"
    block = mesh.shape_key_add(name=name, from_mix=False)
    block.data[0].co.x += 0.025
    native_head.data.clear()
    native_head.initialize()
    bpy.ops.character_dna.sync_native_runtime()
    bpy.context.view_layer.update()
    assert engine.active(native_head), controller.status()
    return native_head, name


@pytest.mark.parametrize("evaluate_shapes", [True, False])
def test_native_shape_slider_matches_authoring(native_shape, evaluate_shapes):
    """Shape sliders deform the evaluated mesh and do not change the raw-control pose."""
    instance, name = native_shape
    instance.evaluate_shape_keys = evaluate_shapes
    bpy.context.view_layer.update()
    item = instance.shape_key_editor.shape_key_list[name]
    before = _head_matrices(instance)
    for value in (0.8, 0.25):
        item.value = value
        bpy.context.view_layer.update()
        assert item.value == pytest.approx(value)
        assert _head_matrices(instance) == pytest.approx(before, abs=1e-5)
        assert engine.binding_issues(instance) == []
    native_vertices = [
        value
        for vertex in instance.head_mesh.evaluated_get(bpy.context.view_layer.depsgraph).data.vertices
        for value in vertex.co
    ]
    with controller.authoring_operation(instance):
        item.value = 0.25
        bpy.context.view_layer.update()
        authored_vertices = [
            value
            for vertex in instance.head_mesh.evaluated_get(bpy.context.view_layer.depsgraph).data.vertices
            for value in vertex.co
        ]
        assert native_vertices == pytest.approx(authored_vertices, abs=1e-5)


@pytest.mark.parametrize("native_shape", ["brow_down_L", "head_turnUp_U"], indirect=True)
def test_native_shape_activate_on_click_matches_authoring(native_shape):
    """Selecting a shape matches the pose used during explicit authoring."""
    instance, name = native_shape
    editor = instance.shape_key_editor
    index = editor.shape_key_list.find(name)
    editor.activate_on_click = True
    editor.shape_key_list_active_index = index
    bpy.context.view_layer.update()
    assert engine.binding_issues(instance) == []
    native_value = editor.shape_key_list[index].value
    assert native_value > 0.5
    native_pose = _head_matrices(instance)
    with controller.authoring_operation(instance):
        editor.shape_key_list_active_index = index
        bpy.context.view_layer.update()
        assert editor.shape_key_list[index].value == pytest.approx(native_value, abs=1e-5)
        assert native_pose == pytest.approx(_head_matrices(instance), abs=1e-5)


@pytest.mark.usefixtures("pro_editors")
def test_native_previews_are_instance_local(native_head):
    """A preview on the selected character cannot overwrite another native rig."""
    from character_dna.editors.raw_control_editor.callbacks import update_head_raw_control_list
    from constants import TEST_DNA_FOLDER

    name = native_head.name
    assert bpy.ops.character_dna.import_dna(
        filepath=str(TEST_DNA_FOLDER / "default" / "head.dna"),
        import_mesh=False,
        import_bones=True,
        import_shape_keys=False,
        import_vertex_groups=True,
        import_materials=False,
        import_face_board=True,
        include_body=False,
        **{f"import_lod{index}": index == 0 for index in range(8)},
    ) == {"FINISHED"}
    bpy.ops.character_dna.sync_native_runtime()
    properties = bpy.context.scene.character_dna
    instances = properties.rig_instance_list
    original = instances[name]
    duplicate = next(instance for instance in instances if instance.name != name)
    assert engine.active(original) and engine.active(duplicate), controller.status()
    assert engine.instance_id(original) != engine.instance_id(duplicate)
    for instance, value in ((original, 0.75), (duplicate, 0.25)):
        properties.rig_instance_list_active_index = instances.find(instance.name)
        update_head_raw_control_list(instance)
        instance.raw_control_editor.raw_controls["CTRL_expressions.jawOpen"].value = value
        bpy.context.view_layer.update()
    for instance, value in ((original, 0.75), (duplicate, 0.25)):
        properties.rig_instance_list_active_index = instances.find(instance.name)
        assert instance.raw_control_editor.raw_controls["CTRL_expressions.jawOpen"].value == pytest.approx(value)


def test_native_operator_has_undo():
    """Native scene mutations participate in Blender's operator undo stack."""
    assert "UNDO" in controller.CHARACTER_DNA_OT_sync_native_runtime.bl_options


def test_install_reuses_the_model_already_checked_for_each_component(native_head, monkeypatch):
    engine.discard(native_head)
    original = engine._model
    calls = []

    def load(path, body):
        calls.append((path, body))
        return original(path, body)

    monkeypatch.setattr(engine, "_model", load)
    engine.install(native_head)
    assert len(calls) == 1
    assert engine.active(native_head)


def test_install_rolls_back_if_dna_changes_after_model_preparation(native_head, monkeypatch):
    engine.discard(native_head)
    original = engine.install_targets

    def install(carrier, targets):
        original(carrier, targets)
        monkeypatch.setattr(engine, "_file_signature", lambda _path: (-1,))

    monkeypatch.setattr(engine, "install_targets", install)
    with pytest.raises(RuntimeError, match="DNA changed while installing"):
        engine.install(native_head)
    assert not engine.carriers(native_head)
    assert not engine.active(native_head)


@pytest.mark.rig_profile(pose_bones=STATE_BONES)
def test_native_raw_input_sampling_preserves_authored_expressions(native_head):
    """Sampling neck quaternions must not erase a tool's manually set expression."""
    from character_dna.runtime.authoring import raw_inputs

    with controller.authoring_operation(native_head):
        reader = native_head.head_dna_reader
        index = next(
            index
            for index in range(reader.getRawControlCount())
            if reader.getRawControlName(index) == "CTRL_expressions.jawOpen"
        )
        native_head.head_instance.setRawControl(index, 0.65)
        raw_inputs(native_head, "head", {"head": {"z": 0.2, "w": 0.98}})
        assert native_head.head_instance.getRawControl(index) == pytest.approx(0.65)
        raw_index = next(
            index for index, name, axis in native_head.head_raw_quat_plan if name == "head" and axis == "z"
        )
        assert native_head.head_instance.getRawControl(raw_index) == pytest.approx(0.2)
        native_head.destroy_references()
        assert native_head.cache_key("head", "runtime_plan") not in native_head.data


@pytest.mark.rig_profile(pose_bones=STATE_BONES)
def test_native_auto_evaluate_off_releases_channels(native_head):
    """Manual posing remains possible after disabling automatic rig evaluation."""
    native_head.auto_evaluate = False
    bpy.ops.character_dna.sync_native_runtime()
    assert not engine.active(native_head)
    bone = native_head.head_rig.pose.bones["FACIAL_C_Jaw"]
    bone.location.x = 0.125
    bpy.context.view_layer.update()
    assert bone.location.x == pytest.approx(0.125)


@pytest.mark.rig_profile(pose_bones=STATE_BONES)
def test_native_frame_rejects_invalid_buffers(native_head):
    """Frame validation cannot mutate published output or solver state on bad buffers."""
    from character_dna.runtime.frame import buffers, capture

    record = next(record for record in engine._records.values() if record["component"] == "head")
    native = engine._module
    context = buffers(record)
    capture(record, context, bpy.context.evaluated_depsgraph_get())
    session = native.create_session(record["model"])
    sdk = array("d", [19.0]) * sum(record["info"]["output_counts"])
    local = array("d", [23.0]) * (record["joint_count"] * 9)
    arguments = [
        session,
        record["frame_plan"],
        context["poses"],
        context["bases"],
        context["face"],
        context["spatial"],
        sdk,
        local,
        0,
        True,
        False,
    ]
    invalid_values = [
        (2, array("d", context["poses"])),
        (3, array("f")),
        (6, memoryview(sdk).toreadonly()),
        (7, memoryview(local)[::2]),
        (8, -1),
        (8, record["info"]["lod_count"]),
    ]
    nonfinite = array("f", context["poses"])
    nonfinite[0] = float("nan")
    invalid_values.append((2, nonfinite))
    for index, value in invalid_values:
        request = list(arguments)
        request[index] = value
        with pytest.raises((ValueError, BufferError)):
            native.evaluate_frame(*request)
        assert all(value == 19.0 for value in sdk)
        assert all(value == 23.0 for value in local)
        assert native.session_statistics(session)["solves"] == 0
    native.evaluate_frame(*arguments)
    first = (sdk.tobytes(), local.tobytes())
    native.evaluate_frame(*arguments)
    assert first == (sdk.tobytes(), local.tobytes())
    assert native.session_statistics(session) == {"solves": 1, "cache_hits": 1}


@pytest.mark.rig_profile(pose_bones=STATE_BONES)
def test_excluded_character_does_not_solve(native_head):
    """Scene references must not run native evaluation for an excluded character."""
    scene = bpy.context.scene
    layer = bpy.context.view_layer.layer_collection.children[native_head.name]
    original_frame = scene.frame_current
    scene.frame_set(1)
    layer.exclude = True
    bpy.context.view_layer.update()
    calls = {key: record["calls"] for key, record in engine._records.items()}
    try:
        for frame in (2, 3):
            scene.frame_set(frame)
        assert calls == {key: record["calls"] for key, record in engine._records.items()}
        layer.exclude = False
        scene.frame_set(4)
        assert any(record["calls"] > calls[key] for key, record in engine._records.items())
    finally:
        layer.exclude = False
        scene.frame_set(original_frame)


@pytest.mark.rig_profile(pose_bones=STATE_BONES)
def test_native_frame_plan_rejects_invalid_indices(native_head):
    """Reject out-of-range controls and cyclic eye chains before publishing a plan."""
    record = next(record for record in engine._records.values() if record["component"] == "head")
    native = engine._module
    session = native.create_session(record["model"])
    rest = array("f", [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    args = [session, array("f"), rest, array("i", [-1]), array("i"), array("i"), array("i"), array("i"), 0, False]
    for index, value in (
        (5, array("i", [0, 999, 0])),
        (6, array("i", [0, 0, -1, 0])),
        (4, array("i", [99999, -1, 0, -1])),
        (7, array("i", [99999, 0, 0, 1])),
    ):
        request = list(args)
        request[index] = value
        with pytest.raises(ValueError):
            native.create_frame_plan(*request)


def test_native_eye_cache_includes_spatial_inputs(native_head):
    """Skip repeated native eye solves, but invalidate when only the aim target moves."""
    from character_dna.runtime.frame import buffers, capture

    record = next(record for record in engine._records.values() if record["component"] == "head")
    native = engine._module
    native_head.face_board.pose.bones["CTRL_lookAtSwitch"].location.y = 1.0
    native_head.face_board.update_tag()
    bpy.context.view_layer.update()
    context = buffers(record)
    assert capture(record, context, bpy.context.evaluated_depsgraph_get())
    session = native.create_session(record["model"])
    sdk = array("d", [0.0]) * sum(record["info"]["output_counts"])
    local = array("d", [0.0]) * (record["joint_count"] * 9)
    args = [
        session,
        record["frame_plan"],
        context["poses"],
        context["bases"],
        context["face"],
        context["spatial"],
        sdk,
        local,
        0,
        True,
        True,
    ]
    native.evaluate_frame(*args)
    before = native.session_statistics(session)
    saved = sdk.tobytes()
    sdk[:] = array("d", [999.0]) * len(sdk)
    native.evaluate_frame(*args)
    assert sdk.tobytes() == saved
    assert native.session_statistics(session)["solves"] == before["solves"]
    assert native.session_statistics(session)["cache_hits"] == before["cache_hits"] + 1
    context["spatial"][32] += 0.005
    native.evaluate_frame(*args)
    assert native.session_statistics(session)["solves"] > before["solves"]


@pytest.mark.rig_profile(pose_bones=STATE_BONES)
def test_native_preview_preserves_disabled_output_ranges(native_head):
    """A different real SDK preview must not overwrite disabled output categories."""
    instance = native_head
    for setting in ("evaluate_bones", "evaluate_shape_keys", "evaluate_texture_masks"):
        setattr(instance, setting, False)
    engine.sync_settings(instance)
    bpy.context.view_layer.update()
    record = engine._component_record(instance, "head")
    assert record is not None
    graph = bpy.context.evaluated_depsgraph_get()
    owner = record["carrier"].evaluated_get(graph)
    assert engine.solve(owner, graph) > 0
    before = array("d", owner["outputs"])

    reader = instance.head_dna_reader
    jaw = next(
        index
        for index in range(reader.getRawControlCount())
        if reader.getRawControlName(index) == "CTRL_expressions.jawOpen"
    )
    state = instance.head_instance
    state.setRawControl(jaw, 0.7)
    instance.head_manager.calculate(state)
    assert engine.preview_controls(instance, state)
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    owner = record["carrier"].evaluated_get(graph)
    # Invoke the real native path directly as well as through Blender's driver
    # callbacks, so thread scheduling cannot hide these branches from coverage.
    assert engine.solve(owner, graph) > 0
    assert record["preview"] is not None
    assert record["preview"]["outputs"] != before
    assert array("d", owner["outputs"]) == before
    assert record["last_context"]["preview_controls"] is record["preview"]


@pytest.mark.rig_profile(pose_bones=STATE_BONES)
def test_native_disabled_evaluation_preserves_published_buffer(native_head):
    """Disabling evaluation stops publication without erasing the graph's last pose."""
    native_head.face_board.pose.bones["CTRL_C_jaw"].location.y = 0.4
    native_head.face_board.update_tag()
    bpy.context.view_layer.update()
    record = engine._component_record(native_head, "head")
    assert record is not None
    graph = bpy.context.evaluated_depsgraph_get()
    owner = record["carrier"].evaluated_get(graph)
    assert engine.solve(owner, graph) > 0
    before = array("d", owner["outputs"])
    calls = record["calls"]

    native_head.auto_evaluate = False
    engine.sync_settings(native_head)
    assert engine.solve(owner, graph) == 0.0
    assert record["calls"] == calls
    assert array("d", owner["outputs"]) == before
