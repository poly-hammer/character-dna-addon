"""Cheap additional transition contracts; not a replacement for real binding tests."""

import json

from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

from character_dna.editors.converter.scene import merge as scene_merge
from character_dna.editors.converter.surface import session as surface_session
from character_dna.editors.shared import rig_pose
from character_dna.editors.shared.editor import Editor
from character_dna.runtime import controller


class Instance(dict):
    name = "ContractRig"
    editor_component = "body"
    auto_evaluate_body = True


class ContractEditor(SimpleNamespace):
    enter = Editor.enter
    _restore_after_edit = Editor._restore_after_edit
    _resume_entry_pose = Editor._resume_entry_pose


@pytest.mark.parametrize("failure_stage", ["enter", "tracking", "overlay"])
@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_failed_entry_contract(monkeypatch, failure_stage, merged, cleanup_fails):
    """Keep the actual base lifecycle; fake only collaborators with separate integration coverage."""
    instance = Instance()
    events = []
    wm_properties = SimpleNamespace(evaluate_dependency_graph=False)

    def fail(stage):
        events.append(stage)
        if stage == failure_stage:
            wm_properties.evaluate_dependency_graph = True
            raise RuntimeError("original failure")

    def abort():
        events.append("abort")
        if cleanup_fails:
            raise ValueError("cleanup failure")

    suspend = create_autospec(controller.suspend, return_value=True)
    resume = create_autospec(controller.resume)
    begin = create_autospec(surface_session.begin)
    finish = create_autospec(surface_session.finish)
    monkeypatch.setattr(controller, "suspend", suspend)
    monkeypatch.setattr(controller, "resume", resume)
    monkeypatch.setattr(surface_session, "begin", begin)
    monkeypatch.setattr(surface_session, "finish", finish)
    pose = {
        "evaluate_graph": wm_properties.evaluate_dependency_graph,
        "auto_evaluate_body": instance.auto_evaluate_body,
    }
    capture = create_autospec(rig_pose.capture, return_value=json.dumps(pose))
    restore_controls = create_autospec(rig_pose.restore_controls)
    monkeypatch.setattr(rig_pose, "capture", capture)
    monkeypatch.setattr(
        rig_pose,
        "restore_scene_inputs",
        lambda rig, saved: setattr(rig, "auto_evaluate_body", saved["auto_evaluate_body"]),
    )
    monkeypatch.setattr(rig_pose, "restore_controls", restore_controls)
    monkeypatch.setattr(scene_merge, "sync_visibility", create_autospec(scene_merge.sync_visibility))
    monkeypatch.setattr(
        scene_merge, "surfaces", create_autospec(scene_merge.surfaces, return_value={0: object()} if merged else {})
    )
    monkeypatch.setattr(Editor, "active_editor", lambda _instance: None)
    component = SimpleNamespace(
        set_auto_evaluate=lambda inst, value: setattr(inst, "auto_evaluate_body", value),
        ensure_initialized=lambda _inst: events.append("initialize"),
    )
    editor = ContractEditor(
        instance=instance,
        wm_properties=wm_properties,
        is_editing=False,
        editor_id="contract",
        component=component,
        preserve_runtime_bindings=True,
        edits_surfaces=True,
        _capture_scene_context=lambda _context: {"selection": "original"},
        _store_scene_context=lambda _context: events.append("capture"),
        _take_scene_context=lambda: {"selection": "original"},
        _restore_scene_context=lambda _context: events.append("restore"),
        surface_selection=lambda: None,
        _enter=lambda _context: fail("enter"),
        _abort_enter=abort,
        _tracking_init_kwargs=lambda _context: {},
        tracking=SimpleNamespace(initialize=lambda **_kwargs: fail("tracking")),
        overlay=SimpleNamespace(register=lambda: fail("overlay")),
    )
    context = object()
    with pytest.raises(RuntimeError, match="original failure"):
        editor.enter(context)
    assert not editor.is_editing
    assert instance.auto_evaluate_body
    assert "native_editor_resume" not in instance
    assert rig_pose.SESSION_KEY not in instance
    assert not wm_properties.evaluate_dependency_graph
    assert events.count("abort") == 1
    assert events.count("restore") == 1
    capture.assert_called_once_with(instance, False)
    restore_controls.assert_called_once_with(instance, pose)
    suspend.assert_called_once_with(instance, preserve_bindings=True)
    resume.assert_called_once_with(instance, True)
    if merged:
        begin.assert_called_once_with(instance, selection=None)
        finish.assert_called_once_with(instance, commit=False)
    else:
        begin.assert_not_called()
        finish.assert_not_called()
