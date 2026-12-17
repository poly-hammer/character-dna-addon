"""Explicit DNA packing. The blend owns immutable bytes, the SDK gets private files."""

from __future__ import annotations

import logging
import tempfile

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bpy

from ..constants import ToolInfo
from ..utilities.reference import PACKED_DNA_KEY, PACKED_DNA_ORIGINAL as _ORIGINAL, PACKED_DNA_SCHEMA, packed_digest
from . import document


logger = logging.getLogger(__name__)
_MARKER = "character_dna_resource"
_PATHS = ("head_dna_file_path", "body_dna_file_path", "combined_dna_path", "combined_dna_id")


@dataclass
class _Copy:
    """Never retain an RNA wrapper across an undo or a file load."""

    block_uid: int
    digest: str
    path: Path
    parts: dict[str, Path]
    document_id: str = ""


# Separate working files per writable owner even when two characters share the same Text.
_copies: dict[int, _Copy] = {}
_directory: tempfile.TemporaryDirectory | None = None


def _owner(instance: Any, kind: str) -> Any:
    return getattr(instance, f"{kind}_rig", None) or getattr(instance, f"{kind}_mesh", None)


def is_packed(instance: Any, kind: str) -> bool:
    """Cheap panel query. Never read a binary payload while drawing."""
    owner = _owner(instance, kind)
    return bool(hasattr(owner, "get") and (PACKED_DNA_KEY in owner or owner.get(_ORIGINAL)))


def original_path(instance: Any, kind: str) -> str:
    """Original location of the packed file, independent of the SDK cache."""
    owner = _owner(instance, kind)
    path = owner.get(_ORIGINAL, "") if hasattr(owner, "get") else ""
    return path if isinstance(path, str) else ""


def _instances() -> Iterator[Any]:
    for scene in bpy.data.scenes:
        if not scene.library:
            yield from getattr(getattr(scene, ToolInfo.NAME, None), "rig_instance_list", ())


def _local_instances() -> Iterator[Any]:
    from ..runtime import controller
    from ..ui.callbacks import is_reference_readonly

    for instance in _instances():
        if is_reference_readonly(instance) or any(
            obj and (obj.library or obj.override_library or not obj.is_editable)
            for obj in (_owner(instance, kind) for kind in document.PARTITIONS)
        ):
            continue
        if controller.is_suspended(instance):
            raise RuntimeError(f"{instance.name}: finish editing before packing or unpacking DNA.")
        yield instance


def _payload(block: Any) -> bytes:
    data = block.get("payload")
    if (
        not isinstance(data, bytes)
        or len(data) != block.get("size")
        or document.fingerprint(data) != block.get("sha256")
    ):
        raise ValueError(f"{block.name}: packed DNA failed checksum verification.")
    return data


def _block(owner: Any, kind: str) -> Any:
    if not packed_digest(owner, kind):
        raise ValueError(f"{owner.name}: missing packed {kind} DNA. Restore a working copy of the blend file.")
    return owner[PACKED_DNA_KEY]


def _intern(kind: str, data: bytes, created: list) -> Any:
    """Never overwrite an IDProperty byte string. Blender truncates it at the first NUL."""
    digest = document.fingerprint(data)
    for block in bpy.data.texts:
        if (
            not block.library
            and block.get(_MARKER)
            and block.get("schema_version") == PACKED_DNA_SCHEMA
            and block.get("kind") == kind
            and block.get("sha256") == digest
        ):
            _payload(block)
            return block
    block = bpy.data.texts.new(f".CharacterDNA.{kind}.{digest[:24]}")
    created.append(block)
    block.use_fake_user = False
    block.use_module = False
    block[_MARKER] = True
    block["schema_version"] = PACKED_DNA_SCHEMA
    block["kind"] = kind
    block["size"] = len(data)
    block["sha256"] = digest
    block["payload"] = data
    _payload(block)
    return block


def _remove_unused(blocks: Iterable[Any]) -> None:
    for block in set(blocks):
        if block and not block.library and not block.users and block.get(_MARKER):
            bpy.data.texts.remove(block)


def _materialize(block: Any) -> _Copy:
    global _directory
    data = _payload(block)
    if _directory is None:
        _directory = tempfile.TemporaryDirectory(prefix="character-dna-packed-", ignore_cleanup_errors=True)
    # Never interpret stored names, original locations or digests as extraction paths.
    folder = Path(tempfile.mkdtemp(dir=_directory.name))
    kind = block["kind"]
    path = folder / f"{kind}.dna"
    path.write_bytes(data)
    copy = _Copy(block.session_uid, block["sha256"], path, {kind: path})
    if kind == "combined":
        manifest, copy.parts = document.materialize(path, directory=folder / "rig")
        copy.document_id = manifest["id"]
    return copy


def _working_copy(owners: list, block: Any) -> _Copy:
    for owner in owners:
        copy = _copies.get(owner.session_uid)
        if (
            copy
            and copy.block_uid == block.session_uid
            and copy.digest == block["sha256"]
            and copy.path.is_file()
            and all(path.is_file() for path in copy.parts.values())
        ):
            break
    else:
        copy = _materialize(block)
    for owner in owners:
        _copies[owner.session_uid] = copy
    return copy


def resolve_carrier_path(owner: Any, kind: str, fallback: str) -> str:
    """Cover native library loads that have a carrier and rig but no local scene instance."""
    if PACKED_DNA_KEY not in owner and not owner.get(_ORIGINAL):
        return fallback
    block = _block(owner, kind)
    return str(_working_copy([owner], block).parts[kind])


def _resources(instance: Any) -> Iterator[tuple[str, list]]:
    """Yield a single authoritative file for merged documents and one per ordinary component."""
    owners = {kind: _owner(instance, kind) for kind in document.PARTITIONS}
    blocks = {kind: _block(owner, kind) for kind, owner in owners.items() if is_packed(instance, kind)}
    if instance.get("combined_dna_path") or any(block["kind"] == "combined" for block in blocks.values()):
        if blocks and (
            len(set(blocks.values())) != 1
            or any(block["kind"] != "combined" for block in blocks.values())
            or any(owner and kind not in blocks for kind, owner in owners.items())
        ):
            raise ValueError(f"{instance.name}: inconsistent packed combined DNA references.")
        if any(owners.values()):
            yield "combined", [owner for owner in owners.values() if owner]
    else:
        for kind, owner in owners.items():
            if owner:
                yield kind, [owner]


def _bind_copy(instance: Any, copy: _Copy) -> None:
    for kind, path in copy.parts.items():
        instance[f"{kind}_dna_file_path"] = str(path)
    if copy.document_id:
        instance["combined_dna_path"] = str(copy.path)
        instance["combined_dna_id"] = copy.document_id


def restore_instance(instance: Any) -> bool:
    """Resolve all packed sources before making any of them available to the SDK."""
    if not any(is_packed(instance, kind) for kind in document.PARTITIONS):
        return False
    copies = [
        _working_copy(owners, owners[0][PACKED_DNA_KEY])
        for _kind, owners in _resources(instance)
        if PACKED_DNA_KEY in owners[0]
    ]
    for copy in copies:
        _bind_copy(instance, copy)
    return True


def restore_scene(*, undo: bool = False) -> None:
    """Recover paths during existing startup/undo processing, before native adoption."""
    for instance in _instances():
        try:
            if undo:
                # Blender restores the ID pointers, but cached SDK readers survive global undo.
                # Retire a reader only when the corresponding packed revision changed.
                for kind in document.PARTITIONS:
                    owner = _owner(instance, kind)
                    if not owner:
                        continue
                    old = _copies.get(owner.session_uid)
                    block = owner.get(PACKED_DNA_KEY)
                    if old and block is None:
                        _copies.pop(owner.session_uid, None)
                    previous_uid = old.block_uid if old else None
                    if previous_uid != getattr(block, "session_uid", None) and getattr(instance, f"{kind}_initialized"):
                        getattr(instance, f"destroy_{kind}")()
            restore_instance(instance)
        except (OSError, RuntimeError, ValueError) as error:
            # Never authorize an arbitrary stale path when an embedded resource failed.
            for kind in document.PARTITIONS:
                if is_packed(instance, kind):
                    instance[f"{kind}_dna_file_path"] = ""
            if instance.get("combined_dna_path"):
                instance["combined_dna_path"] = ""
            logger.error("Could not recover packed DNA for %s: %s", instance.name, error)


def clear() -> None:
    """Release only temporary directories created by this module."""
    global _directory
    _copies.clear()
    if _directory is not None:
        root = Path(_directory.name)
        document.release_materialized(root)
        _directory.cleanup()
        _directory = None


def is_working_path(path: Path) -> bool:
    """Return whether this is an SDK copy owned by the current packing session."""
    return _directory is not None and path.resolve().is_relative_to(Path(_directory.name))


def validate_working_path(path: Path) -> None:
    """Do not commit against a detached or externally modified SDK copy."""
    if not is_working_path(path):
        return
    resolved = path.resolve()
    copy = next((item for item in _copies.values() if item.path == resolved), None)
    if copy is None or document.fingerprint(resolved.read_bytes()) != copy.digest:
        raise ValueError("The packed DNA working file changed. Reload the character before editing.")


def publish_path(path: Path) -> None:
    """Commit a single completed editor write."""
    publish_paths([path])


def publish_paths(paths: Iterable[Path]) -> None:
    """Replace embedded snapshots together after a successful edit or backup restore."""
    managed = {Path(path).resolve() for path in paths if is_working_path(Path(path))}
    if not managed:
        return
    created = []
    changes = {}
    try:
        for instance in _instances():
            for kind, owners in _resources(instance):
                copy = _copies.get(owners[0].session_uid)
                if not copy or copy.path not in managed or not owners[0].get(PACKED_DNA_KEY):
                    continue
                if instance.get("reference_mode") in {"LINK", "EDITABLE_LINK"} or any(
                    owner.library or owner.override_library for owner in owners
                ):
                    raise ValueError("Linked DNA is read-only. Edit the source file or append the character.")
                block = _intern(kind, copy.path.read_bytes(), created)
                for owner in owners:
                    changes[owner] = (owner[PACKED_DNA_KEY], block, copy)
        if managed.difference(copy.path for _, _, copy in changes.values()):
            raise ValueError("Packed DNA is disconnected. Reopen the character before saving edits.")
        for owner, (_, block, _) in changes.items():
            owner[PACKED_DNA_KEY] = block
    except Exception:
        for owner, (previous, _, _) in changes.items():
            owner[PACKED_DNA_KEY] = previous
        _remove_unused(created)
        raise
    for _, block, copy in changes.values():
        copy.block_uid = block.session_uid
        copy.digest = block["sha256"]
    _remove_unused(previous for previous, _, _ in changes.values())


def _unlink(owner: Any) -> None:
    for key in (PACKED_DNA_KEY, _ORIGINAL):
        if key in owner:
            del owner[key]
    _copies.pop(owner.session_uid, None)


@contextmanager
def external_conversion(instance: Any):
    """Detach packed inputs for a merge/split, restoring ownership if the conversion fails."""
    previous = {
        owner: (owner[PACKED_DNA_KEY], owner[_ORIGINAL], _copies.get(owner.session_uid))
        for kind in document.PARTITIONS
        if (owner := _owner(instance, kind)) and owner.get(PACKED_DNA_KEY)
    }
    if any(owner.library or owner.override_library for owner in previous):
        raise ValueError("Linked DNA is read-only. Edit the source file or append the character.")
    try:
        for owner in previous:
            _unlink(owner)
        yield
    except Exception:
        for owner, (block, original, copy) in previous.items():
            owner[PACKED_DNA_KEY] = block
            owner[_ORIGINAL] = original
            if copy is not None:
                _copies[owner.session_uid] = copy
        raise
    _remove_unused(block for block, _, _ in previous.values())


def _sync_paths(instance: Any) -> None:
    """Keep standalone driver metadata portable without rebuilding working drivers."""
    from ..runtime import engine

    for carrier in engine.carriers(instance):
        if carrier.library or carrier.override_library:
            continue
        for kind in document.PARTITIONS:
            name = f"{kind}_dna_file_path"
            path = original_path(instance, kind) or getattr(instance, name)
            carrier[name] = bpy.path.abspath(path) if path else ""


def _update_readers(instance: Any, initialized: tuple) -> None:
    for kind in initialized:
        instance.component(kind).initialize()
    _sync_paths(instance)


@contextmanager
def _transaction(instances: list, owners: set):
    """Switch all pointers and reader paths together. Preserve the saved driver graphs."""
    from ..runtime import controller

    previous = {owner: (owner.get(PACKED_DNA_KEY), owner.get(_ORIGINAL)) for owner in owners}
    copies = _copies.copy()
    states = [
        (
            instance,
            {field: instance.get(field) for field in _PATHS},
            tuple(kind for kind in document.PARTITIONS if getattr(instance, f"{kind}_initialized")),
        )
        for instance in instances
    ]
    created = []
    with controller.preserve_bindings():
        try:
            yield created
            for instance, _, initialized in states:
                _update_readers(instance, initialized)
        except Exception:
            _copies.clear()
            _copies.update(copies)
            for owner, (block, original) in previous.items():
                if block is not None:
                    owner[PACKED_DNA_KEY] = block
                    owner[_ORIGINAL] = original
                else:
                    _unlink(owner)
            for instance, fields, _ in states:
                for key, value in fields.items():
                    if value is not None:
                        instance[key] = value
                    elif key in instance:
                        del instance[key]
            _remove_unused(created)
            for instance, _, initialized in states:
                _update_readers(instance, initialized)
            raise
    _remove_unused(block for block, _ in previous.values() if block is not None)


def _validate_file(path: Path, kind: str) -> None:
    from .misc import get_dna_reader, reader_component_type, release_dna_handle

    if not path.is_file():
        raise ValueError(f"Missing {kind} DNA file: {path}")
    if path.stat().st_size >= 2**31 - 1:
        raise ValueError(f"DNA file is too large to pack: {path}")
    with path.open("rb") as stream:
        if stream.read(3) != b"DNA":
            raise ValueError(f"Invalid binary DNA file: {path}")
    reader = get_dna_reader(path, data_layer="Definition")
    try:
        if not reader or ("combined" if document.reader_is_document(reader) else reader_component_type(reader)) != kind:
            raise ValueError(f"Expected {kind} DNA: {path}")
    finally:
        release_dna_handle(reader)


def pack_all() -> int:
    """Pack every external local character file, leaving library data and originals untouched."""
    changes = []
    sources = {}
    instances = []
    for instance in _local_instances():
        for kind, owners in _resources(instance):
            if owners[0].get(PACKED_DNA_KEY):
                _payload(owners[0][PACKED_DNA_KEY])
                continue
            source = instance.get(f"{kind}_dna_file_path" if kind != "combined" else "combined_dna_path")
            if not source:
                raise ValueError(f"{instance.name}: missing {kind} DNA file path.")
            path = Path(bpy.path.abspath(source)).resolve()
            if is_working_path(path):
                raise ValueError(f"{instance.name}: disconnected packed DNA. Reopen the file.")
            _validate_file(path, kind)
            for owner in owners:
                if sources.setdefault(owner, path) != path:
                    raise ValueError(f"{owner.name}: shared rig has conflicting DNA paths.")
            changes.append((kind, owners, path))
            if instance not in instances:
                instances.append(instance)
    if not changes:
        return 0
    with _transaction(instances, set(sources)) as created:
        for kind, owners, path in changes:
            block = _intern(kind, path.read_bytes(), created)
            for owner in owners:
                owner[_ORIGINAL] = str(path)
                owner[PACKED_DNA_KEY] = block
        for instance in instances:
            restore_instance(instance)
    return len(changes)


def _destination(instance: Any, kind: str, owner: Any, method: str) -> Path:
    if method == "ORIGINAL":
        original = owner.get(_ORIGINAL)
        # Blender's // prefix is relative, even when pathlib sees a POSIX root or a Windows share.
        path = Path(original) if isinstance(original, str) and not original.startswith("//") else None
        if path is None or not path.is_absolute() or path.suffix.lower() != ".dna" or is_working_path(path):
            raise ValueError(f"{instance.name}: invalid original DNA location. Unpack into the project instead.")
        return path
    if not bpy.data.filepath:
        raise ValueError("Save the blend file before unpacking DNA into the project.")
    root = Path(bpy.data.filepath).resolve().parent
    name = bpy.path.clean_name(instance.name).strip(". ") or "Character"
    filename = name if kind == "combined" else kind
    path = root / "DNA" / name / f"{filename}.dna"
    if not path.resolve().is_relative_to(root) or path.parent.is_symlink() or path.parent.parent.is_symlink():
        raise ValueError(f"Unsafe local DNA destination: {path}")
    return path


@contextmanager
def _write_outputs(outputs: dict, overwrite: bool) -> Iterator[None]:
    """Only undo a new file if this operation successfully created it."""
    created = []
    with document.file_transaction(outputs if overwrite else ()):
        try:
            for path, block in outputs.items():
                data = _payload(block)
                if overwrite:
                    document.replace_file(path, data)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as stream:
                        created.append(path)
                        stream.write(data)
                if document.fingerprint(path.read_bytes()) != block["sha256"]:
                    raise OSError(f"Could not verify unpacked DNA: {path}")
            yield
        except Exception:
            for path in created:
                path.unlink(missing_ok=True)
            raise


def unpack_all(method: str = "LOCAL", overwrite: bool = False) -> int:
    """Verify every destination before writing. Keep the embedded copy on any failure."""
    if method not in {"LOCAL", "ORIGINAL"}:
        raise ValueError(f"Unknown DNA unpack method: {method}")
    changes = []
    instances = []
    destinations = {}
    outputs = {}
    for instance in _local_instances():
        for kind, owners in _resources(instance):
            block = owners[0].get(PACKED_DNA_KEY)
            if block is None:
                continue
            _payload(block)
            path = _destination(instance, kind, owners[0], method)
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise ValueError(f"Invalid DNA destination: {path}")
            if destinations.setdefault(path, block["sha256"]) != block["sha256"]:
                raise ValueError(f"Different packed DNA files would overwrite each other: {path}")
            if not path.exists() or document.fingerprint(path.read_bytes()) != block["sha256"]:
                if path.exists() and not overwrite:
                    raise ValueError(f"File already exists: {path}. Choose another location or enable overwrite.")
                outputs[path] = block
            changes.append((instance, kind, owners, path))
            if instance not in instances:
                instances.append(instance)
    if not changes:
        return 0
    owners_to_clear = {owner for _, _, owners, _ in changes for owner in owners}
    with _write_outputs(outputs, overwrite), _transaction(instances, owners_to_clear):
        for instance, kind, owners, path in changes:
            value = bpy.path.relpath(str(path)) if method == "LOCAL" else str(path)
            if kind == "combined":
                manifest, parts = document.materialize(path)
                for component, part in parts.items():
                    instance[f"{component}_dna_file_path"] = str(part)
                instance["combined_dna_id"] = manifest["id"]
                instance["combined_dna_path"] = value
            else:
                instance[f"{kind}_dna_file_path"] = value
            for owner in owners:
                _unlink(owner)
    return len(destinations)
