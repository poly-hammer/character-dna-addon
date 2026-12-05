"""Explicit correspondence between visible mesh vertices and DNA position slots."""

from itertools import chain
from typing import Any

import numpy as np


def scene_to_dna(mesh: Any, position_count: int, faces: list[list[int]]) -> list[int]:
    """Validate canonical faces and resolve full or compact imported geometry.

    DNA may retain unreferenced positions anywhere in its arrays. Blender's
    importer omits them, but calibration must preserve their slots and values.
    """
    used = sorted({vertex for face in faces for vertex in face})
    count = len(mesh.vertices)
    if count == position_count:
        indices = list(range(count))
    elif count == len(used):
        indices = used
    else:
        raise ValueError(
            f"{mesh.name} has {count} vertices; DNA has {position_count} positions ({len(used)} referenced)"
        )
    if len(mesh.polygons) != len(faces):
        raise ValueError(f"{mesh.name} has changed DNA face topology")
    if _faces_match(mesh, indices, faces):
        return indices
    for polygon, expected in zip(mesh.polygons, faces, strict=True):
        actual = [indices[v] for v in polygon.vertices]
        if len(actual) != len(expected) or not any(
            actual == expected[offset:] + expected[:offset] for offset in range(len(expected))
        ):
            raise ValueError(f"{mesh.name} has changed DNA face topology at face {polygon.index}")
    return indices


def _faces_match(mesh: Any, indices: list[int], faces: list[list[int]]) -> bool:
    """Whether every polygon is its DNA face up to a rotation, as the loop in :func:`scene_to_dna` checks.

    False when it cannot tell, for a mesh that is not Blender's, so the loop checks it.
    """
    if not hasattr(mesh.polygons, "foreach_get") or not hasattr(getattr(mesh, "loops", None), "foreach_get"):
        return False
    sizes = np.empty(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", sizes)
    expected_sizes = np.fromiter((len(face) for face in faces), dtype=np.int64, count=len(faces))
    if not np.array_equal(sizes, expected_sizes):
        return False
    starts = np.empty(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    loops = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loops)
    actual = np.asarray(indices, dtype=np.int64)[loops]
    expected = np.fromiter(chain.from_iterable(faces), dtype=np.int64, count=int(expected_sizes.sum()))
    offsets = np.concatenate(([0], np.cumsum(expected_sizes)[:-1]))
    for size in np.unique(sizes):
        selected = np.flatnonzero(sizes == size)
        columns = np.arange(size)
        found = actual[starts[selected, None] + columns]
        wanted = expected[offsets[selected, None] + columns]
        matched = np.zeros(len(selected), dtype=bool)
        for offset in range(size):
            matched |= (found == np.roll(wanted, -offset, axis=1)).all(axis=1)
        if not matched.all():
            return False
    return True


def for_mesh(reader: Any, index: int, mesh: Any) -> list[int]:
    from .mesh_data import reader_faces

    return scene_to_dna(mesh, reader.getVertexPositionCount(index), reader_faces(reader, index))
