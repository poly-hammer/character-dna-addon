# standard library imports
import logging
import shutil

from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, NamedTuple

# third party imports
import bpy

from ..constants import MASKS_TEXTURE, MASKS_TEXTURE_FILE_PATH, UV_MAP_NAME, ComponentType

# local imports
from .misc import editors_available, exclude_rig_instance_evaluation, remove_instance_prefix, replace_instance_prefix


if TYPE_CHECKING:
    from ..typing import BinaryStreamReader, RigInstance


logger = logging.getLogger(__name__)


def get_topology_texture_constants() -> ModuleType | None:
    if not editors_available():
        return None
    from ..editors.shared import constants as shared_constants

    return shared_constants


@exclude_rig_instance_evaluation
def copy_materials(
    mesh_object: bpy.types.Object, old_prefix: str, new_prefix: str, new_folder: Path
) -> bpy.types.Material | None:
    # duplicate the head mesh materials
    first_new_mesh_material = None
    for slot in mesh_object.material_slots:
        material = slot.material
        if material:
            new_material = material.copy()
            new_material.name = replace_instance_prefix(material.name, old_prefix, new_prefix)
            slot.material = new_material
            if not first_new_mesh_material:
                first_new_mesh_material = new_material

            # duplicate the image nodes
            if new_material.node_tree:
                for node in new_material.node_tree.nodes:
                    if node.type == "TEX_IMAGE":
                        image = node.image  # type: ignore[attr-defined]
                        new_image = image.copy()
                        new_image.name = f"{new_prefix}_{remove_instance_prefix(image.name, old_prefix)}"
                        # copy the image files to the new folder
                        if new_image.filepath and not new_image.packed_file:
                            image_file_path = Path(bpy.path.abspath(new_image.filepath))
                            if image_file_path.exists():
                                new_image_file_path = new_folder / "Maps" / image_file_path.name
                                new_image_file_path.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy(image_file_path, new_image_file_path)
                                new_image.filepath = str(new_image_file_path)
                        # assign the new image to the node
                        node.image = new_image  # type: ignore[attr-defined]
    return first_new_mesh_material


def prefix_material_image_names(material: bpy.types.Material, prefix: str):
    if material.node_tree:
        for node in material.node_tree.nodes:
            if node.type == "TEX_IMAGE":
                image = node.image  # type: ignore[attr-defined]
                name = image.name.removesuffix(".001")
                image.name = f"{prefix}_{name}"


def create_new_material(
    name: str, color: tuple[float, float, float, float] | None = None, alpha: float | None = None
) -> bpy.types.Material:
    material = bpy.data.materials.new(name=name)
    # Blender 4.x does not build the node tree for a freshly created material
    # until node usage is enabled, so the material renders as incomplete. The
    # `use_nodes` property is deprecated in Blender 5.0+ (removed in 6.0), where
    # materials always use their node tree, so only set it on older versions to
    # avoid emitting a deprecation warning.
    if bpy.app.version < (5, 0, 0) and hasattr(material, "use_nodes"):
        material.use_nodes = True

    if not material.node_tree:
        logger.error(f"Material {name} has no node tree.")
        return material

    # Create a Principled BSDF shader node
    for node in material.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            if color:
                node.inputs["Base Color"].default_value = color  # type: ignore[attr-defined]
            if alpha is not None:
                node.inputs["Alpha"].default_value = alpha  # type: ignore[attr-defined]
    return material


class HeadMaskAtlas(NamedTuple):
    path: Path
    topology_type: str | None = None


def head_mask_atlas(instance: "RigInstance | None", reader: "BinaryStreamReader | None" = None) -> HeadMaskAtlas:
    """Use the bundled atlas unless the optional editors supply one for this head."""
    if instance and editors_available():
        from ..editors.shared import template_materials

        atlas = template_materials.head_mask_atlas(instance, reader)
        if atlas is not None:
            return atlas
    return HeadMaskAtlas(MASKS_TEXTURE_FILE_PATH)


def setup_texture_logic_node_groups(
    component_type: ComponentType, tree: bpy.types.NodeTree, masks_path: Path = MASKS_TEXTURE_FILE_PATH
) -> None:
    """Bind resources only in this shader and its nested node groups."""
    paths = {MASKS_TEXTURE: masks_path} if component_type == "head" else {}
    topology = get_topology_texture_constants()
    if topology:
        if component_type == "head":
            paths[topology.HEAD_TOPOLOGY_TEXTURE] = topology.HEAD_TOPOLOGY_TEXTURE_FILE_PATH
        else:
            paths[topology.BODY_TOPOLOGY_TEXTURE] = topology.BODY_TOPOLOGY_TEXTURE_FILE_PATH

    visited = set()
    pending = [tree]
    while pending:
        group = pending.pop()
        if group in visited:
            continue
        visited.add(group)
        for node in group.nodes:
            if isinstance(node, bpy.types.ShaderNodeGroup) and node.node_tree:
                pending.append(node.node_tree)
            elif isinstance(node, (bpy.types.ShaderNodeUVMap, bpy.types.ShaderNodeNormalMap)):
                node.uv_map = UV_MAP_NAME
            elif isinstance(node, bpy.types.ShaderNodeTexImage) and node.label in paths:
                path = paths[node.label]
                old = node.image
                # Different atlases can share a filename. Reuse images by full path.
                node.image = bpy.data.images.load(str(path), check_existing=True)
                if old and old != node.image and old.users == 0:
                    bpy.data.images.remove(old)
                if not bpy.data.images.get(path.name):
                    node.image.name = path.name
