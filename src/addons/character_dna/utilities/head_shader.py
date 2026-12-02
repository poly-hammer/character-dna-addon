"""Normal-map convention on the outer Character DNA head shader group."""

from collections.abc import Iterator
from typing import Any

import bpy


INPUT_NORMAL_FORMAT = "Normal Format"
_PREVIOUS_LABEL = "Input Normal Format"
_SCHEMA = "character_dna_head_shader_version"


def has_normal_format(tree: bpy.types.NodeTree) -> bool:
    items = tree.interface.items_tree
    menu = items.get(INPUT_NORMAL_FORMAT)
    first_normal = items.get("Normal_MAIN")
    return bool(
        tree.get(_SCHEMA) == 3
        and isinstance(menu, bpy.types.NodeTreeInterfaceSocketMenu)
        and first_normal
        and menu.position + 1 == first_normal.position
    )


def _previous_selector(tree: bpy.types.ShaderNodeTree) -> bpy.types.Node | None:
    # The menu socket and its enum items also identify localized Character Assembly heads.
    for node in tree.nodes:
        if node.bl_idname == "GeometryNodeMenuSwitch" and [item.name for item in node.enum_items] == [
            "DirectX",
            "OpenGL",
        ]:
            for link in node.inputs["Menu"].links:
                if isinstance(link.from_node, bpy.types.NodeGroupInput) and link.from_socket.name == _PREVIOUS_LABEL:
                    return node
    return None


def can_upgrade_head_shader(tree: bpy.types.ShaderNodeTree) -> bool:
    """Recognize the original DNA conversion and its two consumers, including renamed group datablocks."""
    if not tree.is_editable or tree.override_library or tree.interface.items_tree.get(INPUT_NORMAL_FORMAT):
        return False
    items = tree.interface.items_tree
    if not all(items.get(name) for name in ("wm1.head_wm1_jawOpen_msk", "Color_CM3", "Normal_MAIN")):
        return False
    if items.get(_PREVIOUS_LABEL):
        return isinstance(items[_PREVIOUS_LABEL], bpy.types.NodeTreeInterfaceSocketMenu) and bool(
            _previous_selector(tree)
        )
    nodes = tree.nodes
    flip = nodes.get("DirectXtoOpenGL")
    shader = nodes.get("head_shader_logic")
    normal = nodes.get("Normal Map")
    preview = nodes.get("Bright/Contrast")
    if not (
        isinstance(flip, bpy.types.ShaderNodeGroup)
        and isinstance(shader, bpy.types.ShaderNodeGroup)
        and isinstance(normal, bpy.types.ShaderNodeNormalMap)
        and isinstance(preview, bpy.types.ShaderNodeBrightContrast)
        and any(isinstance(node, bpy.types.NodeGroupInput) for node in nodes)
    ):
        return False
    vector = flip.inputs.get("Vector")
    converted = flip.outputs.get("Vector")
    return bool(
        vector
        and converted
        and vector.is_linked
        and vector.links[0].from_socket == shader.outputs.get("Normal")
        and {link.to_socket for link in converted.links} == {normal.inputs["Color"], preview.inputs["Color"]}
    )


def _add_selector(tree: bpy.types.ShaderNodeTree) -> bpy.types.NodeTreeInterfaceSocketMenu:
    flip = tree.nodes["DirectXtoOpenGL"]
    raw = flip.inputs["Vector"].links[0].from_socket
    converted = flip.outputs["Vector"]
    consumers = [link.to_socket for link in converted.links]
    group_input = next(node for node in tree.nodes if isinstance(node, bpy.types.NodeGroupInput))
    selector = tree.nodes.new("GeometryNodeMenuSwitch")
    selector.label = INPUT_NORMAL_FORMAT
    selector.location = (flip.location.x + flip.width + 60, flip.location.y)
    selector.width = 170
    selector.data_type = "RGBA"
    # Keep the first built-in item's identifier (the default on existing group instances).
    selector.enum_items[0].name = "DirectX"
    selector.enum_items[1].name = "OpenGL"
    menu = tree.interface.new_socket(name=INPUT_NORMAL_FORMAT, in_out="INPUT", socket_type="NodeSocketMenu")
    menu.description = "Tangent-space convention of the base and wrinkle normal maps"
    tree.links.new(group_input.outputs[INPUT_NORMAL_FORMAT], selector.inputs["Menu"])
    tree.links.new(converted, selector.inputs["DirectX"])
    tree.links.new(raw, selector.inputs["OpenGL"])
    for socket in consumers:
        tree.links.new(selector.outputs[0], socket)
    tree.interface_update(bpy.context)
    menu.default_value = "DirectX"
    return menu


def upgrade_head_shader(tree: bpy.types.ShaderNodeTree) -> bool:
    """Place the convention menu immediately before the first normal texture."""
    if not can_upgrade_head_shader(tree):
        return False
    items = tree.interface.items_tree
    menu = items.get(_PREVIOUS_LABEL)
    if menu is None:
        menu = _add_selector(tree)
    else:
        selector = _previous_selector(tree)
        if selector.label == _PREVIOUS_LABEL:
            selector.label = INPUT_NORMAL_FORMAT
        menu.name = INPUT_NORMAL_FORMAT
    tree.interface.move(menu, items["Normal_MAIN"].position)
    tree.interface_update(bpy.context)
    tree[_SCHEMA] = 3
    return True


def _animated_socket_curves(owner: bpy.types.ID, paths: dict[str, str]) -> Iterator[bpy.types.FCurve]:
    from .migration import assignments, channel_containers, set_action, slot_handle

    if owner.animation_data:
        yield from (curve for curve in owner.animation_data.drivers if curve.data_path in paths)
    copies = {}
    for assignment in assignments(owner):
        action = assignment.action
        handle = slot_handle(assignment)
        bags = channel_containers(action, handle)
        if not any(curve.data_path in paths for bag in bags for curve in bag.fcurves):
            continue
        # Blender rewrites the active action. Other users of its slot still need the old socket indices.
        if not action.is_editable or any(user != owner for user in assignment.action_slot.users()):
            if action not in copies:
                copies[action] = action.copy()
            set_action(assignment, copies[action], handle)
            bags = channel_containers(copies[action], handle)
        yield from (curve for bag in bags for curve in bag.fcurves if curve.data_path in paths)


def _external_socket_paths(owners: dict) -> Iterator[tuple[Any, bpy.types.ID, str]]:
    from ..runtime.bindings import CARRIER_MARKER

    for user in set().union(*bpy.data.user_map(subset=set(owners)).values()):
        if not user.is_editable:
            continue
        for source in (user, getattr(user, "node_tree", None)):
            animation = getattr(source, "animation_data", None)
            for curve in animation.drivers if animation else ():
                for variable in curve.driver.variables:
                    for target in variable.targets:
                        if target.id in owners:
                            yield target, target.id, target.data_path
        if isinstance(user, bpy.types.Object) and user.get(CARRIER_MARKER) == 1:
            for record in user.get("targets", ()):
                material = record.get("owner")
                if record.get("embedded") and material in owners:
                    yield record, material.node_tree, record["path"]


def _socket_bindings(node: bpy.types.ShaderNodeGroup) -> list:
    """Capture affected paths, including NLA, driver variables and carrier records left at their old indices."""
    first_normal = node.inputs.find("Normal_MAIN")
    old_menu = node.inputs.get(_PREVIOUS_LABEL)
    menu_index = node.inputs.find(_PREVIOUS_LABEL) if old_menu else len(node.inputs)
    start, end = sorted((first_normal, menu_index))
    sockets = {
        socket.path_from_id("default_value"): socket.identifier
        for socket in node.inputs[start : end + 1]
        if hasattr(socket, "default_value")
    }
    if old_menu:
        sockets[f'{node.path_from_id()}.inputs["{_PREVIOUS_LABEL}"].default_value'] = old_menu.identifier
    tree = node.id_data
    owners = {tree: ""}
    if tree.is_embedded_data:
        for material in bpy.data.materials:
            if material.node_tree == tree:
                owners[material] = "node_tree."
                break
    saved = []
    for owner, prefix in owners.items():
        paths = {prefix + path: identifier for path, identifier in sockets.items()}
        saved.extend((curve, paths[curve.data_path], prefix, "") for curve in _animated_socket_curves(owner, paths))

    for reference, owner, path in _external_socket_paths(owners):
        prefix = owners[owner]
        base, index, component = path.rpartition("[") if path.endswith("]") else (path, "", "")
        if base.startswith(prefix) and (identifier := sockets.get(base.removeprefix(prefix))):
            saved.append((reference, identifier, prefix, index + component))
    return saved


def upgrade_head_shader_node(node: bpy.types.ShaderNodeGroup) -> None:
    """Upgrade only this node and keep its local and externally referenced sockets intact."""
    if not can_upgrade_head_shader(node.node_tree):
        return
    bindings = _socket_bindings(node)
    previous = node.inputs.get(_PREVIOUS_LABEL)
    selection = previous.default_value if previous and previous.default_value else "DirectX"
    if node.node_tree.users > 1:
        node.node_tree = node.node_tree.copy()
    upgrade_head_shader(node.node_tree)
    node.inputs[INPUT_NORMAL_FORMAT].default_value = selection
    paths = {
        socket.identifier: socket.path_from_id("default_value")
        for socket in node.inputs
        if hasattr(socket, "default_value")
    }
    for reference, identifier, prefix, suffix in bindings:
        path = prefix + paths[identifier] + suffix
        if isinstance(reference, (bpy.types.FCurve, bpy.types.DriverTarget)):
            if reference.data_path != path:
                reference.data_path = path
        else:
            reference["path"] = path
