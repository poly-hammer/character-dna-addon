# standard library imports
import logging
import queue
import shutil
import time

from datetime import UTC, datetime, timedelta
from pathlib import Path

# third party imports
import bpy

# local imports
from . import constants, control_rig_integration, utilities
from .components import CharacterComponentBody, CharacterComponentHead, get_meta_human_component
from .components.base import import_instance_name
from .constants import (
    HEAD_TEXTURE_LOGIC_NODE_LABEL,
    HEAD_TEXTURE_LOGIC_NODE_NAME,
    NUMBER_OF_HEAD_LODS,
    ToolInfo,
)
from .dna_io import DNACalibrator, DNAExporter
from .fbx.reader import FbxAnimationClip
from .properties import BlendFileCharacterCollection, CharacterImportProperties
from .typing import *  # noqa: F403
from .ui import callbacks, importer
from .utilities import migration, reference
from .utilities.head_shader import can_upgrade_head_shader, upgrade_head_shader_node
from .validators import ValidationReport


logger = logging.getLogger(__name__)


class GenericUIListOperator:
    """Mix-in class containing functionality shared by operators
    that deal with managing Blender list entries."""

    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    active_index: bpy.props.IntProperty()  # pyright: ignore[reportInvalidTypeForm]

    def _resolve_active_index(self, collection: "bpy.types.bpy_prop_collection") -> int | None:
        """Clamp ``active_index`` into ``collection``, or ``None`` when it is empty.

        The index is passed in as an operator property, so it can be stale or bogus when the
        operator is run from a keymap, the search menu, or a script rather than the list's buttons.
        """
        count = len(collection)
        if count == 0:
            return None
        return max(0, min(self.active_index, count - 1))


class GenericProgressQueueOperator(bpy.types.Operator):
    """
    Mix-in class containing functionality shared by operators that have a progress queue.
    """

    _timer: bpy.types.Timer | None = None
    _commands_queue = queue.Queue()
    _commands_queue_size = 0
    # Number of queued commands to process per timer tick. Processing in batches
    # dramatically reduces the per-tick timer cadence and full-UI redraw overhead
    # when importing hundreds of shape keys, while still keeping the UI responsive
    # and the progress bar updating smoothly.
    _batch_size = 25
    _time_budget = 0.02
    _progress_limit = 1.0

    def modal(self, context: "Context", event: bpy.types.Event) -> set[str]:
        addon_window_manager_properties = utilities.get_addon_window_manager_properties(context)

        if event.type == "ESC":
            return self.finish(context)

        if event.type == "TIMER" and context.screen:
            if self._commands_queue.empty():
                return self.finish(context)

            # Process a batch of commands per tick instead of one, so the timer
            # cadence and redraw cost don't dominate the total import time.
            description = ""
            deadline = time.perf_counter() + self._time_budget
            for _ in range(self._batch_size):
                if self._commands_queue.empty():
                    break
                index, mesh_index, description, kwargs_callback, callback = self._commands_queue.get()
                try:
                    kwargs = kwargs_callback(index, mesh_index)
                    description = description.format(**kwargs)
                    callback(**kwargs)
                except Exception as error:
                    logger.exception("Progress queue command failed")
                    self.finish(context)
                    self.report({"ERROR"}, str(error))
                    return {"CANCELLED"}
                if time.perf_counter() >= deadline:
                    break

            remaining = self._commands_queue.qsize()
            addon_window_manager_properties.progress = (
                (self._commands_queue_size - remaining) / self._commands_queue_size * self._progress_limit
            )
            addon_window_manager_properties.progress_description = description

            # redraw once per batch so the progress bar updates without paying the
            # full-redraw cost for every individual command
            for area in context.screen.areas:
                area.tag_redraw()

        return {"PASS_THROUGH"}

    def execute(self, context: "Context") -> set[str]:
        addon_window_manager_properties = utilities.get_addon_window_manager_properties(context)

        if not self.validate(context):
            return {"CANCELLED"}

        head = self.get_component()
        if not head:
            return {"CANCELLED"}
        addon_window_manager_properties.progress = 0
        addon_window_manager_properties.progress_description = ""
        self._commands_queue = queue.Queue()
        try:
            self.set_commands_queue(context, head, self._commands_queue)
            self._commands_queue_size = self._commands_queue.qsize()
            self._timer = context.window_manager.event_timer_add(0.01, window=context.window)
            context.window_manager.modal_handler_add(self)
        except Exception as error:
            logger.exception("Could not start progress queue")
            self.finish(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def finish(self, context: "Context") -> set[str]:
        addon_window_manager_properties = utilities.get_addon_window_manager_properties(context)
        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        self._commands_queue = queue.Queue()
        addon_window_manager_properties.progress = 1
        return {"FINISHED"}

    def validate(self, context: "Context") -> bool:
        return True

    def get_component(self) -> CharacterComponentHead | CharacterComponentBody | None:
        return utilities.get_active_head()

    def set_commands_queue(
        self,
        context: "Context",
        component: CharacterComponentHead | CharacterComponentBody,
        commands_queue: queue.Queue,
    ):
        pass


class AppendOrLinkCharacter(bpy.types.Operator, importer.LinkAppendCharacterImportHelper):
    """Append or link a MetaHuman from a .blend file. The .blend file must contain a collection with all data related to the MetaHuman asset."""  # noqa: E501

    bl_idname = f"{ToolInfo.NAME}.append_or_link_metahuman"
    bl_label = "Import"
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".blend"

    filter_glob: bpy.props.StringProperty(
        default="*.blend",
        options={"HIDDEN"},
        subtype="FILE_PATH",
    )  # pyright: ignore[reportInvalidTypeForm]

    relative_path: bpy.props.BoolProperty(default=True)  # pyright: ignore[reportInvalidTypeForm]
    previous_file_path: bpy.props.StringProperty(default="")  # pyright: ignore[reportInvalidTypeForm]
    operation_type: bpy.props.EnumProperty(
        items=[
            ("APPEND", "Append", "Append the selected MetaHuman"),
            ("LINK", "Link", "Link the selected MetaHuman"),
        ],
        default="APPEND",
    )  # pyright: ignore[reportInvalidTypeForm]
    editable_rig: bpy.props.BoolProperty(
        name="Editable Rig",
        description="Make the source face board and control rig local and editable while linking character assets",
        default=False,
    )  # pyright: ignore[reportInvalidTypeForm]
    meta_human_list: bpy.props.CollectionProperty(type=BlendFileCharacterCollection)  # pyright: ignore[reportInvalidTypeForm]
    meta_human_names: bpy.props.StringProperty(default="")  # pyright: ignore[reportInvalidTypeForm]

    def execute(self, context: "Context") -> set[str]:
        file_path = self.filepath  # type: ignore[attr-defined]
        try:
            selected_names = reference.validate_names(
                self.meta_human_names.split(",")
                if self.meta_human_names
                else [item.name for item in self.meta_human_list if item.include],
                reference.scene_names(context.scene)
                | {instance.name for instance in utilities.get_addon_scene_properties(context).rig_instance_list},
            )
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if not file_path:
            self.report({"ERROR"}, "You must select a .blend file")
            return {"CANCELLED"}

        if not Path(bpy.path.abspath(file_path)).exists():
            self.report({"ERROR"}, f"File not found: {file_path}")
            return {"CANCELLED"}

        if bpy.data.filepath and Path(bpy.data.filepath).resolve() == Path(bpy.path.abspath(file_path)).resolve():
            self.report({"ERROR"}, "You cannot import a MetaHuman from the current .blend file")
            return {"CANCELLED"}

        # warn if the blend file was saved with a different major Blender version
        abs_file_path = Path(bpy.path.abspath(file_path))
        blend_version = utilities.read_blend_file_version(abs_file_path)
        if blend_version and blend_version[0] != bpy.app.version[0]:
            self.report(
                {"WARNING"},
                f"File was saved in Blender {utilities.blend_file_version_string(blend_version)}, "
                f"running Blender {bpy.app.version_string}. This may cause import issues.",
            )

        data, error = utilities.extract_rig_instance_data_from_blend_file(abs_file_path)
        if error:
            logger.error(error)
            self.report({"ERROR"}, f"Failed to extract rig instance data from blend file: {error}")
            return {"CANCELLED"}
        if not data:
            self.report({"ERROR"}, "Failed to read rig instance data in blend file")
            return {"CANCELLED"}

        try:
            descriptors = reference.validate_descriptors(data, selected_names)
            mode = "EDITABLE_LINK" if self.operation_type == "LINK" and self.editable_rig else self.operation_type
            reference.import_characters(context, str(abs_file_path), descriptors, mode, self.relative_path)
        except Exception as error:
            if isinstance(error, reference.LegacyDataError):
                logger.warning("%s", error)
                self.report({"WARNING"}, reference.MIGRATION_MESSAGE)
            else:
                logger.exception("Failed to import character objects")
                self.report({"ERROR"}, f"Failed to import character: {error}")
            return {"CANCELLED"}
        return {"FINISHED"}


class PackDNAFiles(bpy.types.Operator):
    """Embed the DNA files of all local characters in this .blend on the next save"""

    bl_idname = f"{ToolInfo.NAME}.pack_dna_files"
    bl_label = "Pack DNA Files"
    bl_options = {"UNDO"}

    def execute(self, context: "Context") -> set[str]:
        from .dna_io import packing

        try:
            count = packing.pack_all()
        except (OSError, RuntimeError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if not count:
            self.report({"INFO"}, "No local DNA files need packing.")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Packed {count} DNA file{'s' if count != 1 else ''}. Save the .blend to keep the data.")
        return {"FINISHED"}


class UnpackDNAFiles(bpy.types.Operator):
    """Write packed DNA files to disk and reconnect local characters to those files"""

    bl_idname = f"{ToolInfo.NAME}.unpack_dna_files"
    bl_label = "Unpack DNA Files"
    bl_options = {"UNDO"}

    method: bpy.props.EnumProperty(  # pyright: ignore[reportInvalidTypeForm]
        name="Destination",
        items=[
            ("LOCAL", "Project Folder", "Write to a DNA folder beside the saved .blend, grouped by character"),
            ("ORIGINAL", "Original Locations", "Write to the paths recorded when the files were packed"),
        ],
        default="LOCAL",
        options={"SKIP_SAVE"},
    )
    overwrite: bpy.props.BoolProperty(  # pyright: ignore[reportInvalidTypeForm]
        name="Overwrite Existing Files",
        description="Replace different DNA files at the destination. Undo cannot restore overwritten files",
        default=False,
        options={"SKIP_SAVE"},
    )

    def invoke(self, context: "Context", event: bpy.types.Event) -> set[str]:
        self.method = "LOCAL"
        self.overwrite = False
        return context.window_manager.invoke_props_dialog(  # pyright: ignore[reportReturnType]
            self, width=420, confirm_text="Unpack"
        )

    def draw(self, context: "Context") -> None:
        layout = self.layout
        if not layout:
            return
        layout.prop(self, "method")
        if self.method == "ORIGINAL":
            layout.label(text="Original paths can write outside this project.", icon="ERROR")
        elif bpy.data.filepath:
            layout.label(text="//DNA/<character>/", icon="FILE_FOLDER")
        else:
            layout.label(text="Save the .blend before unpacking to its folder.", icon="INFO")
        layout.prop(self, "overwrite")
        if self.overwrite:
            layout.label(text="Undo cannot restore overwritten files.", icon="ERROR")

    def execute(self, context: "Context") -> set[str]:
        from .dna_io import packing

        try:
            count = packing.unpack_all(method=self.method, overwrite=self.overwrite)
        except (OSError, RuntimeError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if not count:
            self.report({"INFO"}, "No local DNA files need unpacking.")
            return {"CANCELLED"}
        self.report(
            {"INFO"}, f"Unpacked {count} DNA file{'s' if count != 1 else ''}. Save the .blend to keep the paths."
        )
        return {"FINISHED"}


class ImportAnimationBase(bpy.types.Operator):
    filename_ext = ".fbx"

    # Set by each subclass: the python operator name under ``bpy.ops.character_dna``.
    # ``bl_idname`` cannot be used because Blender replaces it with the RNA
    # identifier once the class is registered.
    import_operator_id = ""

    filter_glob: bpy.props.StringProperty(
        default="*.fbx",
        options={"HIDDEN"},
        subtype="FILE_PATH",
    )  # pyright: ignore[reportInvalidTypeForm]

    round_sub_frames: bpy.props.BoolProperty(
        name="Round Sub Frames",
        default=False,
        description=(
            "Round imported key times to whole frames. When keys land on the same frame, keep the last source key"
        ),
    )  # pyright: ignore[reportInvalidTypeForm]

    match_frame_rate: bpy.props.BoolProperty(
        name="Match Frame Rate",
        default=True,
        description=(
            "Whether to match the frame rate when importing the animation. This "
            "will scale the animation curves to match the current scene frame rate"
        ),
    )  # pyright: ignore[reportInvalidTypeForm]

    prefix_instance_name: bpy.props.BoolProperty(
        name="Prefix Instance Name",
        default=True,
        description=(
            "Prefixes the baked action name with the rig instance name. This helps avoid name "
            "collisions with other action names when multiple are in the same scene."
        ),
    )  # pyright: ignore[reportInvalidTypeForm]

    prefix_component_name: bpy.props.BoolProperty(
        name="Prefix Component Name",
        default=True,
        description=(
            "Prefixes the baked action name with the component name. This helps avoid name collisions "
            "with other components that might have the same action names."
        ),
    )  # pyright: ignore[reportInvalidTypeForm]

    ignore_validation: bpy.props.BoolProperty(
        default=False,
        options={"HIDDEN", "SKIP_SAVE"},
        description="Import even when the file does not look like it belongs to this rig",
    )  # pyright: ignore[reportInvalidTypeForm]

    @property
    def settings_title(self) -> str:
        return "Animation Import Settings:"

    def load_clip(self, file_path: Path) -> FbxAnimationClip | None:
        """Read the FBX file, reporting any failure to the user.

        Args:
            file_path: Path to the FBX file.

        Returns:
            The loaded clip, or ``None`` when the file could not be read.
        """
        try:
            return utilities.load_animation_clip(file_path)
        except (FileNotFoundError, ImportError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return None

    def confirm_or_cancel(self, report: ValidationReport, file_path: Path, component_type: str) -> bool:
        """Surface a validation report, asking the user whether to import anyway.

        Args:
            report: The validation report for the loaded clip.
            file_path: Path to the FBX file.
            component_type: Component the animation is being imported onto.

        Returns:
            ``True`` when the import should continue.
        """
        for warning in report.warnings:
            logger.warning(warning.message)

        if report.is_valid or self.ignore_validation:
            return True

        if bpy.app.background:
            # There is nobody to answer a dialog, so refuse rather than silently
            # importing the wrong file. Scripts can pass ignore_validation=True.
            self.report({"ERROR"}, report.summary())
            return False

        getattr(bpy.ops, ToolInfo.NAME).confirm_animation_import(
            "INVOKE_DEFAULT",
            operator_name=self.import_operator_id,
            filepath=str(file_path),
            component_type=component_type,
            message="Bone names do not match the target rig.",
            round_sub_frames=self.round_sub_frames,
            match_frame_rate=self.match_frame_rate,
            prefix_instance_name=self.prefix_instance_name,
            prefix_component_name=self.prefix_component_name,
        )
        return False


class ConfirmAnimationImport(bpy.types.Operator):
    """Ask whether to import an animation file that does not appear to match the target rig"""

    bl_idname = f"{ToolInfo.NAME}.confirm_animation_import"
    bl_label = "This Might Be the Wrong Animation File"

    operator_name: bpy.props.StringProperty(default="")  # pyright: ignore[reportInvalidTypeForm]
    filepath: bpy.props.StringProperty(default="", subtype="FILE_PATH")  # pyright: ignore[reportInvalidTypeForm]
    component_type: bpy.props.StringProperty(default="body")  # pyright: ignore[reportInvalidTypeForm]
    message: bpy.props.StringProperty(default="")  # pyright: ignore[reportInvalidTypeForm]
    round_sub_frames: bpy.props.BoolProperty(default=False)  # pyright: ignore[reportInvalidTypeForm]
    match_frame_rate: bpy.props.BoolProperty(default=True)  # pyright: ignore[reportInvalidTypeForm]
    prefix_instance_name: bpy.props.BoolProperty(default=True)  # pyright: ignore[reportInvalidTypeForm]
    prefix_component_name: bpy.props.BoolProperty(default=True)  # pyright: ignore[reportInvalidTypeForm]

    def execute(self, context: "Context") -> set[str]:
        operator = getattr(getattr(bpy.ops, ToolInfo.NAME), self.operator_name, None)
        if not operator:
            self.report({"ERROR"}, f"Unknown import operator: {self.operator_name}")
            return {"CANCELLED"}

        keywords = {
            "filepath": self.filepath,
            "round_sub_frames": self.round_sub_frames,
            "match_frame_rate": self.match_frame_rate,
            "prefix_instance_name": self.prefix_instance_name,
            "prefix_component_name": self.prefix_component_name,
            "ignore_validation": True,
        }
        if self.operator_name == "import_component_animation":
            keywords["component_type"] = self.component_type

        return operator("EXEC_DEFAULT", **keywords)

    def invoke(self, context: "Context", event: bpy.types.Event) -> set[str] | None:
        wm = context.window_manager
        if not wm:
            return None
        return wm.invoke_props_dialog(self, confirm_text="Import Anyway", cancel_default=True, width=500)  # type: ignore[return-value]

    def draw(self, context: "Context"):
        if not self.layout:
            return

        row = self.layout.row()
        row.scale_y = 1.5
        row.label(text=f"{Path(self.filepath).name} might not be {self.component_type} animation.")
        for line in self.message.split("\n"):
            row = self.layout.row()
            row.alert = True
            row.label(text=line)


class ImportFaceBoardAnimation(ImportAnimationBase, importer.ImportAnimation):
    """Import an animation for the metahuman face board exported from an Unreal Engine Level Sequence"""

    bl_idname = f"{ToolInfo.NAME}.import_face_board_animation"
    bl_label = "Import"
    import_operator_id = "import_face_board_animation"
    target_instance: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore[reportInvalidTypeForm]
    target_face_board_uid: bpy.props.StringProperty(  # pyright: ignore[reportInvalidTypeForm]
        options={"HIDDEN", "SKIP_SAVE"},
        description="Expected face board object session UID for a targeted import",
    )

    @property
    def settings_title(self) -> str:
        return "Face Board Animation Import Settings:"

    def _target_head(self, context: "Context") -> CharacterComponentHead:
        """Resolve the caller's exact instance and editable board without changing the UI selection."""
        properties = utilities.get_addon_scene_properties(context)
        instance = properties.rig_instance_list.get(self.target_instance) if properties else None
        if not instance:
            raise ValueError("The selected rig instance is unavailable.")
        board = instance.face_board
        if (
            not board
            or board.type != "ARMATURE"
            or str(board.session_uid) != self.target_face_board_uid
            or not context.scene
            or context.scene.objects.get(board.name) != board
        ):
            raise ValueError("The selected rig instance's face board is missing or has changed.")
        if callbacks.is_face_board_readonly(instance) or not board.is_editable:
            raise ValueError("The selected face board is read-only.")
        return CharacterComponentHead(rig_instance=instance)

    def execute(self, context: "Context") -> set[str]:
        file_path = Path(bpy.path.abspath(self.filepath))  # type: ignore[attr-defined]
        logger.info(f"Importing animation {file_path}")
        targeted = self.properties.is_property_set("target_instance") or self.properties.is_property_set(
            "target_face_board_uid"
        )
        try:
            head = self._target_head(context) if targeted else utilities.get_active_head()
            if not head:
                raise ValueError("No active head found")
            board = head.face_board_object
            if not board:
                raise ValueError("No face board object found for the active head")
            if targeted and file_path.suffix.lower() != ".fbx":
                raise ValueError("Targeted face board imports require an FBX file.")
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        clip = self.load_clip(file_path)
        if clip is None:
            return {"CANCELLED"}

        report = utilities.validate_animation_clip(clip, board, "face board", is_face_board=True)
        if targeted and not report.is_valid:
            self.report({"ERROR"}, report.summary())
            return {"CANCELLED"}
        if not self.confirm_or_cancel(report, file_path, "face board"):
            return {"CANCELLED"}

        try:
            head.import_action(
                file_path,
                is_face_board=True,
                round_sub_frames=self.round_sub_frames,
                match_frame_rate=self.match_frame_rate,
                prefix_instance_name=self.prefix_instance_name,
                prefix_component_name=self.prefix_component_name,
                clip=clip,
                replace_face_board_action=not targeted,
            )
        except (ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if not targeted:
            utilities.switch_to_pose_mode(board)
        self.report({"INFO"}, f"Imported face board animation from {file_path}")
        return {"FINISHED"}


class ImportComponentAnimation(ImportAnimationBase, importer.ImportAnimation):
    """Import an animation for the selected metahuman component that has been exported from an Unreal Engine"""

    bl_idname = f"{ToolInfo.NAME}.import_component_animation"
    bl_label = "Import"
    import_operator_id = "import_component_animation"

    component_type: bpy.props.StringProperty(default="body")  # pyright: ignore[reportInvalidTypeForm]

    @property
    def settings_title(self) -> str:
        return f"{self.component_type.capitalize()} Animation Import Settings:"

    def execute(self, context: "Context") -> set[str]:
        file_path = Path(bpy.path.abspath(self.filepath))  # type: ignore[attr-defined]
        logger.info(f"Importing animation {file_path}")

        if self.component_type == "head":
            result = self._import_head(file_path)
        elif self.component_type == "body":
            result = self._import_body(file_path)
        else:
            self.report({"ERROR"}, f"Unknown component type: {self.component_type}")
            return {"CANCELLED"}

        if result == {"FINISHED"}:
            self.report({"INFO"}, f"Imported {self.component_type} animation from {file_path}")
        return result

    def _import_head(self, file_path: Path) -> set[str]:
        head = utilities.get_active_head()
        if not head:
            self.report({"ERROR"}, "No active head found")
            return {"CANCELLED"}
        if not head.head_rig_object:
            self.report({"ERROR"}, "No head rig object found for the active head")
            return {"CANCELLED"}

        clip = self.load_clip(file_path)
        if clip is None:
            return {"CANCELLED"}

        report = utilities.validate_animation_clip(clip, head.head_rig_object, "head")
        if not self.confirm_or_cancel(report, file_path, "head"):
            return {"CANCELLED"}

        head.import_action(
            file_path,
            is_face_board=False,
            round_sub_frames=self.round_sub_frames,
            match_frame_rate=self.match_frame_rate,
            prefix_instance_name=self.prefix_instance_name,
            prefix_component_name=self.prefix_component_name,
            clip=clip,
        )
        return {"FINISHED"}

    def _import_body(self, file_path: Path) -> set[str]:
        body = utilities.get_active_body()
        if not body:
            self.report({"ERROR"}, "No active body found")
            return {"CANCELLED"}
        if not body.body_rig_object:
            self.report({"ERROR"}, "No body rig object found for the active body")
            return {"CANCELLED"}

        clip = self.load_clip(file_path)
        if clip is None:
            return {"CANCELLED"}

        report = utilities.validate_animation_clip(clip, body.body_rig_object, "body")
        if not self.confirm_or_cancel(report, file_path, "body"):
            return {"CANCELLED"}

        body.import_action(
            file_path,
            round_sub_frames=self.round_sub_frames,
            match_frame_rate=self.match_frame_rate,
            prefix_instance_name=self.prefix_instance_name,
            prefix_component_name=self.prefix_component_name,
            clip=clip,
        )
        utilities.switch_to_pose_mode(body.body_rig_object)
        return {"FINISHED"}


class BakeAnimationBase(bpy.types.Operator):
    action_name: bpy.props.StringProperty(
        name="Action Name",
        default="baked_action",
        description="The name of the action that will be created to store the baked animation data",
    )  # pyright: ignore[reportInvalidTypeForm]

    prefix_instance_name: bpy.props.BoolProperty(
        name="Prefix Instance Name",
        default=True,
        description=(
            "Prefixes the baked action name with the rig instance name. This helps avoid name collisions "
            "with other action names when multiple are in the same scene."
        ),
    )  # pyright: ignore[reportInvalidTypeForm]
    prefix_component_name: bpy.props.BoolProperty(
        name="Prefix Component Name",
        default=True,
        description=(
            "Prefixes the baked action name with the component name. This helps avoid name collisions "
            "with other components that might have the same action names."
        ),
    )  # pyright: ignore[reportInvalidTypeForm]

    replace_action: bpy.props.BoolProperty(
        name="Replace Action",
        default=True,
        description="If there is an existing action with the same name, replaces it with the baked action",
    )  # pyright: ignore[reportInvalidTypeForm]

    start_frame: bpy.props.IntProperty(
        name="Start Frame",
        default=1,
        min=1,
        get=callbacks.get_bake_start_frame,
        set=callbacks.set_bake_start_frame,
        description="The frame to start baking the animation on",
    )  # pyright: ignore[reportInvalidTypeForm]

    end_frame: bpy.props.IntProperty(
        name="End Frame",
        default=250,
        min=1,
        get=callbacks.get_bake_end_frame,
        set=callbacks.set_bake_end_frame,
        description="The frame to end baking the animation on",
    )  # pyright: ignore[reportInvalidTypeForm]

    step: bpy.props.IntProperty(
        name="Step",
        default=1,
        min=1,
        description="The frame step to bake the animation on. Essentially add a keyframe every nth frame",
    )  # pyright: ignore[reportInvalidTypeForm]

    masks: bpy.props.BoolProperty(
        name="Masks", default=True, description="Bakes the values of the wrinkle map masks over time"
    )  # pyright: ignore[reportInvalidTypeForm]

    shape_keys: bpy.props.BoolProperty(
        name="Shape Keys", default=True, description="Bakes the values of the shape keys over time"
    )  # pyright: ignore[reportInvalidTypeForm]

    clean_curves: bpy.props.BoolProperty(
        name="Clean Curves", default=False, description="Clean Curves, After baking curves, remove redundant keys"
    )  # pyright: ignore[reportInvalidTypeForm]

    bone_location: bpy.props.BoolProperty(
        name="Bone Location", default=True, description="Bakes the location of the bones"
    )  # pyright: ignore[reportInvalidTypeForm]
    bone_rotation: bpy.props.BoolProperty(
        name="Bone Rotation", default=True, description="Bakes the rotation of the bones"
    )  # pyright: ignore[reportInvalidTypeForm]
    bone_scale: bpy.props.BoolProperty(name="Bone Scale", default=True, description="Bakes the scale of the bones")  # pyright: ignore[reportInvalidTypeForm]

    def invoke(self, context: "Context", event: bpy.types.Event) -> set[str]:
        return context.window_manager.invoke_props_dialog(  # type: ignore[return-value]
            self, title=self.dialog_title, width=250
        )

    @property
    def dialog_title(self) -> str:
        return self.bl_label

    def draw_extra_settings(self, layout: bpy.types.UILayout, context: "Context") -> None:
        pass

    def draw(self, context: "Context") -> None:
        if not self.layout:
            return

        row = self.layout.row()
        row.label(text="Naming:")
        row = self.layout.row()
        row.prop(self, "action_name", text="")
        row = self.layout.row()
        row.prop(self, "prefix_instance_name")
        row = self.layout.row()
        row.prop(self, "prefix_component_name")
        row = self.layout.row()
        row.label(text="Settings:")
        row = self.layout.row()
        row.prop(self, "start_frame")
        row.prop(self, "end_frame")
        row = self.layout.row()
        row.prop(self, "step")
        row = self.layout.row()
        row.prop(self, "replace_action")
        row = self.layout.row()
        row.prop(self, "clean_curves")
        row = self.layout.row()
        row.prop(self, "shape_keys")
        row = self.layout.row()
        row.prop(self, "masks")
        row = self.layout.row()
        self.draw_extra_settings(self.layout, context)
        row = self.layout.row()
        row.label(text="Bone Transforms:")
        row = self.layout.row()
        row.prop(self, "bone_location", text="Location")
        row = self.layout.row()
        row.prop(self, "bone_rotation", text="Rotation")
        row = self.layout.row()
        row.prop(self, "bone_scale", text="Scale")


class BakeFaceBoardAnimation(BakeAnimationBase):
    """Bakes the active face board action to the pose bones, shape key values, and texture logic mask values. Useful for rendering, simulations, etc. where rig logic evaluation is not available"""  # noqa: E501

    bl_idname = f"{ToolInfo.NAME}.bake_face_board_animation"
    bl_label = "Bake Face Board Animation"

    def execute(self, context: "Context") -> set[str]:
        if self.start_frame > self.end_frame:
            self.report({"ERROR"}, "The start frame must be less than the end frame")
            return {"CANCELLED"}

        instance = callbacks.get_active_rig_instance()
        if instance and instance.head_rig:
            channel_types = set()
            if self.bone_location:
                channel_types.add("LOCATION")
            if self.bone_rotation:
                channel_types.add("ROTATION")
            if self.bone_scale:
                channel_types.add("SCALE")

            action_name = utilities.get_action_name(
                instance=instance,
                action_name=self.action_name,
                component="head",
                prefix_component_name=self.prefix_component_name,
                prefix_instance_name=self.prefix_instance_name,
            )

            utilities.bake_face_board_to_action(
                instance=instance,
                armature_object=instance.head_rig,
                action_name=action_name,
                replace_action=self.replace_action,
                start_frame=self.start_frame,
                end_frame=self.end_frame,
                step=self.step,
                channel_types=channel_types,
                clean_curves=self.clean_curves,
                masks=self.masks,
                shape_keys=self.shape_keys,
            )
            instance.head_rig.hide_set(False)
            utilities.switch_to_pose_mode(instance.head_rig)
        return {"FINISHED"}

    @classmethod
    def poll(cls, _: "Context") -> bool:
        instance = callbacks.get_active_rig_instance()
        if not instance:
            return False
        if not instance.head_rig:
            return False
        if not instance.face_board:
            return False
        if not instance.face_board.animation_data:
            return False
        return instance.face_board.animation_data.action


class BakeComponentAnimation(BakeAnimationBase):
    """Bakes the active component action. This takes into account how the driver pose bones effect the rbf driven bones, shape key values, and texture logic mask values. Useful for rendering, simulations, etc. where rig logic evaluation is not available"""  # noqa: E501

    bl_idname = f"{ToolInfo.NAME}.bake_component_animation"
    bl_label = "Bake Component Animation"
    bl_options = {"UNDO"}

    component_type: bpy.props.StringProperty(
        default="body",
        options={"HIDDEN"},
        subtype="FILE_PATH",
    )  # pyright: ignore[reportInvalidTypeForm]

    driver_bones: bpy.props.BoolProperty(
        name="Driver Bones", default=True, description="Bakes the values of the driver bones over time"
    )  # pyright: ignore[reportInvalidTypeForm]
    driven_bones: bpy.props.BoolProperty(
        name="Driven Bones", default=True, description="Bakes the values of the RBF driven bones over time"
    )  # pyright: ignore[reportInvalidTypeForm]
    twist_bones: bpy.props.BoolProperty(
        name="Twist Bones", default=True, description="Bakes the values of the twist bones over time"
    )  # pyright: ignore[reportInvalidTypeForm]
    swing_bones: bpy.props.BoolProperty(
        name="Swing Bones", default=True, description="Bakes the values of the swing bones over time"
    )  # pyright: ignore[reportInvalidTypeForm]
    other_bones: bpy.props.BoolProperty(
        name="Other Bones",
        default=True,
        description=(
            "Bakes the values of other bones on the rig that are not explicitly categorized as "
            "driver, driven, twist, or swing bones"
        ),
    )  # pyright: ignore[reportInvalidTypeForm]

    def execute(self, context: "Context") -> set[str]:
        if self.start_frame > self.end_frame:
            self.report({"ERROR"}, "The start frame must be less than the end frame")
            return {"CANCELLED"}

        instance = callbacks.get_active_rig_instance()
        if instance and instance.body_rig and self.component_type == "body":
            channel_types = set()
            if self.bone_location:
                channel_types.add("LOCATION")
            if self.bone_rotation:
                channel_types.add("ROTATION")
            if self.bone_scale:
                channel_types.add("SCALE")

            action_name = utilities.get_action_name(
                instance=instance,
                action_name=self.action_name,
                component=self.component_type,
                prefix_component_name=self.prefix_component_name,
                prefix_instance_name=self.prefix_instance_name,
            )

            utilities.bake_body_to_action(
                instance=instance,
                armature_object=instance.body_rig,
                action_name=action_name,
                replace_action=self.replace_action,
                start_frame=self.start_frame,
                end_frame=self.end_frame,
                step=self.step,
                channel_types=channel_types,
                clean_curves=self.clean_curves,
                masks=self.masks,
                shape_keys=self.shape_keys,
                driver_bones=self.driver_bones,
                driven_bones=self.driven_bones,
                twist_bones=self.twist_bones,
                swing_bones=self.swing_bones,
                other_bones=self.other_bones,
            )
            instance.body_rig.hide_set(False)
            utilities.switch_to_pose_mode(instance.body_rig)
        return {"FINISHED"}

    @property
    def dialog_title(self) -> str:
        return f"Bake {self.component_type.capitalize()} Animation"

    def draw_extra_settings(self, layout: bpy.types.UILayout, context: "Context") -> None:
        if self.component_type == "body":
            row = layout.row()
            row.label(text="Bone Types:")
            row = layout.row()
            row.prop(self, "driver_bones")
            row = layout.row()
            row.prop(self, "driven_bones")
            row = layout.row()
            row.prop(self, "twist_bones")
            row = layout.row()
            row.prop(self, "swing_bones")
            row = layout.row()
            row.prop(self, "other_bones")

    @classmethod
    def poll(cls, _: "Context") -> bool:
        instance = callbacks.get_active_rig_instance()

        if not instance:
            return False
        if not instance.body_rig:
            return False
        # the animation may live on the body rig directly, or on a control rig (e.g. a Rigify
        # rig) that drives the body rig's bones through constraints
        has_body_action = bool(instance.body_rig.animation_data and instance.body_rig.animation_data.action)
        has_control_action = bool(
            instance.control_rig and instance.control_rig.animation_data and instance.control_rig.animation_data.action
        )
        return has_body_action or has_control_action


class ImportCharacterDna(bpy.types.Operator, importer.ImportAsset, CharacterImportProperties):
    """Import a MetaHuman character from a DNA file"""

    bl_idname = f"{ToolInfo.NAME}.import_dna"
    bl_label = "Import DNA"
    filename_ext = ".dna"

    new_instance_name: bpy.props.StringProperty(
        description="Import into a new rig instance, adding a numeric suffix if this name is taken",
        options={"HIDDEN", "SKIP_SAVE"},
    )  # pyright: ignore[reportInvalidTypeForm]

    replace_instance: bpy.props.StringProperty(
        description="Reimport into the rig instance confirmed in the duplicate prompt",
        options={"HIDDEN", "SKIP_SAVE"},
    )  # pyright: ignore[reportInvalidTypeForm]

    build_control_rig: bpy.props.BoolProperty(
        name="Control Rig",
        description="Generate and bind a control rig for the imported body",
        default=False,
        options={"SKIP_SAVE"},
    )  # pyright: ignore[reportInvalidTypeForm]

    control_rig_type: bpy.props.EnumProperty(
        name="Rig Type",
        description="Rig builder to use for this character",
        items=control_rig_integration.rig_type_items,
        options={"SKIP_SAVE"},
    )  # pyright: ignore[reportInvalidTypeForm]

    import_template_data: bpy.props.BoolProperty(
        default=False,
        options={"HIDDEN", "SKIP_SAVE"},
        description="Restore internal converter masks as editable vertex groups",
    )  # pyright: ignore[reportInvalidTypeForm]

    filter_glob: bpy.props.StringProperty(
        default="*.dna",
        options={"HIDDEN"},
        subtype="FILE_PATH",
    )  # pyright: ignore[reportInvalidTypeForm]

    @classmethod
    def description(cls, _context: "Context", properties: bpy.types.OperatorProperties) -> str:
        if properties.replace_instance:
            return f"Update the selected DNA components on {properties.replace_instance} and keep its control rig"
        if properties.new_instance_name:
            return "Create a separate rig instance with a numbered suffix"
        return cls.__doc__ or cls.bl_label

    def _build_control_rig(self, context: "Context", instance: "RigInstance", body_imported: bool) -> None:
        api = control_rig_integration.get_api(context)
        if api is None:
            return
        if not body_imported:
            self.report({"WARNING"}, "DNA imported. A body mesh and armature are required to build a control rig.")
            return
        framework = self.control_rig_type
        try:
            warning = api.build_import_control_rig(context, instance, framework)
        except (ValueError, RuntimeError) as error:
            self.report(
                {"WARNING"}, f'DNA imported. Could not build the {framework} control rig for "{instance.name}": {error}'
            )
        else:
            if warning:
                self.report({"WARNING"}, warning)

    def _fresh_instance_name(self, context: "Context", path: Path) -> str:
        """Choose a free name using the same normalization as the component lookup."""
        instances = utilities.get_addon_scene_properties(context).rig_instance_list
        base = import_instance_name(path, self.new_instance_name)
        if self.new_instance_name not in instances and base not in instances:
            return base
        suffix = 1
        while f"{base}_{suffix:03d}" in instances:
            suffix += 1
        return f"{base}_{suffix:03d}"

    def _prompt_duplicate(self, context: "Context", name: str) -> None:
        """Run either choice with the file browser settings, including the selected LODs."""
        options = {
            prop.identifier: getattr(self, prop.identifier)
            for prop in self.properties.bl_rna.properties
            if prop.identifier not in {"rna_type", "filter_glob", "replace_instance", "new_instance_name"}
            and self.properties.is_property_set(prop.identifier)
        }

        def draw(menu: bpy.types.Menu, _context: "Context") -> None:
            layout = menu.layout
            layout.operator_context = "EXEC_DEFAULT"
            replace = layout.operator(
                ImportCharacterDna.bl_idname, text=f"Replace Existing ({name})", icon="FILE_REFRESH"
            )
            replace.replace_instance = name
            layout.separator()
            create = layout.operator(ImportCharacterDna.bl_idname, text="Create New", icon="ADD")
            create.new_instance_name = name
            for key, value in options.items():
                setattr(replace, key, value)
                setattr(create, key, value)

        context.window_manager.popup_menu(draw, title="Replace existing or create new?", icon="QUESTION")

    def _requests_rig(self, file_path: Path, combined: bool, target: "RigInstance | None") -> bool:
        if not (self.build_control_rig and self.import_mesh and self.import_bones):
            return False
        if self.replace_instance and target and target.control_rig:
            return False
        from .dna_io.misc import get_dna_component_type

        return combined or importer.imports_body(
            get_dna_component_type(file_path), self.include_body, file_path.with_name("body.dna").is_file()
        )

    @staticmethod
    def _check_replacement(target: "RigInstance") -> None:
        from .dna_io import packing
        from .runtime import controller

        if any(packing.is_packed(target, kind) for kind in ("head", "body")):
            raise ValueError(f'Unpack DNA Files before reimporting "{target.name}".')
        if callbacks.is_reference_readonly(target):
            raise ValueError(f'"{target.name}" is linked. Edit its source file or choose Create New.')
        if controller.is_suspended(target):
            raise ValueError(f'Close the active editor before reimporting "{target.name}".')

    def execute(self, context: "Context") -> set[str]:
        file_path = Path(bpy.path.abspath(self.filepath))
        if not file_path.is_file():
            message = (
                f'"{file_path}" is a folder. Please select a DNA file.'
                if file_path.exists()
                else f"File not found: {file_path}"
            )
            self.report({"ERROR"}, message)
            return {"CANCELLED"}
        if file_path.suffix.lower() != ".dna":
            self.report({"ERROR"}, f'The file "{file_path}" is not a DNA file')
            return {"CANCELLED"}
        if round(context.scene.unit_settings.scale_length, 2) != 1.0:
            self.report({"ERROR"}, "The scene unit scale must be set to 1.0")
            return {"CANCELLED"}

        from .dna_io.document import document_name, is_document, materialize
        from .runtime import controller

        scene = utilities.get_addon_scene_properties(context)
        target = None
        instance_name = None
        manifest = None
        try:
            combined_path = file_path if is_document(file_path) else None
            if self.new_instance_name:
                instance_name = self._fresh_instance_name(context, file_path)
            else:
                name = import_instance_name(file_path, document_name(file_path) if combined_path else None)
                target = scene.rig_instance_list.get(name)
                if self.replace_instance and (name != self.replace_instance or target is None):
                    raise ValueError("That rig instance no longer matches this DNA file. Choose the file again.")
                if target and not self.replace_instance and self.options.is_invoke and not bpy.app.background:
                    self._prompt_duplicate(context, name)
                    return {"CANCELLED"}

            build_requested = self._requests_rig(file_path, combined_path is not None, target)
            if target:
                self._check_replacement(target)
                if build_requested and target.control_rig and control_rig_integration.get_api(context) is not None:
                    self.report(
                        {"WARNING"},
                        f'Import cancelled. "{target.name}" already has a control rig. Remove it first, or turn off '
                        "Control Rig to perform a normal DNA reimport.",
                    )
                    return {"CANCELLED"}
            if combined_path:
                manifest, partitions = materialize(combined_path)
                file_path = partitions["head"]
                instance_name = instance_name or manifest["name"]
        except (ValueError, RuntimeError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        settings = utilities.get_addon_window_manager_properties(context)
        evaluate = settings.evaluate_dependency_graph
        settings.evaluate_dependency_graph = False
        try:
            component = get_meta_human_component(
                file_path=file_path,
                properties=self.properties,  # type: ignore[arg-type]
                name=instance_name,
            )
            if target:
                # Drivers must release their original RNA objects before ingest replaces them.
                controller.release(target)
                scene.rig_instance_list_active_index = scene.rig_instance_list.find(target.name)
            body_imported = self._import_components(component, file_path, combined_path, manifest)
        finally:
            settings.evaluate_dependency_graph = evaluate
        if body_imported is None:
            return {"CANCELLED"}

        ops = utilities.get_addon_ops_module()
        ops.force_evaluate()
        if build_requested:
            self._build_control_rig(context, component.rig_instance, body_imported)
        ops.metrics_collection_consent("INVOKE_DEFAULT")
        return {"FINISHED"}

    def _import_components(
        self,
        component: CharacterComponentHead | CharacterComponentBody,
        file_path: Path,
        combined_path: Path | None,
        manifest: dict | None,
    ) -> bool | None:
        """Return whether a usable body was imported, or None if ingest failed."""
        # if the component is a head, we import the body first if the user has selected the option
        body_file = file_path.parent / "body.dna"
        body_component = component if component.component_type == "body" else None
        if component.component_type == "head" and (combined_path or self.include_body) and body_file.is_file():
            body_component = get_meta_human_component(
                file_path=body_file,
                properties=self.properties,  # type: ignore[arg-type]
                rig_instance=component.rig_instance,
            )
            valid, message = body_component.ingest()
            logger.info(f'Finished importing "{body_file}"')
            if not valid:
                self.report({"ERROR"}, message)
                return None
            self.report({"INFO"}, message)

        # now we can import the chosen .dna file
        valid, message = component.ingest()
        logger.info(f'Finished importing "{self.filepath}"')
        if not valid:
            self.report({"ERROR"}, message)
            return None
        self.report({"INFO"}, message)

        # A reimport can reuse an instance with existing meshes. Verify the body
        # produced by this import before document finalization remaps its mesh.
        body_imported = False
        if body_component is not None and body_component.component_type == "body":
            mesh = body_component.rig_instance.body_mesh
            rig = body_component.dna_importer.rig_object
            body_imported = bool(rig and rig.data.bones and mesh and mesh.parent == rig and mesh.data.vertices)

        # populate the output items based on what was imported
        from .dna_io.document import finish_import

        finish_import(
            component.rig_instance,
            combined_path,
            manifest,
            import_mesh=self.properties.import_mesh,
        )
        callbacks.update_head_output_items(None, bpy.context)  # type: ignore[arg-type]
        return body_imported

    @classmethod
    def poll(cls, _: "Context") -> bool:
        return utilities.dependencies_are_valid()


class DNA_FH_import_dna(bpy.types.FileHandler):
    bl_idname = "DNA_FH_import_dna"
    bl_label = "File handler for .dna files"
    bl_import_operator = f"{ToolInfo.NAME}.import_dna"
    bl_file_extensions = ".dna"

    @classmethod
    def poll_drop(cls, context: "Context") -> bool:
        if not utilities.dependencies_are_valid():
            return False

        return (
            context.region is not None
            and context.region.type == "WINDOW"
            and context.area is not None
            and context.area.ui_type == "VIEW_3D"
        )


class GenerateMaterial(bpy.types.Operator):
    """Generates a material for the head mesh object that you can then customize"""

    bl_idname = f"{ToolInfo.NAME}.generate_material"
    bl_label = "Generate Material"

    def execute(self, context: "Context") -> set[str]:
        head = utilities.get_active_head()
        if head and head.head_mesh_object:
            head.import_materials()
        return {"FINISHED"}

    @classmethod
    def poll(cls, _: "Context") -> bool:
        instance = callbacks.get_active_rig_instance()
        return (
            instance is not None
            and instance.head_mesh is not None
            and instance.head_material is None
            and bpy.context.mode == "OBJECT"
        )


class ForceEvaluate(bpy.types.Operator):
    """Force the rig logic to evaluate on the active rig instance"""

    bl_idname = f"{ToolInfo.NAME}.force_evaluate"
    bl_label = "Force Evaluate"

    def execute(self, context: "Context") -> set[str]:
        instance = callbacks.get_active_rig_instance()
        if callbacks.is_reference_readonly(instance):
            from .runtime import engine

            try:
                engine.release_records(instance)
                engine.adopt(instance)
                context.view_layer.update()
            except (RuntimeError, ValueError, OSError) as error:
                self.report({"ERROR"}, str(error))
                return {"CANCELLED"}
            return {"FINISHED"}

        try:
            utilities.teardown_scene()
            utilities.setup_scene()
            instance = callbacks.get_active_rig_instance()
            if instance:
                # Native driver recovery tags the affected carriers and evaluate()
                # updates the graph, even if the deform armature is hidden.
                instance.evaluate()
        except (RuntimeError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class RefreshOutputItems(bpy.types.Operator):
    """Refresh the Output items list so it reflects the current scene meshes,
    textures, and rig for the active rig instance"""

    bl_idname = f"{ToolInfo.NAME}.refresh_output_items"
    bl_label = "Refresh Output Items"

    @classmethod
    def poll(cls, _: "Context") -> bool:
        return callbacks.get_active_rig_instance() is not None

    def execute(self, context: "Context") -> set[str]:
        callbacks.update_head_output_items(None, context)  # type: ignore[arg-type]
        callbacks.update_body_output_items(None, context)  # type: ignore[arg-type]
        return {"FINISHED"}


class MapRawToGuiControls(bpy.types.Operator):
    """Backward-solve the face board from the head rig's raw controls. Maps the
    current raw control values to GUI controls via rig logic and applies the result
    to the face board control bone positions. Useful for debugging"""

    bl_idname = f"{ToolInfo.NAME}.map_raw_to_gui_controls"
    bl_label = "Map Raw to GUI Controls"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: "Context") -> set[str]:
        instance = callbacks.get_active_rig_instance()
        if not instance:
            return {"CANCELLED"}

        if callbacks.is_face_board_readonly(instance):
            self.report({"ERROR"}, "The linked face board is read-only. Use Editable Link or Append to edit controls.")
            return {"CANCELLED"}

        if callbacks.is_reference_readonly(instance, "head"):
            self.report(
                {"ERROR"},
                "Raw-to-GUI mapping is unavailable for a linked head. Edit the source .blend file or use Append.",
            )
            return {"CANCELLED"}

        if not instance.head_initialized:
            instance.head_initialize()

        if not instance.head_instance or not instance.head_manager:
            return {"CANCELLED"}

        # map the current raw controls back to the GUI controls
        instance.head_manager.mapRawToGUIControls(instance.head_instance)

        # apply the solved GUI control values to the face board bones without
        # triggering a dependency graph re-evaluation mid-write
        window_manager_properties = utilities.get_addon_window_manager_properties(context)
        window_manager_properties.evaluate_dependency_graph = False
        instance.apply_gui_controls_to_face_board()
        window_manager_properties.evaluate_dependency_graph = True

        if instance.face_board and not instance.face_board.hide_get():
            utilities.switch_to_pose_mode(instance.face_board)

        # re-evaluate so the head mesh matches the newly posed face board
        instance.evaluate()
        return {"FINISHED"}


class TestSentry(bpy.types.Operator):
    """Test the Sentry error reporting system"""

    bl_idname = f"{ToolInfo.NAME}.test_sentry"
    bl_label = "Test Sentry"

    def execute(self, context: "Context") -> set[str]:
        division_by_zero = 1 / 0  # pyright: ignore[reportUnusedVariable] # noqa: F841
        return {"FINISHED"}


class MigrateLegacyData(bpy.types.Operator):
    """Migrate legacy data to the latest format"""

    bl_idname = f"{ToolInfo.NAME}.migrate_legacy_data"
    bl_label = "Migrate Legacy Data"
    bl_options = {"REGISTER", "UNDO"}

    migrate_actions: bpy.props.BoolProperty(  # pyright: ignore[reportInvalidTypeForm]
        name="Migrate listed actions",
        default=True,
        description="Create animation copies for the new rig axes; retain the original actions",
    )
    rebuild_controls: bpy.props.BoolProperty(  # pyright: ignore[reportInvalidTypeForm]
        name="I understand: rebuild the control rig and re-bake animation",
        default=False,
        description="Temporarily back up the scene, replace the control rig and rebake action copies",
        options={"SKIP_SAVE"},
    )

    def invoke(self, context: "Context", event: bpy.types.Event) -> set[str]:
        self.rebuild_controls = False
        sources = migration.runtime_migration_sources(context)
        if migration.action_labels(sources) or any(
            migration.needs_coordinates(source) and migration.field(source, "control_rig") for source in sources
        ):
            return context.window_manager.invoke_props_dialog(self, width=620)  # pyright: ignore[reportReturnType]
        return self.execute(context)

    def draw(self, context: "Context") -> None:
        layout = self.layout
        if layout is None:
            return
        sources = migration.runtime_migration_sources(context)
        controls = [
            source
            for source in sources
            if migration.needs_coordinates(source) and migration.field(source, "control_rig")
        ]
        if controls:
            box = layout.box()
            box.label(text="A body control rig is attached", icon="ERROR")
            if all(migration.control_rebuild_available(context, source) for source in controls):
                box.label(text="The rebuild uses a temporary recovery copy and keeps the original actions.")
                box.label(text="Custom control-rig edits may be lost. This can be destructive.")
                box.prop(self, "rebuild_controls")
            else:
                box.label(text="You must remove the control rig, then run legacy migration")
                box.label(text="and rebuild the control rig.")
                box.label(text="Automatic rebuilding requires Character Control Rig and its saved builder settings.")
        actions = migration.action_labels(sources)
        if actions:
            layout.label(text="Would you also like to migrate these assigned actions?")
            box = layout.box()
            for label in actions:
                box.label(text=label, icon="ACTION")
            layout.prop(self, "migrate_actions")
            layout.label(text="Original actions are retained. Baked channels are sampled every frame.")
            if not self.migrate_actions:
                layout.label(text="Existing animation will be detached or muted on the upgraded rigs.", icon="INFO")

    def execute(self, context: "Context") -> set[str]:
        try:
            with migration.migration_recovery(context, self.report):
                migrate_type, upgraded, unchanged = migration.migrate_runtime_data(
                    context,
                    migrate_actions=self.migrate_actions,
                    rebuild_controls=self.rebuild_controls,
                )
        except (RuntimeError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        if migrate_type != "default" or upgraded:
            self.report(
                {"INFO"},
                f"Migrated rig data; upgraded {upgraded} runtime(s), {unchanged} unchanged. "
                "Save the .blend file before appending or linking it.",
            )
        else:
            self.report({"INFO"}, f"No migration needed; {unchanged} instance(s) unchanged.")
        return {"FINISHED"}


class OpenMigrationRecovery(bpy.types.Operator):
    """Open the temporary scene captured before the failed migration"""

    bl_idname = f"{ToolInfo.NAME}.open_migration_recovery"
    bl_label = "Open Recovery Copy…"
    bl_options = {"INTERNAL"}

    def invoke(self, context: "Context", event: bpy.types.Event) -> set[str]:
        return context.window_manager.invoke_props_dialog(  # pyright: ignore[reportReturnType]
            self, title="Open the pre-migration scene?", confirm_text="Open Copy", cancel_default=True, width=430
        )

    def draw(self, context: "Context") -> None:
        if self.layout:
            self.layout.label(text="This discards edits made since migration began.", icon="ERROR")
            self.layout.label(text="Use Save As to keep the recovered file outside the temporary folder.")

    def execute(self, context: "Context") -> set[str]:
        path = migration.recovery_file(context.scene)
        if not path or not path.is_file():
            self.report({"ERROR"}, "The temporary recovery copy is no longer available.")
            return {"CANCELLED"}
        return bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)


class TopologyTypeExportConfirmation:
    """Confirm differing component types before starting an overwrite export."""

    _pending_topology_confirmation: tuple | None = None

    def invoke(self, context: "Context", event: bpy.types.Event) -> set[str]:
        self._pending_topology_confirmation = None
        return self.execute(context)

    def cancel(self, context: "Context") -> None:
        self._pending_topology_confirmation = None

    def _confirm_topology_types(self, context: "Context", instance: "RigInstance | None") -> set[str] | None:
        from .dna_io import mesh_data

        if not instance or instance.output.method != "overwrite" or not instance.head_mesh or not instance.body_mesh:
            self._pending_topology_confirmation = None
            return None
        names = []
        for kind in ("head", "body"):
            name = getattr(instance.output, f"{kind}_topology_type").strip()
            if not name:
                name = mesh_data.type_name(instance.component(kind).dna_reader, kind)
            names.append(name)
        # Missing types retain the component-specific validation error.
        if not all(names) or names[0] == names[1]:
            self._pending_topology_confirmation = None
            return None
        signature = (instance.as_pointer(), *names)
        if self._pending_topology_confirmation == signature:
            # Blender calls execute again only after the dialog is confirmed.
            # Consume the confirmation so it cannot authorize a later export.
            self._pending_topology_confirmation = None
            return None
        if bpy.app.background:
            self.report({"ERROR"}, "Head and Body have different Topology Types. Confirm the export in Blender's UI.")
            return {"CANCELLED"}
        self._pending_topology_confirmation = signature
        return context.window_manager.invoke_props_dialog(  # pyright: ignore[reportReturnType]
            self, title="Different Topology Types", confirm_text="Export Anyway", cancel_default=True, width=500
        )

    def draw(self, context: "Context") -> None:
        if not self.layout or not self._pending_topology_confirmation:
            return
        _, head, body = self._pending_topology_confirmation
        self.layout.label(text="Head and Body have different Topology Types.", icon="ERROR")
        self.layout.label(text=f"Head: {head}")
        self.layout.label(text=f"Body: {body}")
        self.layout.separator()
        self.layout.label(text="Export with these different types, or cancel to correct them.")


class SendToMetaHumanCreator(TopologyTypeExportConfirmation, bpy.types.Operator):
    """Exports the DNA head and body components, as well as, textures in a format supported by MetaHuman Creator."""

    bl_idname = f"{ToolInfo.NAME}.send_to_meta_human_creator"
    bl_label = "Send to MetaHuman Creator"

    def execute(self, context: "Context") -> set[str]:
        instance = callbacks.get_active_rig_instance()
        confirmation = self._confirm_topology_types(context, instance)
        if confirmation is not None:
            return confirmation
        if instance:
            # store the current auto evaluate settings
            auto_evaluate_head = instance.auto_evaluate_head
            auto_evaluate_body = instance.auto_evaluate_body

            # disable auto evaluate while we are exporting
            instance.auto_evaluate_head = False
            instance.auto_evaluate_body = False

            current_context = utilities.get_current_context()

            for attribute_name in ["head_mesh", "head_rig", "body_mesh", "body_rig"]:
                if not getattr(instance, attribute_name):
                    self.report(
                        {"ERROR"},
                        (
                            f"No {attribute_name} set on the active instance. Please ensure you have a "
                            "head and body mesh and rig set before sending to MetaHuman Creator."
                        ),
                    )
                    return {"CANCELLED"}

            if not bpy.path.abspath(instance.output.folder_path) and not bpy.data.filepath:
                self.report({"ERROR"}, "File must be saved to use a relative path")
                return {"CANCELLED"}

            head = utilities.get_active_head()
            body = utilities.get_active_body()
            if not head or not body:
                self.report(
                    {"ERROR"},
                    "No active instance found. Please select an instance from the list under the RigLogic panel.",
                )
                return {"CANCELLED"}

            last_component: CharacterComponentBase = None  # pyright: ignore[reportAssignmentType]
            # Export the body first so the head can conform its neck edge loop onto
            # the freshly-written body DNA. Auto LOD propagation regenerates each
            # component's lower-LOD meshes independently, so the head must snap to the
            # body that is actually written (not the imported template) for the neck
            # seam to line up across every LOD in the exported files.
            output_folder = Path(bpy.path.abspath(instance.output.folder_path))

            # Build every component's exporter up front so all validations can run
            # before any DNA is written -- otherwise a later component's validation
            # (and its fix dialog) would only surface after an earlier component had
            # already been exported to disk.
            component_exporters: list[tuple[object, DNAExporter]] = []
            for component in [body, head]:
                seam_reference_dna_path = None
                if component.component_type == "head":
                    seam_reference_dna_path = str(output_folder / "body.dna")

                dna_io_instance: DNAExporter = None  # type: ignore[assignment]
                if instance.output.method == "calibrate":
                    dna_io_instance = DNACalibrator(
                        instance=instance,
                        linear_modifier=component.linear_modifier,
                        file_name=f"{component.component_type}.dna",
                        component_type=component.component_type,
                        normals=instance.output.export_normals,
                        seam_reference_dna_path=seam_reference_dna_path,
                    )
                elif instance.output.method == "overwrite":
                    dna_io_instance = DNAExporter(
                        instance=instance,
                        linear_modifier=component.linear_modifier,
                        file_name=f"{component.component_type}.dna",
                        component_type=component.component_type,
                        normals=instance.output.export_normals,
                    )
                component_exporters.append((component, dna_io_instance))

            # Phase 1: validate every component before writing anything to disk.
            for _component, dna_io_instance in component_exporters:
                valid, title, message, fix = dna_io_instance.validate_scene()
                if not valid:
                    utilities.report_error_panel(title=title, message=message, fix=fix, width=500)
                    return {"CANCELLED"}

            # Phase 2: all validations passed -- export each component.
            for component, dna_io_instance in component_exporters:
                valid, title, message, fix = dna_io_instance.run()
                if not valid:
                    utilities.report_error_panel(title=title, message=message, fix=fix, width=500)
                    return {"CANCELLED"}
                self.report({"INFO"}, message)

                last_component = component  # pyright: ignore[reportAssignmentType]

            # write a manifest file to the output folder similar to the MetaHuman Creator DCC export
            if last_component:
                last_component.write_export_manifest()
                ops = utilities.get_addon_ops_module()
                ops.force_evaluate()

            utilities.set_context(current_context)

            # restore the auto evaluate settings
            instance.auto_evaluate_head = auto_evaluate_head
            instance.auto_evaluate_body = auto_evaluate_body

        return {"FINISHED"}


class ExportSelectedComponent(TopologyTypeExportConfirmation, bpy.types.Operator):
    """Export only the selected component to a single DNA file. No textures or supporting files will be exported."""

    bl_idname = f"{ToolInfo.NAME}.export_selected_component"
    bl_label = "Export Selected Component"

    def execute(self, context: "Context") -> set[str]:
        instance = callbacks.get_active_rig_instance()
        confirmation = self._confirm_topology_types(context, instance)
        if confirmation is not None:
            return confirmation
        if not instance:
            self.report(
                {"ERROR"},
                "No active rig instance found. Please select an instance from the list under the Rig Instance panel.",
            )
            return {"CANCELLED"}

        current_context = utilities.get_current_context()
        component = None
        if instance.editor_component == "head":
            component = utilities.get_active_head()
        elif instance.editor_component == "body":
            component = utilities.get_active_body()

        if component:
            if not bpy.path.abspath(instance.output.folder_path) and not bpy.data.filepath:
                self.report({"ERROR"}, "File must be saved to use a relative path")
                return {"CANCELLED"}

            if not component.dna_reader:
                self.report(
                    {"ERROR"},
                    f'The {component.component_type} DNA file "{component.dna_file_path}" could not be read. '
                    "Please re-select it under the Rig Instance panel.",
                )
                return {"CANCELLED"}

            dna_io_instance: DNAExporter = None  # type: ignore[assignment]
            if instance.output.method == "calibrate":
                # When re-exporting only the head, conform its neck seam onto a body
                # DNA already present in the output folder (so it matches the body the
                # user previously exported); otherwise fall back to the imported body.
                seam_reference_dna_path = None
                if component.component_type == "head":
                    body_dna_path = Path(bpy.path.abspath(instance.output.folder_path)) / "body.dna"
                    if body_dna_path.exists():
                        seam_reference_dna_path = str(body_dna_path)

                dna_io_instance = DNACalibrator(
                    instance=instance,
                    linear_modifier=component.linear_modifier,
                    file_name=f"{component.component_type}.dna",
                    component_type=component.component_type,
                    textures=False,
                    normals=instance.output.export_normals,
                    seam_reference_dna_path=seam_reference_dna_path,
                )
            elif instance.output.method == "overwrite":
                dna_io_instance = DNAExporter(
                    instance=instance,
                    linear_modifier=component.linear_modifier,
                    file_name=f"{component.component_type}.dna",
                    component_type=component.component_type,
                    textures=False,
                    normals=instance.output.export_normals,
                )

            valid, title, message, fix = dna_io_instance.run()
            ops = utilities.get_addon_ops_module()
            ops.force_evaluate()

            if not valid:
                utilities.report_error_panel(title=title, message=message, fix=fix, width=300)
                return {"CANCELLED"}
            self.report({"INFO"}, message)

        utilities.set_context(current_context)

        return {"FINISHED"}


class ReportError(bpy.types.Operator):
    bl_idname = f"{ToolInfo.NAME}.report_error"
    bl_label = "Error"

    message: bpy.props.StringProperty(default="")  # pyright: ignore[reportInvalidTypeForm]

    def execute(self, context: "Context") -> set[str]:
        self.report({"ERROR"}, self.message)
        return {"CANCELLED"}


class ReportErrorWithFix(bpy.types.Operator):
    """Reports and error message to the user with a optional fix"""

    bl_idname = f"{ToolInfo.NAME}.report_error_with_fix"
    bl_label = "Error"

    title: bpy.props.StringProperty(default="")  # pyright: ignore[reportInvalidTypeForm]
    message: bpy.props.StringProperty(default="")  # pyright: ignore[reportInvalidTypeForm]
    width: bpy.props.IntProperty(default=300)  # pyright: ignore[reportInvalidTypeForm]

    def execute(self, context: "Context") -> set[str]:
        addon_window_manager_properties = utilities.get_addon_window_manager_properties(context)
        fix = addon_window_manager_properties.errors.get(self.title, {}).get("fix", None)
        if fix:
            fix()
        return {"FINISHED"}

    def invoke(self, context: "Context", event: bpy.types.Event) -> set[str] | None:
        wm = context.window_manager
        if not wm:
            return None

        addon_window_manager_properties = utilities.get_addon_window_manager_properties(context)
        fix = addon_window_manager_properties.errors.get(self.title, {}).get("fix", None)
        return wm.invoke_props_dialog(self, confirm_text="Fix" if fix else "OK", cancel_default=False, width=self.width)  # type: ignore[return-value]

    def draw(self, context: "Context"):
        if not self.layout:
            return

        for line in self.title.split("\n"):
            row = self.layout.row()
            row.scale_y = 1.5
            row.label(text=line)
        for line in self.message.split("\n"):
            row = self.layout.row()
            row.alert = True
            row.label(text=line)


class MetricsCollectionConsent(bpy.types.Operator):
    """Tell the user that we collect metrics and ask for their consent"""

    bl_idname = f"{ToolInfo.NAME}.metrics_collection_consent"
    bl_label = "Character DNA Addon Metrics"

    def execute(self, context: "Context") -> set[str]:
        addon_preferences = utilities.get_addon_preferences()
        if not addon_preferences:
            return {"CANCELLED"}
        addon_preferences.metrics_collection = True
        utilities.init_sentry()
        ops = utilities.get_addon_ops_module()
        ops.force_evaluate()
        return {"FINISHED"}

    def invoke(self, context: "Context", event: bpy.types.Event) -> set[str] | None:
        wm = context.window_manager
        if not wm:
            return None

        addon_preferences = utilities.get_addon_preferences()
        if not addon_preferences:
            return {"CANCELLED"}

        current_timestamp = datetime.now(UTC).timestamp()

        if addon_preferences.metrics_collection:
            utilities.init_sentry()
            return {"FINISHED"}

        if bpy.app.online_access and addon_preferences.next_metrics_consent_timestamp < current_timestamp:
            return wm.invoke_props_dialog(self, confirm_text="Allow", cancel_default=False, width=500)  # type: ignore[return-value]
        if bpy.app.online_access and addon_preferences.metrics_collection:
            utilities.init_sentry()

        return {"FINISHED"}

    def cancel(self, context: "Context") -> None:
        addon_preferences = utilities.get_addon_preferences()
        if not addon_preferences:
            return
        # wait 30 days before asking again
        addon_preferences.next_metrics_consent_timestamp = (datetime.now(UTC) + timedelta(days=30)).timestamp()
        addon_preferences.metrics_collection = False
        ops = utilities.get_addon_ops_module()
        ops.force_evaluate()

    def draw(self, context: "Context"):
        if not self.layout:
            return

        row = self.layout.row()
        row.label(text="We collect anonymous metrics and bug reports to help improve the Character DNA addon.")
        row = self.layout.row()
        row.label(text="No personal data is collected.")
        row = self.layout.row()
        row.label(text="Will you allow us to collect bug reports?")
        row.operator("wm.url_open", text="", icon="URL").url = ToolInfo.METRICS_COLLECTION_AGREEMENT


class DuplicateRigInstance(bpy.types.Operator):
    """Duplicate the active Rig Instance. This copies all it's associated data and offsets it to the right"""

    bl_idname = f"{ToolInfo.NAME}.duplicate_rig_instance"
    bl_label = "Duplicate Rig Instance"
    bl_options = {"REGISTER", "UNDO"}

    new_name: bpy.props.StringProperty(
        name="New Name",
        default="",
        get=callbacks.get_copied_rig_instance_name,
        set=callbacks.set_copied_rig_instance_name,
    )  # pyright: ignore[reportInvalidTypeForm]
    new_folder: bpy.props.StringProperty(
        name="New Output Folder", default="", subtype="DIR_PATH", options={"PATH_SUPPORTS_BLEND_RELATIVE"}
    )  # pyright: ignore[reportInvalidTypeForm]
    copy_face_board: bpy.props.BoolProperty(
        name="Copy Face Board",
        description=(
            "Whether to copy the face board to the new rig instance. Otherwise, the new rig instance will "
            "reference the original rig instance's face board"
        ),
        default=True,
    )  # pyright: ignore[reportInvalidTypeForm]

    from .runtime.controller import native_scene_operation

    def _packed_conflict(self, context: "Context", instance: "RigInstance", new_folder: Path) -> str:
        from .dna_io import document, packing

        existing = utilities.get_addon_scene_properties(context).rig_instance_list.get(self.new_name)
        if existing and any(packing.is_packed(existing, kind) for kind in document.PARTITIONS):
            return "Choose a different name to avoid replacing a packed character."
        for kind in document.PARTITIONS:
            if packing.is_packed(instance, kind):
                source = Path(packing.original_path(instance, kind)).resolve()
                destination = (new_folder / self.new_name / f"{kind}.dna").resolve()
                if destination == source or packing.is_working_path(destination):
                    return "Choose a different folder to avoid overwriting the source DNA."
                try:
                    document.validate_write(Path(bpy.path.abspath(instance.component(kind).dna_file_path)))
                except (ValueError, OSError) as error:
                    return str(error)
        return ""

    def execute(self, context: "Context") -> set[str]:
        instance = callbacks.get_active_rig_instance()
        if instance is None:
            self.report({"ERROR"}, "Select a rig instance to duplicate.")
            return {"CANCELLED"}
        if instance.get("reference_mode") in {"LINK", "EDITABLE_LINK"}:
            self.report(
                {"ERROR"}, "Linked characters cannot be duplicated. Append the character from its source file first."
            )
            return {"CANCELLED"}

        new_folder = Path(bpy.path.abspath(self.new_folder))
        if not bpy.path.abspath(self.new_folder) and not bpy.data.filepath:
            self.report({"ERROR"}, "File must be saved to use a relative path")
            return {"CANCELLED"}
        if not self.new_name:
            self.report({"ERROR"}, "You must set a new name.")
            return {"CANCELLED"}
        if not self.new_folder:
            self.report({"ERROR"}, "You must set an output folder.")
            return {"CANCELLED"}
        if not new_folder.exists():
            self.report({"ERROR"}, f"Folder not found: {new_folder}")
            return {"CANCELLED"}

        if conflict := self._packed_conflict(context, instance, new_folder):
            self.report({"ERROR"}, conflict)
            return {"CANCELLED"}

        return self._duplicate(context)

    @native_scene_operation
    def _duplicate(self, context: "Context") -> set[str]:  # noqa: PLR0912, PLR0915
        new_folder = Path(bpy.path.abspath(self.new_folder))
        instance = callbacks.get_active_rig_instance()
        addon_scene_properties = utilities.get_addon_scene_properties(context)
        if instance:
            # Cache instance name before the loop because CollectionProperty.add() can
            # invalidate all existing Python wrappers to items in the collection, causing
            # access violations when reading properties from the stale reference.
            instance_name = instance.name

            def copy_name(obj: bpy.types.Object) -> str:
                # Combined files use detached DNA_working_* views. The copy
                # helpers remove any existing object with the target name.
                name = obj.get("dna_source_name", obj.name)
                result = utilities.replace_instance_prefix(name, instance_name, self.new_name)
                return f"{self.new_name}_{name}" if result == name else result

            for component_type, mesh_object, rig_object in [
                ("body", instance.body_mesh, instance.body_rig),
                ("head", instance.head_mesh, instance.head_rig),
            ]:
                if mesh_object and rig_object:
                    # Re-fetch instance at the start of each iteration since a previous
                    # iteration's .add() may have invalidated the Python wrapper.
                    instance = addon_scene_properties.rig_instance_list.get(instance_name)
                    if not instance:
                        break
                    new_mesh_object = utilities.copy_mesh(
                        mesh_object=mesh_object,
                        new_mesh_name=copy_name(mesh_object),
                        modifiers=False,
                        materials=True,
                    )
                    new_rig_object = utilities.copy_armature(
                        armature_object=rig_object,
                        new_armature_name=copy_name(rig_object),
                    )
                    # move the new rig to the right collection
                    utilities.move_to_collection(
                        scene_objects=[new_mesh_object], collection_name=f"{self.new_name}_lod0", exclusively=True
                    )
                    # move the new rig to the right collection
                    utilities.move_to_collection(
                        scene_objects=[new_rig_object], collection_name=self.new_name, exclusively=True
                    )

                    # duplicate the mesh materials
                    new_mesh_material = utilities.copy_materials(
                        mesh_object=new_mesh_object,
                        old_prefix=instance.name,
                        new_prefix=self.new_name,
                        new_folder=new_folder / self.new_name,
                    )
                    # duplicate the texture logic node
                    if new_mesh_material:
                        texture_logic_node = getattr(callbacks, f"get_{component_type}_texture_logic_node")(
                            new_mesh_material
                        )
                        if texture_logic_node and texture_logic_node.node_tree:
                            node_name_constant = getattr(constants, f"{component_type.upper()}_TEXTURE_LOGIC_NODE_NAME")
                            new_name = f"{self.new_name}_{node_name_constant}"
                            texture_logic_node.label = new_name
                            texture_logic_node_tree_copy = texture_logic_node.node_tree.copy()
                            texture_logic_node_tree_copy.name = new_name
                            texture_logic_node.node_tree = texture_logic_node_tree_copy

                    # match the hide state of the original
                    if mesh_object.name in context.view_layer.objects:
                        new_mesh_object.hide_set(mesh_object.hide_get())
                    new_rig_object.hide_set(rig_object.hide_get())

                    # assign the rig to the duplicated mesh
                    modifier = new_mesh_object.modifiers.new(name="Armature", type="ARMATURE")
                    modifier.object = new_rig_object
                    new_mesh_object.parent = new_rig_object

                    # now we need to duplicate the output items
                    for item in getattr(instance.output, f"{component_type}_item_list"):
                        if item.scene_object and item.scene_object.type == "MESH":
                            if item.scene_object == mesh_object:
                                continue

                            new_extra_mesh_object = utilities.copy_mesh(
                                mesh_object=item.scene_object,
                                new_mesh_name=copy_name(item.scene_object),
                                modifiers=False,
                                materials=True,
                            )

                            lod_index = utilities.get_lod_index(new_extra_mesh_object.name)
                            if lod_index == -1:
                                lod_index = 0

                            # move the new mesh to the right collection
                            utilities.move_to_collection(
                                scene_objects=[new_extra_mesh_object],
                                collection_name=f"{self.new_name}_lod{lod_index}",
                                exclusively=True,
                            )
                            main_collection = bpy.data.collections.get(self.new_name)
                            lod_collection = bpy.data.collections.get(f"{self.new_name}_lod{lod_index}")
                            if main_collection and lod_collection and bpy.context.scene:
                                # unlink the lod collection from the scene collection if it exists
                                if lod_collection in bpy.context.scene.collection.children.values():
                                    bpy.context.scene.collection.children.unlink(lod_collection)
                                # link the lod collection to the main collection if it is not already linked
                                if lod_collection not in main_collection.children.values():
                                    main_collection.children.link(lod_collection)

                            # assign the rig to the duplicated extra mesh
                            modifier = new_extra_mesh_object.modifiers.new(name="Armature", type="ARMATURE")
                            modifier.object = new_rig_object
                            new_extra_mesh_object.parent = new_rig_object

                            # match the hide state of the original
                            if item.scene_object.name in context.view_layer.objects:
                                new_extra_mesh_object.hide_set(item.scene_object.hide_get())
                            new_extra_mesh_object.hide_viewport = item.scene_object.hide_viewport

                            # duplicate the extra mesh's materials
                            utilities.copy_materials(
                                mesh_object=new_extra_mesh_object,
                                old_prefix=instance.name,
                                new_prefix=self.new_name,
                                new_folder=new_folder / self.new_name,
                            )

                    # move the duplicated rig to the right of the last mesh
                    last_instance = addon_scene_properties.rig_instance_list[-1]

                    if component_type == "body":
                        new_rig_object.location.x = utilities.get_bounding_box_left_x(last_instance.body_mesh) - (
                            utilities.get_bounding_box_width(last_instance.body_mesh) / 2
                        )

                    if component_type == "head" and last_instance.body_rig:
                        # Align the head rig with the body rig if it exists
                        body_object_head_bone = last_instance.body_rig.pose.bones.get("head")
                        head_object_head_bone = new_rig_object.pose.bones.get("head")
                        if body_object_head_bone and head_object_head_bone:
                            # get the location of the body head bone and the head head bone in world space
                            body_head_location = (
                                body_object_head_bone.id_data.matrix_world @ body_object_head_bone.matrix
                            ).to_translation()
                            head_head_location = (
                                head_object_head_bone.id_data.matrix_world @ head_object_head_bone.matrix
                            ).to_translation()
                            delta = body_head_location - head_head_location
                            # move the head rig object to align with the body rig head bone
                            new_rig_object.location += delta

                    # otherwise move it to the right of the last instance's head mesh
                    elif component_type == "head":
                        new_rig_object.location.x = utilities.get_bounding_box_left_x(last_instance.head_mesh) - (
                            utilities.get_bounding_box_width(last_instance.head_mesh) / 2
                        )

                    new_dna_file_path = new_folder / self.new_name / f"{component_type}.dna"
                    new_dna_file_path.parent.mkdir(parents=True, exist_ok=True)
                    if (
                        component_type == "head"
                        and instance.head_dna_file_path
                        and Path(bpy.path.abspath(instance.head_dna_file_path)).exists()
                    ):
                        shutil.copy(bpy.path.abspath(instance.head_dna_file_path), new_dna_file_path)
                    if (
                        component_type == "body"
                        and instance.body_dna_file_path
                        and Path(bpy.path.abspath(instance.body_dna_file_path)).exists()
                    ):
                        shutil.copy(bpy.path.abspath(instance.body_dna_file_path), new_dna_file_path)

                    # add the duplicated instance to the list if it doesn't already exist
                    for _rig_instance in addon_scene_properties.rig_instance_list:
                        if _rig_instance.name == self.new_name:
                            new_instance: "RigInstance" = _rig_instance  # noqa: UP037
                            break
                    else:
                        new_instance: "RigInstance" = addon_scene_properties.rig_instance_list.add()  # noqa: UP037

                    instance = addon_scene_properties.rig_instance_list[instance_name]

                    # now set the values on the instance
                    new_instance.name = self.new_name
                    setattr(new_instance, f"{component_type}_dna_file_path", str(new_dna_file_path))
                    new_instance.view_options.active_lod = instance.view_options.active_lod
                    new_instance.view_options.active_material_preview = instance.view_options.active_material_preview
                    new_instance.face_board = instance.face_board
                    setattr(new_instance, f"{component_type}_mesh", new_mesh_object)
                    setattr(new_instance, f"{component_type}_rig", new_rig_object)
                    setattr(new_instance, f"{component_type}_material", new_mesh_material)
                    new_instance.output.folder_path = self.new_folder

                    # set the new instance as the active one
                    addon_scene_properties.rig_instance_list_active_index = (
                        len(addon_scene_properties.rig_instance_list) - 1
                    )

                    # Duplicate the face board if copy_face_board is enabled
                    if component_type == "head" and self.copy_face_board:
                        new_face_board = utilities.duplicate_face_board(name=self.new_name)
                        # switch to pose mode on the face gui object
                        if new_face_board and bpy.context.view_layer:
                            bpy.context.view_layer.objects.active = new_face_board
                            utilities.position_face_board(
                                head_mesh_object=new_instance.head_mesh,
                                head_rig_object=new_instance.head_rig,
                                face_board_object=new_face_board,
                            )
                            utilities.move_to_collection(
                                scene_objects=[new_face_board], collection_name=self.new_name, exclusively=True
                            )
                            utilities.switch_to_pose_mode(new_face_board)
                            # constrain the face board to the head rig
                            utilities.constrain_face_board_to_head(
                                face_board_object=new_face_board,
                                head_rig_object=new_instance.head_rig,
                                body_rig_object=new_instance.body_rig,
                                bone_name="CTRL_faceGUI",
                            )
                            utilities.constrain_face_board_to_head(
                                face_board_object=new_face_board,
                                head_rig_object=new_instance.head_rig,
                                body_rig_object=new_instance.body_rig,
                                bone_name="CTRL_C_eyesAim",
                            )
                            # Assign the new face board to the new instance
                            new_instance.face_board = new_face_board

                    if component_type == "head":
                        # constrain the head rig to the body rig with a copy transforms constraint
                        utilities.constrain_head_to_body(new_instance)

        # notify all handlers that the rig instance list has been updated
        utilities.notify_rig_instances_changed(addon_scene_properties.rig_instance_list.get(self.new_name))
        return {"FINISHED"}

    def invoke(self, context: "Context", event: bpy.types.Event) -> set[str] | None:
        return context.window_manager.invoke_props_dialog(self, width=450)  # type: ignore[return-value]

    @classmethod
    def poll(cls, _: "Context") -> bool:
        return callbacks.get_active_rig_instance() is not None

    def draw(self, context: "Context"):
        if not self.layout:
            return

        self.layout.prop(self, "new_name")
        self.layout.prop(self, "new_folder")
        self.layout.prop(self, "copy_face_board")


class AddHeadTextureLogicNode(bpy.types.Operator):
    """Add a new Rig Logic Texture Node to the active material. This is used to control the wrinkle map blending on Metahuman faces"""  # noqa: E501

    bl_idname = f"{ToolInfo.NAME}.add_head_texture_logic_node"
    bl_label = "Add Rig Logic Texture Node"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def get_active_material(cls, context: "Context") -> bpy.types.Material | None:
        space = context.space_data
        if space and space.type == "NODE_EDITOR":
            node_tree = space.node_tree  # type: ignore[attr-defined]
            for material in bpy.data.materials:
                if material.node_tree == node_tree:
                    return material
        return None

    @staticmethod
    def get_material_instance(context: "Context", material: bpy.types.Material) -> "RigInstance | None":
        """Resolve the edited material even when the Shader Editor is pinned to another rig."""
        properties = utilities.get_addon_scene_properties(context)
        if not properties:
            return None
        instances = properties.rig_instance_list
        obj = context.active_object
        if obj and obj.type == "MESH" and any(slot.material == material for slot in obj.material_slots):
            armature = obj.find_armature()
            for instance in instances:
                if instance.head_mesh == obj or (armature and instance.head_rig == armature):
                    return instance
        for instance in instances:
            if material in (instance.head_material, instance.body_material) or (
                instance.head_mesh and any(slot.material == material for slot in instance.head_mesh.material_slots)
            ):
                return instance
        # A pinned shader may belong to a lower LOD with its own material.
        rigs = {
            obj.find_armature()
            for obj in context.scene.objects
            if obj.type == "MESH" and any(slot.material == material for slot in obj.material_slots)
        }
        for instance in instances:
            if instance.head_rig and instance.head_rig in rigs:
                return instance
        return callbacks.get_active_rig_instance()

    @classmethod
    def poll(cls, context: "Context") -> bool | None:
        space = context.space_data
        node_tree = getattr(space, "node_tree", None)
        if node_tree and node_tree.type == "SHADER":
            active_material = cls.get_active_material(context)
            if not active_material:
                return False

            return bool(not callbacks.get_head_texture_logic_node(active_material))
        return None

    def execute(self, context: "Context") -> set[str]:
        from .runtime.controller import sync_material_drivers

        space = context.space_data
        node_tree = space.node_tree  # type: ignore[attr-defined]
        cursor_location = space.cursor_location  # type: ignore[attr-defined]

        active_material = self.get_active_material(context)
        if not active_material:
            self.report({"ERROR"}, "Could not find the active material")
            return {"CANCELLED"}

        instance = self.get_material_instance(context, active_material)
        atlas = utilities.head_mask_atlas(instance)
        texture_logic_node = utilities.import_head_texture_logic_node(atlas.topology_type)
        if not texture_logic_node:
            self.report({"ERROR"}, "Could not import the Texture Logic Node")
            return {"CANCELLED"}

        utilities.setup_texture_logic_node_groups("head", texture_logic_node, atlas.path)
        node = node_tree.nodes.new(type="ShaderNodeGroup")
        node.name = f"{active_material.name}_{HEAD_TEXTURE_LOGIC_NODE_NAME}"
        node.label = f"{active_material.name} {HEAD_TEXTURE_LOGIC_NODE_LABEL}"
        node.node_tree = texture_logic_node
        node.location = cursor_location

        # The topology lookup may fall back to an active rig. Driver ownership
        # comes only from an explicit component material assignment.
        for scene in bpy.data.scenes:
            properties = getattr(scene, ToolInfo.NAME, None)
            for owner in getattr(properties, "rig_instance_list", ()):
                for component in ("head", "body"):
                    if getattr(owner, f"{component}_material") == active_material:
                        sync_material_drivers(owner, component)

        return {"FINISHED"}


class UpgradeHeadTextureLogic(bpy.types.Operator):
    """Update the Normal Format menu on the selected head shader"""

    bl_idname = f"{ToolInfo.NAME}.upgrade_head_texture_logic"
    bl_label = "Upgrade Head Texture Logic"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: "Context") -> bool:
        node = getattr(context, "active_node", None)
        if not isinstance(node, bpy.types.ShaderNodeGroup) or not node.node_tree:
            return False
        if not node.id_data.is_editable or node.id_data.override_library or not can_upgrade_head_shader(node.node_tree):
            cls.poll_message_set("Select a local head shader with its original conversion or earlier format menu")
            return False
        return True

    def execute(self, context: "Context") -> set[str]:
        upgrade_head_shader_node(context.active_node)
        return {"FINISHED"}


class UILIST_ADDON_PREFERENCES_OT_extra_dna_entry_remove(GenericUIListOperator, bpy.types.Operator):
    """Remove the selected entry from the list"""

    bl_idname = f"{ToolInfo.NAME}.addon_preferences_extra_dna_entry_remove"
    bl_label = "Remove Selected Entry"

    def execute(self, context: "Context") -> set[str]:
        addon_preferences = utilities.get_addon_preferences()
        if not addon_preferences:
            return {"CANCELLED"}
        my_list = addon_preferences.extra_dna_folder_list
        active_index = addon_preferences.extra_dna_folder_list_active_index
        my_list.remove(active_index)
        to_index = min(active_index, len(my_list) - 1)
        addon_preferences.extra_dna_folder_list_active_index = to_index
        return {"FINISHED"}


class UILIST_ADDON_PREFERENCES_OT_extra_dna_entry_add(GenericUIListOperator, bpy.types.Operator):
    """Add an entry to the list after the current active item"""

    bl_idname = f"{ToolInfo.NAME}.addon_preferences_extra_dna_entry_add"
    bl_label = "Add Entry"

    def execute(self, context: "Context") -> set[str]:
        addon_preferences = utilities.get_addon_preferences()
        if not addon_preferences:
            return {"CANCELLED"}
        my_list = addon_preferences.extra_dna_folder_list
        active_index = addon_preferences.extra_dna_folder_list_active_index
        to_index = min(len(my_list), active_index + 1)
        my_list.add()
        my_list.move(len(my_list) - 1, to_index)
        addon_preferences.extra_dna_folder_list_active_index = to_index
        return {"FINISHED"}


class FaceBoardSearchPose(bpy.types.Operator):
    """Search face poses by name and set the current pose"""

    bl_idname = f"{ToolInfo.NAME}.face_board_search_pose"
    bl_label = "Search Poses"
    bl_property = "pose_enum"
    bl_options = {"INTERNAL"}

    pose_enum: bpy.props.EnumProperty(
        name="Pose",
        description="The face pose to set",
        items=callbacks.get_face_pose_search_items,  # type: ignore[arg-type]
    )  # pyright: ignore[reportInvalidTypeForm]

    def execute(self, context: "Context") -> set[str]:
        addon_scene_properties = utilities.get_addon_scene_properties(context)
        addon_scene_properties.face_board.face_pose_previews = self.pose_enum
        return {"FINISHED"}

    def invoke(self, context: "Context", event: "bpy.types.Event") -> set[str]:
        context.window_manager.invoke_search_popup(self)
        return {"FINISHED"}


class UILIST_RIG_INSTANCE_OT_entry_remove(GenericUIListOperator, bpy.types.Operator):
    """Remove the selected entry from the list"""

    bl_idname = f"{ToolInfo.NAME}.rig_instance_entry_remove"
    bl_label = "Remove Selected Entry"

    delete_associated_data: bpy.props.BoolProperty(
        name="Delete All Associated Data",
        description="Delete all associated objects and collections linked to this rig instance",
        default=True,
    )  # pyright: ignore[reportInvalidTypeForm]

    apply_mesh_shape: bpy.props.BoolProperty(
        name="Apply Mesh Shape and Delete Other Data",
        description="Bake the current LOD mesh shapes, remove rig data, and move the meshes to the scene collection",
        default=False,
    )  # pyright: ignore[reportInvalidTypeForm]

    @staticmethod
    def _associated_data(
        instance: "RigInstance",
    ) -> tuple[list[bpy.types.Collection], set[bpy.types.Object], set[bpy.types.Image]]:
        objects = set()
        images = set()
        if reference.has_reference_root(instance):
            root = instance.get_root_collection()
            collections = [root] if root else []
        else:
            collections = []
            for component_type in ("body", "head"):
                for item in getattr(instance.output, f"{component_type}_item_list"):
                    if item.scene_object:
                        objects.add(item.scene_object)
                    if item.image_object:
                        images.add(item.image_object)
                for collection_name in (
                    [instance.name]
                    + [f"{instance.name}_lod{index}" for index in range(NUMBER_OF_HEAD_LODS)]
                    + [f"{instance.name}_{component_type}_lod{index}" for index in range(NUMBER_OF_HEAD_LODS)]
                ):
                    collection = bpy.data.collections.get((collection_name, None))
                    if collection and collection not in collections:
                        collections.append(collection)
        for collection in list(collections):
            for child in collection.children_recursive:
                if child not in collections:
                    collections.append(child)
        return collections, objects, images

    def execute(self, context: "Context") -> set[str]:
        from .runtime import engine

        addon_scene_properties = utilities.get_addon_scene_properties(context)
        my_list = addon_scene_properties.rig_instance_list
        active_index = self._resolve_active_index(my_list)
        if active_index is None:
            self.report({"WARNING"}, "There is no rig instance to remove")
            return {"CANCELLED"}

        instance = my_list[active_index]
        objects = set()
        images = set()
        candidates = set()
        strip_rig = not self.delete_associated_data and self.apply_mesh_shape
        if self.delete_associated_data or strip_rig:
            collections, objects, images = self._associated_data(instance)
            if strip_rig:
                from .utilities.rig_removal import bake_lod_meshes

                try:
                    _, candidates = bake_lod_meshes(context, instance, collections, objects)
                except (ValueError, RuntimeError) as error:
                    self.report({"ERROR"}, str(error))
                    return {"CANCELLED"}
            engine.release_records(instance)
            for collection in reversed(collections):
                if collection.library or collection.override_library:
                    continue
                for owner in list(collection.objects):
                    objects.add(owner)
                    collection.objects.unlink(owner)
                bpy.data.collections.remove(collection, do_unlink=True)
        else:
            engine.release_records(instance)

        my_list.remove(active_index)
        if strip_rig:
            from .utilities.rig_removal import remove_orphans

            remove_orphans(objects, candidates)
            objects.clear()
        unused = {owner for owner in objects if owner.library is None and owner.users == 0}
        while unused:
            objects.difference_update(unused)
            bpy.data.batch_remove(ids=unused)
            unused = {owner for owner in objects if owner.library is None and owner.users == 0}
        for image in images:
            if image.library is None and image.users == 0:
                bpy.data.images.remove(image)
        to_index = min(active_index, len(my_list) - 1)
        addon_scene_properties.rig_instance_list_active_index = to_index
        # notify registered callbacks that a rig instance was removed from the list
        utilities.notify_rig_instances_changed()
        return {"FINISHED"}

    def invoke(self, context: "Context", event: bpy.types.Event) -> set[str] | None:
        addon_scene_properties = utilities.get_addon_scene_properties(context)
        my_list = addon_scene_properties.rig_instance_list
        active_index = self._resolve_active_index(my_list)
        if active_index is None:
            self.report({"WARNING"}, "There is no rig instance to remove")
            return {"CANCELLED"}

        self.instance_name = my_list[active_index].name
        return context.window_manager.invoke_props_dialog(  # type: ignore[return-value]
            self, title=f"Remove: {self.instance_name}", confirm_text="Remove", width=400
        )

    def draw(self, context: "Context"):
        if not self.layout:
            return

        row = self.layout.row()
        row.label(text=f"Are you sure you want to remove the '{self.instance_name}' rig instance?", icon="ERROR")
        row = self.layout.row()
        row.prop(self, "delete_associated_data")
        if not self.delete_associated_data:
            self.layout.prop(self, "apply_mesh_shape")


class UILIST_RIG_INSTANCE_OT_entry_add(GenericUIListOperator, bpy.types.Operator):
    """Add an entry to the list after the current active item"""

    bl_idname = f"{ToolInfo.NAME}.rig_instance_entry_add"
    bl_label = "Add Entry"

    def execute(self, context: "Context") -> set[str]:
        utilities.add_rig_instance()
        return {"FINISHED"}

    @classmethod
    def poll(cls, _: "Context") -> bool:
        return utilities.dependencies_are_valid()


class UILIST_RIG_INSTANCE_OT_entry_move(GenericUIListOperator, bpy.types.Operator):
    """Move an entry in the list up or down"""

    bl_idname = f"{ToolInfo.NAME}.rig_instance_entry_move"
    bl_label = "Move Entry"

    direction: bpy.props.EnumProperty(
        name="Direction",
        items=(
            ("UP", "UP", "UP"),
            ("DOWN", "DOWN", "DOWN"),
        ),
        default="UP",
    )  # pyright: ignore[reportInvalidTypeForm]

    def execute(self, context: "Context") -> set[str]:
        addon_scene_properties = utilities.get_addon_scene_properties(context)
        my_list = addon_scene_properties.rig_instance_list
        active_index = self._resolve_active_index(my_list)
        if active_index is None:
            self.report({"WARNING"}, "There is no rig instance to move")
            return {"CANCELLED"}

        delta = {
            "DOWN": 1,
            "UP": -1,
        }[self.direction]

        to_index = (active_index + delta) % len(my_list)

        from_instance = my_list[active_index]
        to_instance = my_list[to_index]

        if from_instance.body_rig and to_instance.body_rig:
            to_x = to_instance.body_rig.location.x
            from_x = from_instance.body_rig.location.x

            # swap the x locations of the body rigs
            to_instance.body_rig.location.x = from_x
            from_instance.body_rig.location.x = to_x
            # swap the x locations of the head rigs
            to_instance.head_rig.location.x = from_x
            from_instance.head_rig.location.x = to_x
            # swap the x locations of the face boards
            to_instance.face_board.location.x += from_x - to_x
            from_instance.face_board.location.x += to_x - from_x

        elif from_instance.head_rig and to_instance.head_rig:
            to_x = to_instance.head_rig.location.x
            from_x = from_instance.head_rig.location.x

            # swap the x locations of the head rigs
            to_instance.head_rig.location.x = from_x
            from_instance.head_rig.location.x = to_x
            # swap the x locations of the face boards
            to_instance.face_board.location.x += from_x - to_x
            from_instance.face_board.location.x += to_x - from_x

        my_list.move(active_index, to_index)
        addon_scene_properties.rig_instance_list_active_index = to_index
        return {"FINISHED"}
