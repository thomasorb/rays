from __future__ import annotations

import io
from pathlib import Path

import json
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass, field
import warnings

import numpy as np
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
import matplotlib.cm as cm
import matplotlib.colors as colors

from scipy.spatial.transform import Rotation

import config
from .config_registry import (
    discover_config_fields,
)

from .theme import (
    configure_theme,
)

from .registry import (
    component_definition,
)

try:
    import tkinter as tk
    from tkinter import (
        ttk,
        filedialog,
        messagebox,
    )

    import ttkbootstrap as tb

    from matplotlib.backends.backend_tkagg import (
        FigureCanvasTkAgg,
    )
    TK_IMPORT_ERROR = None
except ModuleNotFoundError as exc:
    tk = None
    ttk = None
    filedialog = None
    messagebox = None
    FigureCanvasTkAgg = None
    TK_IMPORT_ERROR = exc

from materials.air import AIR
from materials.bk7 import BK7
from materials.constant_index import ConstantIndex
from materials.fused_silica import FusedSilica
from plotting.views import VIEW_MAP

from .constants import (
    THICK_COMPONENTS,
    COMPONENT_TYPES,
    MATERIAL_NAMES,
    AXIS_NAMES,
    AXIS_INDEX,
    COMPONENT_COLORS,
)

from .theme import (
    APP_FONT,
    THEME_NAME,
)

from .specs import (
    SourceSpec,
    ComponentSpec,
)

from .settings import (
    set_setting,
    get_setting,
    get_dialog_directory,
    set_last_directory,
)
from .model import (
    OpticalArchitectureModel
)

from .utils import (
    _snap_drag_coordinate,
    _material_refractive_index,
    _build_material,
    _rotation_to_euler,
    _normalized_vector,
    _rotation_from_degrees,
    _project_point,
    _project_vector,
    _point_segment_distance,
)

from plotting.views import (
    plot_element,
    plot_ray,
    plot_overlay,
)

from .picking import (
    _element_projection,
    _projection_distance,
    _projected_points,
)

class OpticalEditorApp:
    def __init__(
        self,
        root: tk.Tk,
        model: OpticalArchitectureModel | None = None,
    ):

        from logger import (
            set_logger,
        )

        set_logger(self._log)
        
        if TK_IMPORT_ERROR is not None:
            raise RuntimeError(
                "tkinter is required to use the optical editor."
            ) from TK_IMPORT_ERROR

        self.root = root
        self.model = (
            model
            if model is not None
            else OpticalArchitectureModel()
        )

        self.current_file: str | None = get_setting(
            "last_architecture"
        )
        
        self.current_view = "xz"
        self.current_view = get_setting(
            "last_view",
            "xz",
        )
        self.current_rays = None
        self.selected_index: int | None = None
        self.panel_mode = "component"
        self.component_vars: dict[str, tk.Variable] = {}
        self.trace_vars: dict[str, tk.Variable] = {}
        self.move_vars: dict[str, tk.Variable] = {}
        self.drag_state: dict | None = None
        self.last_limits: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self.add_type_var = tk.StringVar(
            value="Mirror"
        )
        self.move_component_var = tk.StringVar()
        self.move_axis_var = tk.StringVar(
            value="x"
        )
        self.move_detector_1_var = tk.StringVar()
        self.move_detector_2_var = tk.StringVar()

        self.root.title(
            "Optical System Editor"
        )
        self.root.geometry(
            "1400x850"
        )

        self.config_vars = {}

        self.config_field_types = {}

        self._build_ui()
        self._rebuild_system()
        self._show_component_panel()
        self._render_scene(
            preserve_limits=False
        )
        self.selected_name: str | None = None

        from logger import log

        log(
            "EDITOR LOGGER CONNECTED"
        )


    def _build_ui(
        self,
    ):
        self.root.rowconfigure(
            1,
            weight=1,
        )
        self.root.columnconfigure(
            0,
            weight=1,
        )

        self.toolbar = ttk.Frame(
            self.root,
            padding=6,
        )
          
        self.toolbar.grid(
            row=0,
            column=0,
            sticky="ew",
        )

        self._build_menu()
        
        for index, label in enumerate(
            ["XY", "XZ", "YZ", "Move", "Trace"]
        ):
            command = {
                "Move": self._show_move_panel,
                "Trace": self._trace_rays,
                "XY": lambda: self._set_view("xy"),
                "XZ": lambda: self._set_view("xz"),
                "YZ": lambda: self._set_view("yz"),
            }[label]

            ttk.Button(
                self.toolbar,
                text=label,
                command=command,
            ).grid(
                row=0,
                column=index,
                padx=4,
            )

        self.notebook = ttk.Notebook(
            self.root
        )
        self.notebook.grid(
            row=1,
            column=0,
            sticky="nsew",
        )

        self.main_tab = ttk.Frame(
            self.notebook
        )
        self.debug_tab = ttk.Frame(
            self.notebook
        )
        self.notebook.add(
            self.main_tab,
            text="Main",
        )
        self.notebook.add(
            self.debug_tab,
            text="Debug",
        )

        self.main_tab.rowconfigure(
            0,
            weight=1,
        )
        self.main_tab.columnconfigure(
            0,
            weight=3,
        )
        self.main_tab.columnconfigure(
            1,
            weight=1,
        )

        self.geometry_frame = ttk.Frame(
            self.main_tab,
            padding=(6, 6, 3, 6),
        )
        self.geometry_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
        )
        self.geometry_frame.rowconfigure(
            0,
            weight=1,
        )
        self.geometry_frame.columnconfigure(
            0,
            weight=1,
        )

        self.panel_frame = ttk.Frame(
            self.main_tab,
            padding=(3, 6, 6, 6),
        )
        self.panel_frame.grid(
            row=0,
            column=1,
            sticky="nsew",
        )
        self.panel_frame.rowconfigure(
            2,
            weight=1,
        )
        self.panel_frame.columnconfigure(
            0,
            weight=1,
        )

        self.figure = Figure(
            figsize=(10, 7),
            dpi=100,
        )
        
        self.figure.subplots_adjust(
            left=0.08,
            right=0.88,
            bottom=0.08,
            top=0.92,
        )

        self.axes = self.figure.add_subplot(
            111
        )

        import matplotlib.cm as cm
        import matplotlib.colors as colors

        self._ray_norm = colors.LogNorm(
            vmin=config.MIN_RELATIVE_INTENSITY,
            vmax=1.0,
        )

        self._ray_cmap = getattr(
            cm,
            config.RAY_COLORMAP,
        )

        self._ray_mappable = cm.ScalarMappable(
            norm=self._ray_norm,
            cmap=self._ray_cmap,
        )

        self._ray_mappable.set_array([])

        self._ray_colorbar = (
            self.figure.colorbar(
                self._ray_mappable,
                ax=self.axes,
                pad=0.02,
            )
        )

        self._ray_colorbar.set_label(
            "Relative intensity"
        )

        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=self.geometry_frame,
        )
        self.canvas.get_tk_widget().grid(
            row=0,
            column=0,
            sticky="nsew",
        )

        self.figure.canvas.mpl_connect(
            "button_press_event",
            self._on_button_press,
        )
        self.figure.canvas.mpl_connect(
            "motion_notify_event",
            self._on_mouse_move,
        )
        self.figure.canvas.mpl_connect(
            "button_release_event",
            self._on_button_release,
        )
        self.figure.canvas.mpl_connect(
            "scroll_event",
            self._on_scroll,
        )

        static_controls = ttk.Frame(
            self.panel_frame
        )
        static_controls.grid(
            row=0,
            column=0,
            sticky="ew",
        )
        static_controls.columnconfigure(
            1,
            weight=1,
        )

        add_row = ttk.Frame(
            static_controls
        )
        add_row.grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="ew",
        )
        add_row.columnconfigure(
            0,
            weight=1,
        )

        ttk.Combobox(
            add_row,
            textvariable=self.add_type_var,
            values=COMPONENT_TYPES,
            state="readonly",
            font=APP_FONT,
        ).grid(
            row=0,
            column=0,
            sticky="ew",
            padx=(0, 4),
            pady=(0, 4),
        )

        ttk.Button(
            add_row,
            text="Add",
            command=self._add_component,
        ).grid(
            row=0,
            column=1,
            sticky="ew",
            padx=(4, 0),
            pady=(0, 4),
        )

        self.remove_button = ttk.Button(
            static_controls,
            text="Remove selected",
            command=self._remove_selected_component,
        )
        self.remove_button.grid(
            row=2,
            column=0,
            columnspan=2,
            sticky="ew",
        )

        self.panel_title = ttk.Label(
            self.panel_frame,
            text="Component",
            font=(APP_FONT[0], APP_FONT[1] + 2, "bold"),
        )
        self.panel_title.grid(
            row=1,
            column=0,
            sticky="w",
            pady=(10, 6),
        )

        self.panel_canvas = tk.Canvas(
            self.panel_frame,
            highlightthickness=0,
        )

        self.panel_canvas.bind_all(
            "<MouseWheel>",
            self._on_panel_mousewheel,
        )


        self.panel_canvas.bind(
            "<Configure>",
            self._on_panel_canvas_resize,
        )

        self.panel_scrollbar = ttk.Scrollbar(
            self.panel_frame,
            orient="vertical",
            command=self.panel_canvas.yview,
        )

        self.panel_body = ttk.Frame(
            self.panel_canvas,
        )

        self.panel_body.columnconfigure(
            1,
            weight=1,
        )

        self.panel_window = (
            self.panel_canvas.create_window(
                (0, 0),
                window=self.panel_body,
                anchor="nw",
            )
        )

        self.panel_canvas.configure(
            yscrollcommand=self.panel_scrollbar.set
        )

        self.panel_canvas.grid(
            row=2,
            column=0,
            sticky="nsew",
        )

        self.panel_scrollbar.grid(
            row=2,
            column=1,
            sticky="ns",
        )

        self.panel_body.bind(
            "<Configure>",
            self._update_panel_scrollregion,
        )

        self.debug_text = tk.Text(
            self.debug_tab,
            wrap="word",
            state="disabled",
            font=APP_FONT,
            bg="#1e1e1e",
            fg="#dddddd",
            insertbackground="#dddddd",
        )
        self.debug_text.pack(
            fill="both",
            expand=True,
        )

        self.config_tab = ttk.Frame(
            self.notebook
        )

        self.notebook.add(
            self.config_tab,
            text="Config",
        )

        self._build_config_panel()

    def _log(
        self,
        message: str,
    ):
        self.debug_text.configure(
            state="normal"
        )

        self.debug_text.insert(
            "end",
            message.rstrip() + "\n",
        )

        self.debug_text.see("end")

        self.debug_text.configure(
            state="disabled"
        )

        #
        # Force UI refresh
        #
        self.debug_text.update_idletasks()


    def _build_menu(
        self,
    ):

        menubar = tk.Menu(
            self.root,
            font=APP_FONT,
        )

        #
        # FILE
        #

        file_menu = tk.Menu(
            menubar,
            tearoff=False,
            font=APP_FONT,
        )

        file_menu.add_command(
            label="New",
            command=self._new_architecture,
        )

        file_menu.add_command(
            label="Open...",
            command=self._load_architecture,
        )

        file_menu.add_separator()

        file_menu.add_command(
            label="Save",
            command=self._save_architecture,
        )

        file_menu.add_command(
            label="Save As...",
            command=self._save_architecture_as,
        )

        file_menu.add_separator()

        file_menu.add_command(
            label="Quit",
            command=self._quit_application,
        )

        menubar.add_cascade(
            label="File",
            menu=file_menu,
        )

        self.root.config(
            menu=menubar
        )

    def _build_config_panel(
        self,
    ):

        for child in self.config_tab.winfo_children():

            child.destroy()

        body = ttk.Frame(
            self.config_tab,
            padding=10,
        )

        body.pack(
            fill="both",
            expand=True,
        )

        body.columnconfigure(
            1,
            weight=1,
        )

        row = 0

        for field in discover_config_fields():

            ttk.Label(
                body,
                text=field.name,
            ).grid(
                row=row,
                column=0,
                sticky="w",
                padx=(0, 8),
                pady=2,
            )

            value = getattr(
                config,
                field.name,
            )

            if field.type == "bool":

                var = tk.BooleanVar(
                    value=value,
                )

                widget = ttk.Checkbutton(
                    body,
                    variable=var,
                )

            else:

                var = tk.StringVar(
                    value=str(value)
                )

                widget = ttk.Entry(
                    body,
                    textvariable=var,
                )

            widget.grid(
                row=row,
                column=1,
                sticky="ew",
                pady=2,
            )

            self.config_vars[
                field.name
            ] = var

            self.config_field_types[
                field.name
            ] = field.type

            row += 1

        ttk.Button(
            body,
            text="Apply",
            command=self._apply_config,
        ).grid(
            row=row,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(10, 0),
        )

    def _validate_config_value(
        self,
        name,
        value,
    ):

        field_type = (
            self.config_field_types[
                name
            ]
        )

        if field_type == "int":

            return int(value)

        if field_type == "float":

            return float(value)

        if field_type == "bool":

            return bool(value)

        return str(value)

    def _apply_config(
        self,
    ):

        validated = {}

        try:

            for name, var in (
                self.config_vars.items()
            ):

                validated[name] = (
                    self._validate_config_value(
                        name,
                        var.get(),
                    )
                )

        except Exception as exc:

            messagebox.showerror(
                "Invalid value",
                str(exc),
            )

            return

        try:

            for name, value in (
                validated.items()
            ):

                set_setting(
                    name,
                    value,
                )

        except Exception as exc:

            messagebox.showerror(
                "Save error",
                str(exc),
            )

            return

        self._log(
            "Configuration saved."
        )

        self._build_config_panel()

    def _run_logged(
        self,
        action,
        success_message: str | None = None,
    ):
        buffer = io.StringIO()

        try:
            with redirect_stdout(buffer), redirect_stderr(buffer):
                result = action()
        except Exception as exc:
            output = buffer.getvalue().strip()
            if output:
                self._log(output)
            self._log(
                f"ERROR: {exc}"
            )
            messagebox.showerror(
                "Error",
                str(exc),
            )
            return None

        output = buffer.getvalue().strip()
        if output:
            self._log(output)

        if success_message:
            self._log(success_message)

        return result

    def _clear_panel(
        self,
    ):
        for child in self.panel_body.winfo_children():
            child.destroy()

    def _update_panel_scrollregion(
        self,
        event=None,
    ):

        self.panel_canvas.configure(
            scrollregion=
            self.panel_canvas.bbox("all")
        )

    def _on_panel_mousewheel(
        self,
        event,
    ):

        self.panel_canvas.yview_scroll(
            int(
                -event.delta / 120
            ),
            "units",
        )

    def _on_panel_canvas_resize(
        self,
        event,
    ):
        """
        Keep the inner frame width
        synchronized with the canvas.
        """

        self.panel_canvas.itemconfigure(
            self.panel_window,
            width=event.width,
        )

    def _show_component_panel(
        self,
    ):
        self.panel_mode = "component"
        self.panel_title.configure(
            text="Component parameters",
            font=(APP_FONT[0], APP_FONT[1], "bold")
        )
        self._clear_panel()
        self.component_vars = {}

        if self.selected_index is None:
            ttk.Label(
                self.panel_body,
                text="Select a component on the plot.",
            ).grid(
                row=0,
                column=0,
                sticky="w",
            )
            self.remove_button.state(
                ["disabled"]
            )
            return

        self.remove_button.state(
            ["!disabled"]
        )
        spec = self.model.components[
            self.selected_index
        ]

        row = 0

        self.component_vars["name"] = tk.StringVar(
            value=spec.name
        )
        self._add_entry(
            "Name",
            self.component_vars["name"],
            row,
        )
        row += 1

        ttk.Label(
            self.panel_body,
            text="Position [mm]",
        ).grid(
            row=row,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(6, 0),
        )
        row += 1

        for axis, value in zip(
            AXIS_NAMES,
            spec.position,
        ):
            variable = tk.DoubleVar(
                value=float(value)
            )
            self.component_vars[
                f"position_{axis}"
            ] = variable
            self._add_entry(
                axis.upper(),
                variable,
                row,
            )
            row += 1

        ttk.Label(
            self.panel_body,
            text="Rotation [deg]",
        ).grid(
            row=row,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(6, 0),
        )
        row += 1

        for axis, value in zip(
            AXIS_NAMES,
            spec.rotation_deg,
        ):
            variable = tk.DoubleVar(
                value=float(value)
            )
            self.component_vars[
                f"rotation_{axis}"
            ] = variable
            self._add_entry(
                axis.upper(),
                variable,
                row,
            )
            row += 1

        for key, label, value in self._component_scalar_fields(
            spec
        ):
            variable = tk.DoubleVar(
                value=float(value)
            )
            self.component_vars[key] = variable
            self._add_entry(
                label,
                variable,
                row,
            )
            row += 1

        for key, label, value in self._component_material_fields(
            spec
        ):
            variable = tk.StringVar(
                value=value
            )
            self.component_vars[key] = variable
            self._add_combobox(
                label,
                variable,
                MATERIAL_NAMES,
                row,
            )
            row += 1

            numeric_key = (
                f"{key}_n"
            )
            if hasattr(spec, numeric_key):
                numeric_var = tk.DoubleVar(
                    value=float(
                        _material_refractive_index(
                            value,
                            getattr(
                                spec,
                                numeric_key,
                                1.5,
                            ),
                        )
                    )
                )
                self.component_vars[
                    numeric_key
                ] = numeric_var
                self._add_entry(
                    f"{label} n",
                    numeric_var,
                    row,
                )
                row += 1

        ttk.Button(
            self.panel_body,
            text="Apply",
            command=self._apply_component_changes,
        ).grid(
            row=row,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(10, 0),
        )

    def _refresh_move_ranges(
        self,
    ):
        if self.panel_mode != "move":
            return

        spec = self._find_component_by_name(
            self.move_component_var.get()
        )
        if spec is None:
            return

        axis_index = AXIS_INDEX[
            self.move_axis_var.get()
        ]
        center_value = float(
            spec.position[axis_index]
        )

        if "minimum" in self.move_vars:
            self.move_vars["minimum"].set(
                center_value - 1.0
            )
        if "maximum" in self.move_vars:
            self.move_vars["maximum"].set(
                center_value + 1.0
            )

    def _show_trace_panel(
        self,
    ):
        self.panel_mode = "trace"
        self.panel_title.configure(
            text="Ray tracing parameters"
        )
        self._clear_panel()
        self.trace_vars = {}
        self.remove_button.state(
            ["disabled"]
        )

        source = self.model.source
        row = 0

        self.trace_vars["kind"] = tk.StringVar(
            value=source.kind
        )
        self._add_combobox(
            "Source type",
            self.trace_vars["kind"],
            ["single", "bundle"],
            row,
        )
        row += 1

        ttk.Label(
            self.panel_body,
            text="Position [mm]",
        ).grid(
            row=row,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(6, 0),
        )
        row += 1

        for axis, value in zip(
            AXIS_NAMES,
            source.position,
        ):
            variable = tk.DoubleVar(
                value=float(value)
            )
            self.trace_vars[
                f"position_{axis}"
            ] = variable
            self._add_entry(
                axis.upper(),
                variable,
                row,
            )
            row += 1

        ttk.Label(
            self.panel_body,
            text="Direction",
        ).grid(
            row=row,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(6, 0),
        )
        row += 1

        for axis, value in zip(
            AXIS_NAMES,
            source.direction,
        ):
            variable = tk.DoubleVar(
                value=float(value)
            )
            self.trace_vars[
                f"direction_{axis}"
            ] = variable
            self._add_entry(
                axis.upper(),
                variable,
                row,
            )
            row += 1

        for key, label, value in [
            (
                "wavelength",
                "Wavelength [m]",
                source.wavelength,
            ),
            (
                "radius",
                "Bundle radius [mm]",
                source.radius,
            ),
            (
                "n_rays",
                "Number of rays",
                source.n_rays,
            ),
        ]:
            variable = (
                tk.IntVar(value=int(value))
                if key == "n_rays"
                else tk.DoubleVar(value=float(value))
            )
            self.trace_vars[key] = variable
            self._add_entry(
                label,
                variable,
                row,
            )
            row += 1

        ttk.Button(
            self.panel_body,
            text="Apply",
            command=self._apply_trace_settings,
        ).grid(
            row=row,
            column=0,
            sticky="ew",
            pady=(10, 0),
            padx=(0, 4),
        )
        ttk.Button(
            self.panel_body,
            text="Trace",
            command=self._trace_rays,
        ).grid(
            row=row,
            column=1,
            sticky="ew",
            pady=(10, 0),
            padx=(4, 0),
        )

    def _show_move_panel(
        self,
    ):
        self.panel_mode = "move"
        self.panel_title.configure(
            text="Movement parameters"
        )
        self._clear_panel()
        self.move_vars = {}
        self.remove_button.state(
            ["disabled"]
        )

        names = [
            component.name
            for component in self.model.components
        ]

        if names and (
            self.move_component_var.get()
            not in names
        ):
            selected = (
                self.model.components[
                    self.selected_index
                ].name
                if self.selected_index is not None
                else names[0]
            )
            self.move_component_var.set(
                selected
            )

        row = 0
        self._add_combobox(
            "Component",
            self.move_component_var,
            names,
            row,
            callback=self._refresh_move_ranges,
        )
        row += 1

        self._add_combobox(
            "Axis",
            self.move_axis_var,
            AXIS_NAMES,
            row,
            callback=self._refresh_move_ranges,
        )
        row += 1

        detector_names = [
            component.name
            for component in self.model.components
            if component.component_type == "Detector"
        ]

        if detector_names:
            if (
                self.move_detector_1_var.get()
                not in detector_names
            ):
                self.move_detector_1_var.set(
                    detector_names[0]
                )
            if (
                self.move_detector_2_var.get()
                not in detector_names
            ):
                default_name = (
                    detector_names[1]
                    if len(detector_names) > 1
                    else detector_names[0]
                )
                self.move_detector_2_var.set(
                    default_name
                )

        self._add_combobox(
            "Detector 1",
            self.move_detector_1_var,
            detector_names,
            row,
        )
        row += 1

        self._add_combobox(
            "Detector 2",
            self.move_detector_2_var,
            detector_names,
            row,
        )
        row += 1

        selected_spec = self._find_component_by_name(
            self.move_component_var.get()
        )
        axis_index = AXIS_INDEX[
            self.move_axis_var.get()
        ]
        center_value = (
            selected_spec.position[
                axis_index
            ]
            if selected_spec is not None
            else 0.0
        )

        for key, label, value in [
            (
                "minimum",
                "Min position [mm]",
                center_value - 1.0,
            ),
            (
                "maximum",
                "Max position [mm]",
                center_value + 1.0,
            ),
            (
                "points",
                "Number of points",
                21,
            ),
        ]:
            variable = (
                tk.IntVar(value=int(value))
                if key == "points"
                else tk.DoubleVar(value=float(value))
            )
            self.move_vars[key] = variable
            self._add_entry(
                label,
                variable,
                row,
            )
            row += 1

        ttk.Button(
            self.panel_body,
            text="Run move scan",
            command=self._run_move_scan,
        ).grid(
            row=row,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(10, 0),
        )

    def _component_scalar_fields(
        self,
        spec: ComponentSpec,
    ):
        """
        Scalar fields driven entirely
        by the component registry.
        """

        definition = component_definition(
            spec.component_type
        )

        fields = []

        for field in definition.fields:

            #
            # Material fields are handled
            # separately.
            #

            if field.type == "material":
                continue

            value = getattr(
                spec,
                field.name,
            )

            fields.append(
                (
                    field.name,
                    field.label,
                    value,
                )
            )

        return fields

    def _component_material_fields(
        self,
        spec: ComponentSpec,
    ):
        """
        Material fields driven entirely
        by the registry.
        """

        definition = component_definition(
            spec.component_type
        )

        fields = []

        for field in definition.fields:

            if field.type != "material":
                continue

            value = getattr(
                spec,
                field.name,
            )

            fields.append(
                (
                    field.name,
                    field.label,
                    value,
                )
            )

        return fields


    def _add_entry(
        self,
        label: str,
        variable: tk.Variable,
        row: int,
    ):
        ttk.Label(
            self.panel_body,
            text=label,
        ).grid(
            row=row,
            column=0,
            sticky="w",
            padx=(0, 8),
            pady=2,
        )

        entry = ttk.Entry(
            self.panel_body,
            textvariable=variable,

            font=APP_FONT,
        )

        entry.grid(
            row=row,
            column=1,
            sticky="ew",
            pady=2,
        )

        entry.bind(
            "<Return>",
            lambda _event: (
                self._apply_active_panel()
            ),
        )


    def _add_combobox(
        self,
        label: str,
        variable: tk.Variable,
        values: list[str],
        row: int,
        callback=None,
    ):
        ttk.Label(
            self.panel_body,
            text=label,
        ).grid(
            row=row,
            column=0,
            sticky="w",
            padx=(0, 8),
            pady=2,
        )

        combobox = ttk.Combobox(
            self.panel_body,

            textvariable=variable,

            values=values,

            state="readonly",

            font=APP_FONT,
        )

        combobox.grid(
            row=row,
            column=1,
            sticky="ew",
            pady=2,
        )

        combobox.bind(
            "<<ComboboxSelected>>",
            lambda _event: (
                callback()
                if callback is not None
                else self._apply_active_panel()
            ),
        )

    def _apply_active_panel(
        self,
    ):
        if self.panel_mode == "component":
            self._apply_component_changes()
        elif self.panel_mode == "trace":
            self._apply_trace_settings()

    def _apply_component_changes(
        self,
    ):
        if self.selected_index is None:
            return

        spec = self.model.components[
            self.selected_index
        ]
        old_state = spec.to_dict()

        try:
            spec.name = self.component_vars[
                "name"
            ].get().strip()
            if not spec.name:
                raise ValueError(
                    "Component name cannot be empty."
                )

            spec.position = [
                float(
                    self.component_vars[
                        f"position_{axis}"
                    ].get()
                )
                for axis in AXIS_NAMES
            ]

            spec.rotation_deg = [
                float(
                    self.component_vars[
                        f"rotation_{axis}"
                    ].get()
                )
                for axis in AXIS_NAMES
            ]

            for key, _, _ in self._component_scalar_fields(
                spec
            ):
                setattr(
                    spec,
                    key,
                    float(
                        self.component_vars[key].get()
                    ),
                )

            for key, _, _ in self._component_material_fields(
                spec
            ):
                material_name = self.component_vars[
                    key
                ].get()
                setattr(
                    spec,
                    key,
                    material_name,
                )
                numeric_key = (
                    f"{key}_n"
                )
                if numeric_key in self.component_vars:
                    numeric_value = float(
                        self.component_vars[
                            numeric_key
                        ].get()
                    )
                    numeric_value = _material_refractive_index(
                        material_name,
                        numeric_value,
                    )
                    setattr(
                        spec,
                        numeric_key,
                        numeric_value,
                    )

            self._validate_component(
                spec
            )
            self._clear_rays()
            self._rebuild_system()

        except Exception as exc:
            self.model.components[
                self.selected_index
            ] = ComponentSpec.from_dict(
                old_state
            )
            self._rebuild_system()
            self._show_component_panel()
            messagebox.showerror(
                "Invalid component parameters",
                f"Invalid component parameters: {exc}",
            )
            return
        self._render_scene()
        self._show_component_panel()

    def _apply_trace_settings(
        self,
    ) -> bool:
        old_state = asdict(
            self.model.source
        )

        try:
            self.model.source.kind = (
                self.trace_vars["kind"].get()
            )
            self.model.source.position = [
                float(
                    self.trace_vars[
                        f"position_{axis}"
                    ].get()
                )
                for axis in AXIS_NAMES
            ]
            self.model.source.direction = [
                float(
                    self.trace_vars[
                        f"direction_{axis}"
                    ].get()
                )
                for axis in AXIS_NAMES
            ]
            self.model.source.wavelength = float(
                self.trace_vars[
                    "wavelength"
                ].get()
            )
            self.model.source.radius = float(
                self.trace_vars[
                    "radius"
                ].get()
            )
            self.model.source.n_rays = int(
                self.trace_vars[
                    "n_rays"
                ].get()
            )
            self._clear_rays()
            self._rebuild_system()

        except Exception as exc:
            self.model.source = SourceSpec(
                **old_state
            )
            self._rebuild_system()
            self._show_trace_panel()
            messagebox.showerror(
                "Invalid trace settings",
                f"Invalid trace settings: {exc}",
            )
            return False

        self._render_scene()
        return True

    def _validate_component(
        self,
        spec: ComponentSpec,
    ):
        names = [
            component.name
            for component in self.model.components
        ]
        if names.count(spec.name) > 1:
            raise ValueError(
                "Component names must be unique."
            )

        if spec.width <= 0 or spec.height <= 0:
            raise ValueError(
                "Width and height must be positive."
            )

        if spec.component_type in THICK_COMPONENTS and spec.thickness <= 0:
            raise ValueError(
                "Thickness must be positive."
            )

        if spec.component_type == "OpticalInterface":
            if (
                spec.R < 0
                or spec.R > 1
                or spec.T < 0
                or spec.T > 1
            ):
                raise ValueError(
                    "R and T must be between 0 and 1."
                )
            if spec.R + spec.T > 1:
                raise ValueError(
                    "Optical interface requires R + T <= 1."
                )

        if spec.component_type == "PlateBeamSplitter":
            for key, value in {
                "front_R": spec.R,
                "front_T": spec.T,
                "back_R": spec.back_R,
                "back_T": spec.back_T,
            }.items():
                if value < 0 or value > 1:
                    raise ValueError(
                        f"{key} must be between 0 and 1."
                    )
            if spec.R + spec.T > 1:
                raise ValueError(
                    "Front surface requires R + T <= 1."
                )
            if spec.back_R + spec.back_T > 1:
                raise ValueError(
                    "Back surface requires R + T <= 1."
                )

    def _rebuild_system(
        self,
    ):
        self.system = self.model.build_system()

    def _trace_rays(
        self,
    ):
        if not self.panel_mode == "trace":
            self._show_trace_panel()
            
        if not self._apply_trace_settings():
            return

        def action():
            self.system = self.model.build_system()
            rays = self.system.trace()
            return rays

        rays = self._run_logged(
            action,
            success_message="Ray tracing completed.",
        )

        if rays is None:
            return

        self.current_rays = rays
        self._render_scene()

        if self.system.detectors:
            for detector in self.system.detectors:
                self._log(
                    f"{detector.name}: intensity={detector.intensity:.6f}, power={detector.power:.6f}"
                )

    def _run_move_scan(
        self,
    ):
        component = self._find_component_by_name(
            self.move_component_var.get()
        )

        if component is None:
            messagebox.showerror(
                "Error",
                "Select a component to move.",
            )
            return

        axis_name = self.move_axis_var.get()
        axis_index = AXIS_INDEX[
            axis_name
        ]
        minimum = float(
            self.move_vars[
                "minimum"
            ].get()
        )
        maximum = float(
            self.move_vars[
                "maximum"
            ].get()
        )
        points = int(
            self.move_vars[
                "points"
            ].get()
        )

        if points < 2:
            messagebox.showerror(
                "Error",
                "Number of points must be at least 2."
            )
            return

        if minimum > maximum:
            messagebox.showerror(
                "Error",
                "Min position must be less than or equal to max position.",
            )
            return

        detector_1_name = self.move_detector_1_var.get()
        detector_2_name = self.move_detector_2_var.get()

        if not detector_1_name or not detector_2_name:
            messagebox.showerror(
                "Error",
                "Select two detectors for the move scan."
            )
            return

        positions = np.linspace(
            minimum,
            maximum,
            points,
        )
        available_detectors = {
            detector.name
            for detector in self.system.detectors
        }
        missing_detectors = [
            name
            for name in [
                detector_1_name,
                detector_2_name,
            ]
            if name not in available_detectors
        ]

        if missing_detectors:
            messagebox.showerror(
                "Error",
                "Selected detectors are not available in the current architecture.",
            )
            return

        original_position = list(
            component.position
        )
        had_rays = self.current_rays is not None

        def action():
            detector_1_values = []
            detector_2_values = []

            try:
                for value in positions:
                    component.position[axis_index] = float(
                        value
                    )
                    system = self.model.build_system()
                    system.trace()
                    detector_1 = system.detector_by_name(
                        detector_1_name
                    )
                    detector_2 = system.detector_by_name(
                        detector_2_name
                    )

                    detector_1_values.append(
                        detector_1.intensity
                    )
                    detector_2_values.append(
                        detector_2.intensity
                    )
            finally:
                component.position = list(
                    original_position
                )

            return (
                np.asarray(detector_1_values),
                np.asarray(detector_2_values),
            )

        result = None
        try:
            result = self._run_logged(
                action,
                success_message="Move scan completed.",
            )
        finally:
            component.position = list(
                original_position
            )
            self._rebuild_system()
            if had_rays:
                self.current_rays = self.system.trace()
            else:
                self._clear_rays()
            self._render_scene()

        if result is None:
            return

        detector_1, detector_2 = result
        self._show_move_result_window(
            component.name,
            axis_name,
            positions,
            detector_1,
            detector_2,
            detector_1_name,
            detector_2_name,
        )

    def _show_move_result_window(
        self,
        component_name: str,
        axis_name: str,
        positions: np.ndarray,
        detector_1: np.ndarray,
        detector_2: np.ndarray,
        detector_1_name: str,
        detector_2_name: str,
    ):
        window = tk.Toplevel(
            self.root
        )
        window.title(
            f"Move scan - {component_name}"
        )
        window.geometry(
            "900x500"
        )

        figure = Figure(
            figsize=(8, 4),
            dpi=100,
        )
        ax = figure.add_subplot(
            111
        )
        ax.plot(
            positions,
            detector_1,
            label=detector_1_name,
        )
        ax.plot(
            positions,
            detector_2,
            label=detector_2_name,
        )
        ax.set_xlabel(
            f"{component_name} {axis_name.upper()} position [mm]"
        )
        ax.set_ylabel(
            "Intensity"
        )
        ax.grid(True)
        ax.legend()

        canvas = FigureCanvasTkAgg(
            figure,
            master=window,
        )
        canvas.get_tk_widget().pack(
            fill="both",
            expand=True,
        )
        
        canvas.draw_idle()

        def on_close():
            figure.clear()
            window.destroy()

        window.protocol(
            "WM_DELETE_WINDOW",
            on_close,
        )

    def _set_view(
        self,
        view: str,
    ):
        self.current_view = view
        self._render_scene(
            preserve_limits=False
        )

    def _clear_rays(
        self,
    ):
        self.current_rays = None

    def _add_component(
        self,
    ):
        spec = self.model.add_component(
            self.add_type_var.get()
        )
        new_index = len(self.model.components) - 1

        try:
            self.selected_index = new_index
            self._clear_rays()
            self._rebuild_system()
        except Exception as exc:
            self.model.components.pop()
            self.selected_index = None
            self._rebuild_system()
            messagebox.showerror(
                "Invalid component parameters",
                f"Invalid component parameters: {exc}",
            )
            return

        self._show_component_panel()
        self._render_scene()
        self._log(
            f"Added component {spec.name}."
        )

    def _remove_selected_component(
        self,
    ):
        if self.selected_index is None:
            return

        removed_index = self.selected_index
        removed = self.model.components.pop(
            self.selected_index
        )
        self.selected_index = None

        try:
            self._clear_rays()
            self._rebuild_system()
        except Exception as exc:
            self.model.components.insert(
                removed_index,
                removed,
            )
            self.selected_index = removed_index
            self._rebuild_system()
            messagebox.showerror(
                "Invalid component removal",
                f"Invalid component removal: {exc}",
            )
            return

        self._show_component_panel()
        self._render_scene()
        self._log(
            f"Removed component {removed.name}."
        )

    def _save_architecture_as(
        self,
    ):
        path = filedialog.asksaveasfilename(
            initialdir=
            get_dialog_directory(
                self.current_file
            ),

            title="Save architecture",

            defaultextension=".json",

            filetypes=[
                ("JSON files", "*.json"),
            ],
        )  

        if not path:
            return

        self._run_logged(
            lambda: self.model.save_json(path),
            success_message=(
                f"Architecture saved to {path}."
            ),
        )

        self.current_file = path

        set_last_directory(
            Path(path).parent
        )
        
        set_setting(
            "last_architecture",
            path,
        )


    def _save_architecture(
        self,
    ):

        if not self.current_file:

            self._save_architecture_as()

            return

        self.model.save_json(
            self.current_file
        )

        self._log(
            f"Saved {self.current_file}"
        )


    def _load_architecture(
        self,
    ):
        path = filedialog.askopenfilename(

            initialdir=
            get_dialog_directory(
                self.current_file
            ),

            title="Load architecture",

            filetypes=[
                ("JSON files", "*.json"),
            ],
        )
        
        if not path:
            return

        def action():
            model = OpticalArchitectureModel.load_json(
                path
            )
            model.build_system()
            self.model = model
            self.current_file = path

            set_setting(
                "last_architecture",
                path,
            )

            set_last_directory(
                Path(path).parent
            )
            
            self.selected_index = None
            self.move_component_var.set("")
            self.move_detector_1_var.set("")
            self.move_detector_2_var.set("")
            self._clear_rays()
            self._rebuild_system()
            self._show_component_panel()
            self._render_scene(
                preserve_limits=False
            )

        self._run_logged(
            action,
            success_message=(
                f"Architecture loaded from {path}."
            ),
        )

    def _new_architecture(
        self,
    ):

        self.model = OpticalArchitectureModel()
        self.selected_index = None
        self.current_file = None
        self._clear_rays()
        self._rebuild_system()
        self._show_component_panel()
        self._render_scene(
            preserve_limits=False
        )
        self._log(
            "Created new architecture."
        )
        
    def _find_component_by_name(
        self,
        name: str,
    ) -> ComponentSpec | None:
        for component in self.model.components:
            if component.name == name:
                return component
        return None

    def _render_scene(
        self,
        preserve_limits: bool = True,
    ):
        current_limits = None

        if preserve_limits and self.axes.has_data():
            current_limits = (
                self.axes.get_xlim(),
                self.axes.get_ylim(),
            )

        self.axes.clear()

        projected_limits = []

        for element in self.system.elements:

            plot_element(
                element,
                view=self.current_view,
                ax=self.axes,
            )

            projected_limits.extend(
                _projected_points(
                    element,
                    self.current_view,
                )
            )

        for detector in self.system.detectors:

            plot_element(
                detector,
                view=self.current_view,
                ax=self.axes,
            )

            #
            # High-level overlays
            #

            for obj in self.system.display_objects.values():

                plot_overlay(

                    obj,

                    view=self.current_view,

                    ax=self.axes,
                )

            projected_limits.extend(
                _projected_points(
                    detector,
                    self.current_view,
                )
            )

        source_xy = _project_point(
            self.model.source.position,
            self.current_view,
        )
        direction_xy = _project_vector(
            self.model.source.direction,
            self.current_view,
        )
        projected_limits.append(
            source_xy
        )

        self.axes.plot(
            [source_xy[0]],
            [source_xy[1]],
            marker="*",
            color="gold",
            markersize=14,
            zorder=40,
        )
        self.axes.annotate(
            "SRC",
            xy=source_xy,
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
        )
        self.axes.arrow(
            source_xy[0],
            source_xy[1],
            direction_xy[0] * 10.0,
            direction_xy[1] * 10.0,
            width=0.15,
            color="goldenrod",
            length_includes_head=True,
            zorder=30,
        )

        if self.current_rays is not None:

            for ray in self.current_rays:

                plot_ray(
                    ray,
                    view=self.current_view,
                    ax=self.axes,
                )

                path = np.asarray(
                    ray.path
                )

                i, j = VIEW_MAP[
                    self.current_view
                ]

                projected_limits.extend(
                    path[:, [i, j]]
                )

        self.axes.grid(True)
        self.axes.set_aspect("equal", adjustable='datalim')
        self.axes.set_title(
            self.current_view.upper()
        )
        self.axes.set_xlabel(
            self.current_view[0].upper() + " [mm]"
        )
        self.axes.set_ylabel(
            self.current_view[1].upper() + " [mm]"
        )

        if current_limits is not None:
            self.axes.set_xlim(
                current_limits[0]
            )
            self.axes.set_ylim(
                current_limits[1]
            )
        else:
            self._autoscale(
                projected_limits
            )

        #
        # Update colorbar
        #

        self._ray_norm.vmin = (
            config.MIN_RELATIVE_INTENSITY
        )

        self._ray_norm.vmax = 1.0

        self._ray_cmap = getattr(
            cm,
            config.RAY_COLORMAP,
        )

        self._ray_mappable.set_norm(
            self._ray_norm
        )

        self._ray_mappable.set_cmap(
            self._ray_cmap
        )

        self._ray_colorbar.update_normal(
            self._ray_mappable
        )

        self.canvas.draw_idle()


    def _autoscale(
        self,
        points,
    ):
        if not points:
            self.axes.set_xlim(-60, 60)
            self.axes.set_ylim(-60, 60)
            return

        data = np.asarray(points)
        x_min = float(
            np.min(data[:, 0])
        )
        x_max = float(
            np.max(data[:, 0])
        )
        y_min = float(
            np.min(data[:, 1])
        )
        y_max = float(
            np.max(data[:, 1])
        )

        dx = max(
            x_max - x_min,
            20.0,
        )
        dy = max(
            y_max - y_min,
            20.0,
        )

        self.axes.set_xlim(
            x_min - 0.1 * dx,
            x_max + 0.1 * dx,
        )
        self.axes.set_ylim(
            y_min - 0.1 * dy,
            y_max + 0.1 * dy,
        )

    def _on_button_press(
        self,
        event,
    ):

        #
        # Source click
        #

        if self._pick_source(
            event.xdata,
            event.ydata,
        ):

            self.selected_index = None

            self._show_trace_panel()

            self.drag_state = {
                "mode": "move_source",

                "start_xy": (
                    event.xdata,
                    event.ydata,
                ),

                "start_position": list(
                    self.model.source.position
                ),
            }

            return

        if event.inaxes != self.axes or event.button != 1:
            return

        if event.xdata is None or event.ydata is None:
            return

        picked = self._pick_component(
            event.xdata,
            event.ydata,
        )

        if picked is None:

            #
            # Pan view
            #

            self.drag_state = {

                "mode": "pan",

                "start_xy": (
                    event.x,
                    event.y,
                ),

                "xlim": self.axes.get_xlim(),

                "ylim": self.axes.get_ylim(),
            }

            return

        
        if picked is None:
            return

        self.selected_index = picked
        self._show_component_panel()
        self._render_scene()

        shift_pressed = (
            event.key is not None
            and "shift" in event.key.lower()
        )

        spec = self.model.components[
            self.selected_index
        ]
        self.drag_state = {
            "mode": (
                "rotate"
                if shift_pressed
                else "move"
            ),
            "index": self.selected_index,
            "start_xy": (
                event.xdata,
                event.ydata,
            ),
            "start_position": list(
                spec.position
            ),
            "start_rotation": list(
                spec.rotation_deg
            ),
        }

    def _on_mouse_move(
        self,
        event,
    ):
        if self.drag_state is None:
            return

        if event.inaxes != self.axes:
            return

        #
        # =================================================
        # PAN VIEW
        # =================================================
        #

        if self.drag_state["mode"] == "pan":

            dx_pixels = (
                event.x
                - self.drag_state["start_xy"][0]
            )

            dy_pixels = (
                event.y
                - self.drag_state["start_xy"][1]
            )

            xlim = self.drag_state["xlim"]
            ylim = self.drag_state["ylim"]

            width_pixels = max(
                self.axes.bbox.width,
                1,
            )

            height_pixels = max(
                self.axes.bbox.height,
                1,
            )

            dx_world = (
                dx_pixels
                * (xlim[1] - xlim[0])
                / width_pixels
            )

            dy_world = (
                dy_pixels
                * (ylim[1] - ylim[0])
                / height_pixels
            )

            self.axes.set_xlim(
                xlim[0] - dx_world,
                xlim[1] - dx_world,
            )

            self.axes.set_ylim(
                ylim[0] - dy_world,
                ylim[1] - dy_world,
            )

            self.canvas.draw_idle()

            return

        #
        # Everything below needs
        # world coordinates.
        #

        if event.xdata is None or event.ydata is None:
            return

        #
        # Source dragging
        #

        if self.drag_state["mode"] == "move_source":

            i, j = VIEW_MAP[
                self.current_view
            ]

            position = list(
                self.drag_state[
                    "start_position"
                ]
            )

            dx = (
                event.xdata
                - self.drag_state[
                    "start_xy"
                ][0]
            )

            dy = (
                event.ydata
                - self.drag_state[
                    "start_xy"
                ][1]
            )

            position[i] = (
                _snap_drag_coordinate(
                    position[i] + dx
                )
            )

            position[j] = (
                _snap_drag_coordinate(
                    position[j] + dy
                )
            )

            self.model.source.position = (
                position
            )

            self._clear_rays()
            self._rebuild_system()

            if self.panel_mode == "trace":

                self._update_trace_vars_from_source()

            self._render_scene()

            return
        
        spec = self.model.components[
            self.drag_state["index"]
        ]
        i, j = VIEW_MAP[
            self.current_view
        ]

        if self.drag_state["mode"] == "move":
            previous_position = list(
                spec.position
            )
            start_position = list(
                self.drag_state[
                    "start_position"
                ]
            )
            dx = event.xdata - self.drag_state[
                "start_xy"
            ][0]
            dy = event.ydata - self.drag_state[
                "start_xy"
            ][1]
            start_position[i] = _snap_drag_coordinate(
                start_position[i] + dx
            )
            start_position[j] = _snap_drag_coordinate(
                start_position[j] + dy
            )
            spec.position = start_position
        else:
            previous_rotation = list(
                spec.rotation_deg
            )
            axis = _screen_rotation_axis(
                self.current_view
            )
            delta = (
                event.xdata
                - self.drag_state["start_xy"][0]
                + event.ydata
                - self.drag_state["start_xy"][1]
            )
            rotation = list(
                self.drag_state[
                    "start_rotation"
                ]
            )
            rotation[axis] = round(
                rotation[axis] + delta
            )
            spec.rotation_deg = rotation

        self._clear_rays()
        try:
            self._rebuild_system()
        except Exception as exc:
            if self.drag_state["mode"] == "move":
                spec.position = previous_position
            else:
                spec.rotation_deg = previous_rotation
            self._rebuild_system()
            self._log(
                f"Drag update rejected: {exc}"
            )
            return
        if self.panel_mode == "component":
            self._update_component_vars_from_spec(
                spec
            )
        self._render_scene()

    def _on_button_release(
        self,
        _event,
    ):
        self.drag_state = None

    def _on_scroll(
        self,
        event,
    ):
        if event.inaxes != self.axes:
            return

        if event.xdata is None or event.ydata is None:
            return

        scale = (
            0.9
            if event.button == "up"
            else 1.1
        )

        x_min, x_max = self.axes.get_xlim()
        y_min, y_max = self.axes.get_ylim()

        new_width = (x_max - x_min) * scale
        new_height = (y_max - y_min) * scale
        width = x_max - x_min
        height = y_max - y_min

        if width == 0 or height == 0:
            return

        x_ratio = (
            event.xdata - x_min
        ) / width
        y_ratio = (
            event.ydata - y_min
        ) / height

        self.axes.set_xlim(
            event.xdata - new_width * x_ratio,
            event.xdata + new_width * (1 - x_ratio),
        )
        self.axes.set_ylim(
            event.ydata - new_height * y_ratio,
            event.ydata + new_height * (1 - y_ratio),
        )
        self.canvas.draw_idle()

    def _pick_source(
        self,
        x: float,
        y: float,
    ) -> bool:

        source_xy = _project_point(
            self.model.source.position,
            self.current_view,
        )

        tolerance = self._pick_tolerance()

        return (
            np.linalg.norm(
                np.array([x, y])
                - source_xy
            )
            <= tolerance
        )
        
    def _pick_component(
        self,
        x: float,
        y: float,
    ) -> int | None:

        tolerance = self._pick_tolerance()

        best_index = None
        best_score = np.inf

        for index in range(
            len(self.model.components) - 1,
            -1,
            -1,
        ):

            spec = self.model.components[index]

            #
            # Use the high-level object
            #

            element = (
                self.system.display_objects.get(
                    spec.name
                )
            )

            if element is None:
                continue

            projected = _element_projection(
                element,
                self.current_view,
            )

            if projected is None:
                continue

            score = _projection_distance(
                projected,
                x,
                y,
            )

            if score < best_score:

                best_score = score
                best_index = index

        if best_score <= tolerance:
            return best_index

        return None

    def _pick_tolerance(
        self,
    ) -> float:
        x_min, x_max = self.axes.get_xlim()
        y_min, y_max = self.axes.get_ylim()
        return max(
            1.5,
            0.02 * max(
                x_max - x_min,
                y_max - y_min,
            ),
        )

    def _update_trace_vars_from_source(
        self,
    ):
        """
        Update the trace panel without
        rebuilding all widgets.
        """

        if not self.trace_vars:
            return

        source = self.model.source

        #
        # Kind
        #

        self.trace_vars["kind"].set(
            source.kind
        )

        #
        # Position
        #

        for axis, value in zip(
            AXIS_NAMES,
            source.position,
        ):

            self.trace_vars[
                f"position_{axis}"
            ].set(
                round(
                    float(value),
                    6,
                )
            )

        #
        # Direction
        #

        for axis, value in zip(
            AXIS_NAMES,
            source.direction,
        ):

            self.trace_vars[
                f"direction_{axis}"
            ].set(
                round(
                    float(value),
                    6,
                )
            )

        #
        # Other parameters
        #

        self.trace_vars[
            "wavelength"
        ].set(
            source.wavelength
        )

        self.trace_vars[
            "radius"
        ].set(
            source.radius
        )

        self.trace_vars[
            "n_rays"
        ].set(
            source.n_rays
        )

    def _update_component_vars_from_spec(
        self,
        spec: ComponentSpec,
    ):
        if not self.component_vars:
            return

        self.component_vars["name"].set(
            spec.name
        )

        for axis, value in zip(
            AXIS_NAMES,
            spec.position,
        ):
            self.component_vars[
                f"position_{axis}"
            ].set(
                round(float(value), 6)
            )

        for axis, value in zip(
            AXIS_NAMES,
            spec.rotation_deg,
        ):
            self.component_vars[
                f"rotation_{axis}"
            ].set(
                round(float(value), 6)
            )

        for key, _, value in self._component_scalar_fields(
            spec
        ):
            if key in self.component_vars:
                self.component_vars[key].set(
                    round(float(value), 6)
                )

        for key, _, value in self._component_material_fields(
            spec
        ):
            if key in self.component_vars:
                self.component_vars[key].set(
                    value
                )
            numeric_key = (
                f"{key}_n"
            )
            if numeric_key in self.component_vars:
                self.component_vars[
                    numeric_key
                ].set(
                    round(
                        float(
                            getattr(
                                spec,
                                numeric_key,
                            )
                        ),
                        6,
                    )
                )

    def _quit_application(
        self,
    ):
        """
        Clean application shutdown.

        Future responsibilities:
            - save window geometry
            - save current view
            - save expanded panels
            - prompt for unsaved changes
        """

        try:

            #
            # Save current view
            #

            set_setting(
                "last_view",
                self.current_view,
            )

            #
            # Save window geometry
            #

            set_setting(
                "window_geometry",
                self.root.geometry(),
            )

            #
            # Save current file
            #

            if getattr(
                self,
                "current_file",
                None,
            ):

                set_setting(
                    "last_architecture",
                    self.current_file,
                )

        except Exception as exc:

            #
            # Never block application closure
            #

            self._log(
                f"Warning while saving settings: {exc}"
            )

        self.root.destroy()

def launch_optical_editor(
    model=None,
):

    #
    # Load previous design
    #

    if model is None:

        last_file = get_setting(
            "last_architecture"
        )

        if last_file:

            path = Path(
                last_file
            )

            if path.exists():

                try:

                    model = (
                        OpticalArchitectureModel
                        .load_json(path)
                    )

                except Exception:

                    pass

    root = tb.Window(
        themename=THEME_NAME
    )

    geometry = get_setting(
        "window_geometry"
    )

    if geometry:

        try:

            root.geometry(
                geometry
            )

        except Exception:

            pass

    configure_theme()

    OpticalEditorApp(
        root=root,
        model=model,
    )

    root.mainloop()
