"""
Main window of the editor (PyQt6, dark theme).

The window only edits a :class:`rays.core.layout.Layout` and asks the core
to build and trace it. The 2D plot is drawn by :mod:`rays.viz` (matplotlib)
and the 3D view by :mod:`rays.viz3d` (pyvista and pyvistaqt, optional).
"""

from __future__ import annotations

import io
import sys
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6 import sip
from PyQt6.QtCore import QByteArray, Qt, QTimer
from PyQt6.QtGui import QAction, QActionGroup, QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import viz3d
from ..core import logger
from ..core.components import component_info, component_names
from ..core.layout import ComponentSpec, Layout, SourceSpec
from ..core.materials import material_names
from ..core import parts
from ..core.optics import coatings
from .labels import _material_value, material_index, parameter_label
from .constants import AXIS_INDEX, AXIS_NAMES
from .picking import _element_projection, _projected_points, _projection_distance
from .settings import (
    SETTING_GROUPS,
    get_dialog_directory,
    get_setting,
    set_last_directory,
    set_setting,
)
from .utils import (
    _project_point,
    _project_vector,
    _screen_rotation_axis,
    _snap_drag_coordinate,
)
from ..core.zemax import read_zmx
from ..presets import PRESETS, classic_michelson
from ..viz.style import source_color
from ..viz.views import (
    VIEW_MAP, plot_component, plot_rays, plot_segments, ray_segments,
)
from . import errors, theme
from .fields import BoolField, ChoiceField, ColorField, PathField, TextField

VIEWS = ("xy", "xz", "yz", "3d")


def fiber_summary(source) -> str:
    """Beam size and field of a fibre source, and the resolution it allows."""
    if source.core_diameter <= 0 or source.collimator_f <= 0 or not 0 < source.na < 1:
        return "Invalid fibre parameters."
    beam = 2 * source.collimator_f * np.tan(np.arcsin(source.na))
    theta = source.core_diameter * 1e-3 / 2 / source.collimator_f
    sigma_max = source.sigma_max if source.spectrum != "mono" else 1e-2 / source.wavelength
    return (
        f"Beam Ø {beam:.2f} mm, half field {theta * 1e3:.2f} mrad. Field-limited "
        f"(Jacquinot) resolution at {sigma_max:.0f} cm-1: ~{sigma_max * theta**2:.2f} cm-1 "
        "(δσ ≈ σmax·θ²)."
    )


def spectrum_summary(source) -> str:
    """One line on a broadband source: samples, coherence length, recurrence."""
    lo, hi, n = source.sigma_min, source.sigma_max, source.n_wavelengths
    if not 0 < lo < hi or n < 1:
        return "Invalid band or number of wavelengths."
    text = (
        f"{n} wavelengths, {1e4 / hi:.3f}-{1e4 / lo:.3f} µm; fringes only within "
        f"~{1e4 / (hi - lo):.2f} µm of OPD around ZPD (coherence length 1/Δσ)."
    )
    if source.spectral_sampling == "grid":
        text += (
            f" Grid step {(hi - lo) / n:.3g} cm-1: the interferogram repeats every "
            f"{n / (hi - lo) * 10:.3g} mm of OPD (resolution 0.5 cm-1 needs a step < 0.5 cm-1)."
        )
    else:
        text += f" Random sampling: noise ~{1 / np.sqrt(n):.2g} on the fringes far from ZPD."
    return text


def _defer_delete(obj):
    """Detach ``obj`` (a widget or a layout) and delete it once control is back
    in the event loop, so that a widget is never deleted while one of its own
    signals is still running."""
    if obj is None:
        return
    if isinstance(obj, QWidget):
        obj.hide()
        obj.setParent(None)
    obj.deleteLater()


class EditorWindow(QMainWindow):
    # ==================================================================
    # Construction
    # ==================================================================

    def __init__(self, model: Layout | None = None, path: str | None = None):
        """``path``: file ``model`` was loaded from (None for a new layout)."""
        super().__init__()
        self.model = model if model is not None else classic_michelson()
        self._current_file = None
        self.current_file = path

        self.current_view = get_setting("last_view", "xz")
        if self.current_view not in VIEW_MAP:
            self.current_view = "xz"
        #: Last 2D view, restored when leaving the 3D view.
        self.view_2d = self.current_view
        #: 3D view, created on first use (needs pyvista).
        self.view_3d = None

        self.current_rays = None
        self.selected_index: int | None = None
        #: Source shown in the trace panel (index in ``model.sources``).
        self.source_index = 0
        self.panel_mode = "component"
        self.component_vars: dict = {}
        self.trace_vars: dict = {}
        self.move_vars: dict = {}
        self.config_vars: dict = {}
        self.drag_state: dict | None = None
        # Choices of the move panel, kept between panel rebuilds.
        # Restored from the last session (setting "move_scan").
        self.move_choices = {
            "component": "", "axis": "x", "detector_1": "", "detector_2": "",
            "minimum": None, "maximum": None, "points": 21,
        }
        stored = get_setting("move_scan", {})
        if isinstance(stored, dict):
            self.move_choices.update(
                {k: v for k, v in stored.items() if k in self.move_choices}
            )
        #: Colours of the window, the plots and the 3D view (View > Theme).
        self.theme = theme.current()

        self._build_ui()
        logger.set_logger(self._log)
        self._rebuild_system()
        self._show_component_panel()
        self._render_scene(preserve_limits=False)
        self._log("Editor ready.")

    @property
    def current_file(self) -> str | None:
        return self._current_file

    @current_file.setter
    def current_file(self, path):
        """Remember the file being edited and show its name in the title bar."""
        self._current_file = None if path is None else str(path)
        name = Path(path).name if path else "new layout"
        self.setWindowTitle(f"rays: {name}")

    def _build_ui(self):
        self.resize(1500, 900)
        self._build_menu()
        self._build_toolbar()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        # Views: the 2D plot, and the 3D view once it is first shown.
        self.view_stack = QStackedWidget()
        with matplotlib.rc_context(self.theme.mpl_rc()):
            self.figure = Figure(figsize=(8, 6), dpi=100)
            self.figure.subplots_adjust(left=0.08, right=0.97, bottom=0.08, top=0.93)
            self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.canvas.mpl_connect("button_press_event", self._on_button_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.canvas.mpl_connect("button_release_event", self._on_button_release)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.view_stack.addWidget(self.canvas)
        splitter.addWidget(self.view_stack)

        # Right side: editing panel and configuration.
        self.side_tabs = QTabWidget()
        self.side_tabs.addTab(self._build_edit_tab(), "Edit")
        self.config_tab = QWidget()
        self.side_tabs.addTab(self.config_tab, "Config")
        self._build_config_panel()
        splitter.addWidget(self.side_tabs)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([1080, 420])

        # Bottom: the log.
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumBlockCount(5000)
        dock = QDockWidget("Log", self)
        dock.setObjectName("log")
        dock.setWidget(self.log_text)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.resizeDocks([dock], [140], Qt.Orientation.Vertical)
        self.log_dock = dock
        self.view_menu.addAction(dock.toggleViewAction())
        self._build_theme_menu()

        self.statusBar().showMessage("Ready")

    def _build_menu(self):
        menu = self.menuBar()
        file_menu = menu.addMenu("&File")
        for text, shortcut, slot in (
            ("&New", QKeySequence.StandardKey.New, self._new_architecture),
            ("&Open...", QKeySequence.StandardKey.Open, self._load_architecture),
        ):
            action = file_menu.addAction(text)
            action.setShortcut(shortcut)
            action.triggered.connect(slot)
        preset_menu = file_menu.addMenu("New from &preset")
        for preset_name in PRESETS:
            preset_menu.addAction(preset_name).triggered.connect(
                lambda _checked=False, name=preset_name: self._new_from_preset(name)
            )
        file_menu.addSeparator()
        for text, shortcut, slot in (
            ("&Save", QKeySequence.StandardKey.Save, self._save_architecture),
            ("Save &As...", QKeySequence.StandardKey.SaveAs, self._save_architecture_as),
        ):
            action = file_menu.addAction(text)
            action.setShortcut(shortcut)
            action.triggered.connect(slot)
        file_menu.addSeparator()
        quit_action = file_menu.addAction("&Quit")
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        self.view_menu = menu.addMenu("&View")

    def _build_theme_menu(self):
        menu = self.view_menu.addMenu("&Theme")
        group = QActionGroup(self)
        group.setExclusive(True)
        self.theme_actions = {}
        for name in theme.THEMES:
            action = QAction(name.capitalize(), self)
            action.setCheckable(True)
            action.setChecked(name == self.theme.name)
            action.triggered.connect(lambda _checked=False, n=name: self._set_theme(n))
            group.addAction(action)
            menu.addAction(action)
            self.theme_actions[name] = action

    def _set_theme(self, name: str):
        """Switch to the dark or light theme and remember the choice."""
        self.theme = theme.THEMES[name]
        self.theme_actions[name].setChecked(True)
        try:
            theme.save(self.theme)
        except Exception as exc:
            self._log(f"Warning: theme not saved ({exc}).")
        application = QApplication.instance()
        if application is not None:
            application.setStyleSheet(self.theme.stylesheet())
        self.figure.set_facecolor(self.theme.window)
        if self.view_3d is not None:
            self.view_3d.set_colors(
                background=self.theme.background_3d,
                label_color=self.theme.text,
                color_of=self.theme.component_color,
            )
        # The 3D scene is rebuilt with the new colours whenever it is shown.
        self._render_scene()
        self._log(f"{name.capitalize()} theme.")

    def _build_toolbar(self):
        toolbar = self.addToolBar("Main")
        toolbar.setObjectName("main toolbar")
        toolbar.setMovable(False)
        self.view_actions = {}
        group = QActionGroup(self)
        group.setExclusive(True)
        for view in VIEWS:
            action = QAction(view.upper() if view != "3d" else "3D", self)
            action.setCheckable(True)
            action.triggered.connect(lambda _checked=False, v=view: self._set_view(v))
            group.addAction(action)
            toolbar.addAction(action)
            self.view_menu.addAction(action)
            self.view_actions[view] = action
        if not viz3d.available_qt():
            # pyvista is optional: without it the 3D view is unavailable.
            self.view_actions["3d"].setEnabled(False)
            self.view_actions["3d"].setToolTip("The 3D view needs pyvista and pyvistaqt.")
        self.view_actions[self.current_view].setChecked(True)
        toolbar.addSeparator()
        for text, slot in (("Move", self._show_move_panel), ("Trace", self._trace_rays)):
            action = QAction(text, self)
            action.triggered.connect(slot)
            toolbar.addAction(action)
        for action in toolbar.actions():
            button = toolbar.widgetForAction(action)
            if isinstance(button, QToolButton):
                button.setMinimumWidth(56)

    def _build_edit_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)

        add_row = QHBoxLayout()
        self.add_type_combo = QComboBox()
        self.add_type_combo.addItems(component_names())
        self.add_type_combo.setCurrentText("Mirror")
        add_button = QPushButton("Add")
        add_button.clicked.connect(self._add_component)
        add_row.addWidget(self.add_type_combo, 1)
        add_row.addWidget(add_button)
        layout.addLayout(add_row)

        part_row = QHBoxLayout()
        self.add_part_combo = QComboBox()
        self.add_part_combo.setToolTip("Catalogue parts (rays/data/parts, ~/.config/rays/parts)")
        for part_id in parts.part_ids():
            part = parts.get_part(part_id)
            self.add_part_combo.addItem(f"{part.vendor} {part.id}: {part.description}", part.id)
        add_part_button = QPushButton("Add part")
        add_part_button.clicked.connect(self._add_part)
        part_row.addWidget(self.add_part_combo, 1)
        part_row.addWidget(add_part_button)
        layout.addLayout(part_row)

        self.remove_button = QPushButton("Remove selected")
        self.remove_button.clicked.connect(self._remove_selected_component)
        layout.addWidget(self.remove_button)

        self.panel_title = QLabel("Component")
        self.panel_title.setObjectName("title")
        layout.addWidget(self.panel_title)

        self.panel_scroll = QScrollArea()
        self.panel_scroll.setWidgetResizable(True)
        layout.addWidget(self.panel_scroll, 1)
        self._clear_panel()
        return tab

    # ==================================================================
    # Log and errors
    # ==================================================================

    def _log(self, message: str):
        self.log_text.appendPlainText(message.rstrip())

    def _error(self, title: str, message: str):
        QMessageBox.critical(self, title, message)

    def _fail(self, title: str, message: str, exc: BaseException):
        """Report a caught exception: full traceback on the terminal and in
        the console, then the error dialog."""
        errors.report(exc, title)
        self._error(title, message)

    def _run_logged(self, action, success_message: str | None = None):
        # Output goes to the terminal as it is printed and, once the action
        # is over, to the console.
        buffer = io.StringIO()
        out = errors.Tee(sys.__stdout__, buffer)
        err = errors.Tee(sys.__stderr__, buffer)
        try:
            with redirect_stdout(out), redirect_stderr(err):
                result = action()
        except Exception as exc:
            output = buffer.getvalue().strip()
            if output:
                self._log(output)
            self._fail("Error", str(exc), exc)
            return None
        output = buffer.getvalue().strip()
        if output:
            self._log(output)
        if success_message:
            self._log(success_message)
            self.statusBar().showMessage(success_message, 5000)
        return result

    # ==================================================================
    # Panel helpers
    # ==================================================================

    def _clear_panel(self):
        """New empty form in the scrolled panel."""
        if self.move_vars:  # leaving the move panel: keep its values
            self._store_move_settings()
            self.move_vars = {}
        body = QWidget()
        self.panel_form = QFormLayout(body)
        self.panel_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        self.panel_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        # The panel is often rebuilt from a signal of one of its own fields
        # (Return in a line edit, Apply button, combo box change): deleting
        # that field at once makes Qt use a freed widget when the signal
        # returns (segfault). Take the old body out and delete it later.
        _defer_delete(self.panel_scroll.takeWidget())
        self.panel_scroll.setWidget(body)

    def _add_subtitle(self, text: str):
        label = QLabel(text)
        label.setObjectName("subtitle")
        self.panel_form.addRow(label)

    def _add_note(self, text: str):
        label = QLabel(text)
        label.setObjectName("muted")
        label.setWordWrap(True)
        self.panel_form.addRow(label)

    def _add_entry(self, label: str, value, kind: str = "float") -> TextField:
        field = TextField(value, kind, on_return=self._apply_active_panel)
        self.panel_form.addRow(label, field.widget)
        return field

    def _add_combobox(self, label: str, value, values, callback=None) -> ChoiceField:
        field = ChoiceField(
            value, values,
            on_change=callback if callback is not None else self._apply_active_panel,
        )
        self.panel_form.addRow(label, field.widget)
        return field

    def _add_checkbox(self, text: str, value) -> BoolField:
        field = BoolField(value, text)
        self.panel_form.addRow(field.widget)
        return field

    def _add_buttons(self, *buttons):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 10, 0, 0)
        for text, slot in buttons:
            button = QPushButton(text)
            button.clicked.connect(slot)
            layout.addWidget(button)
        self.panel_form.addRow(row)

    def _apply_active_panel(self):
        if self.panel_mode == "component":
            self._apply_component_changes()
        elif self.panel_mode == "trace":
            self._apply_trace_settings()
        elif self.panel_mode == "move":
            self._store_move_settings()

    # ==================================================================
    # Component panel
    # ==================================================================

    def _show_component_panel(self):
        self.panel_mode = "component"
        self.panel_title.setText("Component parameters")
        self._clear_panel()
        self.component_vars = {}

        if self.selected_index is None:
            self._add_note("Select a component on the plot.")
            self.remove_button.setEnabled(False)
            self.statusBar().clearMessage()
            return
        self.remove_button.setEnabled(True)

        spec = self.model.components[self.selected_index]
        info = component_info(spec.component_type)
        self.statusBar().showMessage(f"{spec.name} ({spec.component_type})")
        heading = QLabel(spec.component_type + (f"  ·  {spec.part}" if spec.part else ""))
        heading.setObjectName("subtitle")
        self.panel_form.addRow(heading)
        if spec.part:
            try:
                self._add_note(parts.get_part(spec.part).summary())
            except KeyError:
                self._add_note(f"Part {spec.part} is not in the catalogue.")

        self.component_vars["name"] = self._add_entry("Name", spec.name, "str")
        for group, values in (("position", spec.position), ("rotation", spec.rotation_deg)):
            self._add_subtitle("Position [mm]" if group == "position" else "Rotation [deg]")
            for axis, value in zip(AXIS_NAMES, values):
                self.component_vars[f"{group}_{axis}"] = self._add_entry(
                    axis.upper(), float(value)
                )

        if info.parameters:
            self._add_subtitle("Parameters")
        for parameter in info.parameters:
            value = spec.params.get(parameter.name, parameter.default)
            label = parameter_label(parameter.name)
            if parameter.kind == "material":
                name, n = _material_value(value)
                self.component_vars[parameter.name] = self._add_combobox(
                    label, name, material_names()
                )
                self.component_vars[f"{parameter.name}.n"] = self._add_entry(
                    f"{label} n", round(material_index(name, n), 6)
                )
            elif parameter.kind == "bool":
                self.component_vars[parameter.name] = self._add_checkbox(label, value)
            elif parameter.name in ("coating", "back_coating", "response"):
                names = (coatings.response_names() if parameter.name == "response"
                         else coatings.coating_names())
                self.component_vars[parameter.name] = self._add_combobox(
                    label + " (curve)", value, ["", *names]
                )
            else:
                self.component_vars[parameter.name] = self._add_entry(
                    label, value, parameter.kind if parameter.kind in ("int", "str") else "float"
                )

        doc = info.doc.split("\n\n")[0]
        if doc:
            self._add_note(" ".join(doc.split()))
        self._add_buttons(("Apply", self._apply_component_changes))

    def _read_component_vars(self, spec: ComponentSpec):
        """Copy the panel values into ``spec`` (may raise on invalid input)."""
        info = component_info(spec.component_type)
        spec.name = self.component_vars["name"].get().strip()
        if not spec.name:
            raise ValueError("Component name cannot be empty.")
        spec.position = [
            float(self.component_vars[f"position_{axis}"].get()) for axis in AXIS_NAMES
        ]
        spec.rotation_deg = [
            float(self.component_vars[f"rotation_{axis}"].get()) for axis in AXIS_NAMES
        ]
        params = dict(spec.params)
        for parameter in info.parameters:
            field = self.component_vars.get(parameter.name)
            if field is None:
                continue
            if parameter.kind == "material":
                name = field.get()
                n = float(self.component_vars[f"{parameter.name}.n"].get())
                params[parameter.name] = {"name": name, "n": material_index(name, n)}
            else:
                params[parameter.name] = field.get()
        spec.params = params

    def _apply_component_changes(self):
        if self.selected_index is None:
            return
        spec = self.model.components[self.selected_index]
        old_state = spec.to_dict()
        try:
            self._read_component_vars(spec)
            self.model.validate()
            self._clear_rays()
            self._rebuild_system()
        except Exception as exc:
            self.model.components[self.selected_index] = ComponentSpec.from_dict(old_state)
            self._rebuild_system()
            self._show_component_panel()
            self._fail("Invalid component parameters", f"Invalid component parameters: {exc}", exc)
            return
        self._render_scene()
        self._show_component_panel()

    def _update_component_vars_from_spec(self, spec: ComponentSpec):
        """Refresh position/rotation fields while dragging, without rebuilding the panel."""
        if not self.component_vars:
            return
        self.component_vars["name"].set(spec.name)
        for axis, value in zip(AXIS_NAMES, spec.position):
            self.component_vars[f"position_{axis}"].set(round(float(value), 6))
        for axis, value in zip(AXIS_NAMES, spec.rotation_deg):
            self.component_vars[f"rotation_{axis}"].set(round(float(value), 6))

    # ==================================================================
    # Trace panel
    # ==================================================================

    def _show_trace_panel(self):
        self.panel_mode = "trace"
        self.panel_title.setText("Ray tracing parameters")
        self._clear_panel()
        self.trace_vars = {}
        self.remove_button.setEnabled(False)
        self.source_index = min(self.source_index, len(self.model.sources) - 1)
        source = self._source()

        names = [self.model.source_name(i) for i in range(len(self.model.sources))]
        self.trace_vars["source"] = self._add_combobox(
            "Source", names[self.source_index], names, callback=self._select_source,
        )
        self._add_buttons(("Add source", self._add_source), ("Remove source", self._remove_source))
        presets = parts.part_ids(sources=True)
        if presets:
            self.trace_vars["preset"] = self._add_combobox(
                "Catalogue preset", presets[0], presets, callback=lambda: None
            )
            self._add_buttons(("Apply preset", self._apply_source_preset))
        self.trace_vars["name"] = self._add_entry("Name", source.name, "str")
        self.trace_vars["kind"] = self._add_combobox(
            "Source type", source.kind, ["single", "bundle", "cone", "fiber"],
            # Other fields for a fibre: apply, then rebuild the panel.
            callback=lambda: self._apply_trace_settings() and self._show_trace_panel(),
        )
        self._add_subtitle("Position [mm]")
        for axis, value in zip(AXIS_NAMES, source.position):
            self.trace_vars[f"position_{axis}"] = self._add_entry(axis.upper(), float(value))
        self._add_subtitle("Direction")
        for axis, value in zip(AXIS_NAMES, source.direction):
            self.trace_vars[f"direction_{axis}"] = self._add_entry(axis.upper(), float(value))
        self._add_subtitle("Beam")
        if source.kind == "fiber":
            self.trace_vars["core_diameter"] = self._add_entry(
                "Fibre core diameter [µm]", float(source.core_diameter)
            )
            self.trace_vars["na"] = self._add_entry("Fibre NA", float(source.na))
            self.trace_vars["collimator_f"] = self._add_entry(
                "Collimator focal length [mm]", float(source.collimator_f)
            )
            self._add_note(fiber_summary(source))
        else:
            self.trace_vars["radius"] = self._add_entry(
                "Bundle radius [mm]", float(source.radius)
            )
        if source.kind == "cone":
            self.trace_vars["focus_distance"] = self._add_entry(
                "Focus distance [mm] (< 0: diverging)", float(source.focus_distance)
            )
            self.trace_vars["obscuration"] = self._add_entry(
                "Central obscuration (diameter ratio)", float(source.obscuration)
            )
        self.trace_vars["n_rays"] = self._add_entry("Number of rays", int(source.n_rays), "int")
        # Empty seed: new random bundle at every trace.
        self.trace_vars["seed"] = self._add_entry(
            "Random seed (empty = random)", "" if source.seed is None else source.seed, "str"
        )
        self._add_subtitle("Polarization")
        for key, label in (
            ("polarization_deg", "Polarization angle [deg]"),
            ("ellipticity_deg", "Ellipticity [deg] (±45: circular)"),
        ):
            self.trace_vars[key] = self._add_entry(label, float(getattr(source, key)))
        self.trace_vars["polarized"] = self._add_checkbox(
            "Polarized (unchecked: natural light)", source.polarized
        )
        self._add_spectrum_fields(source)
        self._add_subtitle("Display")
        self.trace_vars["color"] = ColorField(source.color, on_change=self._apply_trace_settings)
        self.panel_form.addRow("Source colour", self.trace_vars["color"].widget)
        self._add_buttons(("Apply", self._apply_trace_settings), ("Trace", self._trace_rays))

    def _add_spectrum_fields(self, source):
        """Monochromatic wavelength, or broadband spectrum (black body, file)."""
        self._add_subtitle("Spectrum")
        self.trace_vars["spectrum"] = self._add_combobox(
            "Spectrum", source.spectrum, ["mono", "blackbody", "file"],
            # Other fields: apply, then rebuild the panel.
            callback=lambda: self._apply_trace_settings() and self._show_trace_panel(),
        )
        if source.spectrum == "mono":
            self.trace_vars["wavelength"] = self._add_entry(
                "Wavelength [m]", float(source.wavelength)
            )
            return
        if source.spectrum == "blackbody":
            self.trace_vars["temperature"] = self._add_entry(
                "Temperature [K] (Sun: 5800)", float(source.temperature)
            )
        else:
            self.trace_vars["spectrum_file"] = PathField(
                source.spectrum_file, "Spectrum file",
                "Spectra (*.txt *.dat *.csv);;All files (*)",
                on_return=self._apply_trace_settings,
            )
            self.panel_form.addRow("File (x, density)", self.trace_vars["spectrum_file"].widget)
            self.trace_vars["spectrum_unit"] = self._add_combobox(
                "x unit", source.spectrum_unit, ["cm-1", "nm"]
            )
        self.trace_vars["sigma_min"] = self._add_entry("Min wavenumber [cm-1]", float(source.sigma_min))
        self.trace_vars["sigma_max"] = self._add_entry("Max wavenumber [cm-1]", float(source.sigma_max))
        self.trace_vars["n_wavelengths"] = self._add_entry(
            "Number of wavelengths", int(source.n_wavelengths), "int"
        )
        self.trace_vars["spectral_sampling"] = self._add_combobox(
            "Sampling", source.spectral_sampling, ["grid", "random"]
        )
        self._add_note(spectrum_summary(source))

    def _source(self) -> SourceSpec:
        """Source edited in the trace panel."""
        return self.model.sources[self.source_index]

    def _select_source(self):
        """Show another source in the trace panel (current one applied first)."""
        name = self.trace_vars["source"].get()
        if not self._apply_trace_settings():
            return
        names = [self.model.source_name(i) for i in range(len(self.model.sources))]
        if name in names:
            self.source_index = names.index(name)
        self._show_trace_panel()
        self._render_scene()

    def _add_source(self):
        """New source: a copy of the current one, shifted, with its own colour."""
        if not self._apply_trace_settings():
            return
        spec = SourceSpec.from_dict(asdict(self._source()))
        spec.name = ""
        spec.color = ""
        spec.position = [spec.position[0], spec.position[1] + 5.0, spec.position[2]]
        self.model.sources.append(spec)
        self.source_index = len(self.model.sources) - 1
        self._clear_rays()
        self._rebuild_system()
        self._show_trace_panel()
        self._render_scene()
        self._log(f"Added source {self.model.source_name(self.source_index)}.")

    def _remove_source(self):
        if len(self.model.sources) < 2:
            self._error("Error", "A layout needs at least one source.")
            return
        name = self.model.source_name(self.source_index)
        del self.model.sources[self.source_index]
        self.source_index = max(0, self.source_index - 1)
        self._clear_rays()
        self._rebuild_system()
        self._show_trace_panel()
        self._render_scene()
        self._log(f"Removed source {name}.")

    def _apply_trace_settings(self) -> bool:
        old_state = asdict(self._source())
        try:
            source = self._source()
            name = self.trace_vars["name"].get().strip()
            others = {
                self.model.source_name(i) for i in range(len(self.model.sources))
                if i != self.source_index
            }
            if name and name in others:
                raise ValueError(f"Another source is named {name!r}.")
            source.name = name
            source.kind = self.trace_vars["kind"].get()
            source.position = [
                float(self.trace_vars[f"position_{axis}"].get()) for axis in AXIS_NAMES
            ]
            source.direction = [
                float(self.trace_vars[f"direction_{axis}"].get()) for axis in AXIS_NAMES
            ]
            self._read_spectrum_fields(source)
            source.color = self.trace_vars["color"].get()
            for name in ("radius", "core_diameter", "na", "collimator_f", "focus_distance", "obscuration"):
                if name in self.trace_vars:
                    setattr(source, name, float(self.trace_vars[name].get()))
            source.n_rays = int(self.trace_vars["n_rays"].get())
            seed = self.trace_vars["seed"].get().strip()
            source.seed = int(seed) if seed else None
            source.polarization_deg = float(self.trace_vars["polarization_deg"].get())
            source.ellipticity_deg = float(self.trace_vars["ellipticity_deg"].get())
            source.polarized = bool(self.trace_vars["polarized"].get())
            self._clear_rays()
            self._rebuild_system()
        except Exception as exc:
            self.model.sources[self.source_index] = SourceSpec(**old_state)
            self._rebuild_system()
            self._show_trace_panel()
            self._fail("Invalid trace settings", f"Invalid trace settings: {exc}", exc)
            return False
        self._render_scene()
        return True

    def _apply_source_preset(self):
        part_id = self.trace_vars["preset"].get()
        source = self._source()
        old_state = asdict(source)
        try:
            parts.apply_source(part_id, source)
            self._clear_rays()
            self._rebuild_system()
        except Exception as exc:
            self.model.sources[self.source_index] = SourceSpec(**old_state)
            self._rebuild_system()
            self._fail("Invalid preset", f"Cannot apply {part_id}: {exc}", exc)
        self._show_trace_panel()
        self._render_scene()
        self._log(f"Source {self.model.source_name(self.source_index)}: preset {part_id}.")

    def _read_spectrum_fields(self, source):
        source.spectrum = self.trace_vars["spectrum"].get()
        for name, kind in (
            ("wavelength", float), ("temperature", float), ("sigma_min", float),
            ("sigma_max", float), ("n_wavelengths", int), ("spectral_sampling", str),
            ("spectrum_file", str), ("spectrum_unit", str),
        ):
            field = self.trace_vars.get(name)
            if field is not None:
                setattr(source, name, kind(field.get()))

    def _update_trace_vars_from_source(self):
        """Update the trace panel without rebuilding it (source dragged)."""
        if not self.trace_vars:
            return
        source = self._source()
        self.trace_vars["kind"].set(source.kind)
        for axis, value in zip(AXIS_NAMES, source.position):
            self.trace_vars[f"position_{axis}"].set(round(float(value), 6))
        for axis, value in zip(AXIS_NAMES, source.direction):
            self.trace_vars[f"direction_{axis}"].set(round(float(value), 6))

    def _trace_rays(self):
        if self.panel_mode != "trace":
            self._show_trace_panel()
        if not self._apply_trace_settings():
            return

        def action():
            self._rebuild_system()
            return self.system.trace()

        for index, spec in enumerate(self.model.sources):
            if spec.spectrum != "mono":
                self._log(f"{self.model.source_name(index)}: {spectrum_summary(spec)}")
        rays = self._run_logged(action, success_message="Ray tracing completed.")
        if rays is None:
            return
        self.current_rays = rays
        self._render_scene()
        for detector in self.system.detectors:
            self._log(
                f"{detector.name}: intensity={detector.intensity:.6f}, power={detector.power:.6f}"
            )
        # How the rays ended, e.g. "detector: 62, left the system: 4".
        reasons = Counter((ray.termination_reason or "unknown").split(":")[0] for ray in rays)
        self._log(
            "Ray terminations: "
            + ", ".join(f"{reason}: {count}" for reason, count in reasons.most_common())
        )

    # ==================================================================
    # Move panel
    # ==================================================================

    def _show_move_panel(self):
        self.panel_mode = "move"
        self.panel_title.setText("Movement parameters")
        self._clear_panel()
        self.move_vars = {}
        self.remove_button.setEnabled(False)
        choices = self.move_choices

        names = [component.name for component in self.model.components]
        if names and choices["component"] not in names:
            choices["component"] = (
                self.model.components[self.selected_index].name
                if self.selected_index is not None
                else names[0]
            )
        self.move_vars["component"] = self._add_combobox(
            "Component", choices["component"], names, callback=self._refresh_move_ranges
        )
        self.move_vars["axis"] = self._add_combobox(
            "Axis", choices["axis"], AXIS_NAMES, callback=self._refresh_move_ranges
        )

        detector_names = [
            c.name for c in self.model.components if c.component_type == "Detector"
        ]
        if detector_names:
            if choices["detector_1"] not in detector_names:
                choices["detector_1"] = detector_names[0]
            if choices["detector_2"] not in detector_names:
                choices["detector_2"] = detector_names[1 if len(detector_names) > 1 else 0]
            for key, label in (("detector_1", "Detector 1"), ("detector_2", "Detector 2")):
                self.move_vars[key] = self._add_combobox(
                    label, choices[key], detector_names,
                    callback=lambda k=key: self._remember_move_choice(k),
                )

        minimum, maximum = choices["minimum"], choices["maximum"]
        if minimum is None or maximum is None:
            spec = self._find_component_by_name(choices["component"])
            center = spec.position[AXIS_INDEX[choices["axis"]]] if spec is not None else 0.0
            minimum, maximum = float(center) - 1.0, float(center) + 1.0
        self.move_vars["minimum"] = self._add_entry("Min position [mm]", float(minimum))
        self.move_vars["maximum"] = self._add_entry("Max position [mm]", float(maximum))
        self.move_vars["points"] = self._add_entry("Number of points", int(choices["points"]), "int")
        self._add_buttons(("Run move scan", self._run_move_scan))

    def _store_move_settings(self):
        """Copy the move panel values into ``move_choices`` and save them
        (setting "move_scan"), so that they come back next time."""
        for key in ("component", "axis", "detector_1", "detector_2"):
            if key in self.move_vars:
                self.move_choices[key] = self.move_vars[key].get()
        for key, kind in (("minimum", float), ("maximum", float), ("points", int)):
            try:
                self.move_choices[key] = kind(self.move_vars[key].get())
            except (KeyError, ValueError):
                pass  # keep the last valid value
        try:
            set_setting("move_scan", dict(self.move_choices))
        except Exception as exc:
            self._log(f"Warning: move settings not saved ({exc}).")

    def _remember_move_choice(self, key: str):
        self.move_choices[key] = self.move_vars[key].get()
        if key.startswith("detector"):
            self._store_move_settings()

    def _refresh_move_ranges(self):
        if self.panel_mode != "move":
            return
        self._remember_move_choice("component")
        self._remember_move_choice("axis")
        spec = self._find_component_by_name(self.move_choices["component"])
        if spec is None:
            return
        # New component or axis: same range width, centred on its position.
        try:
            half = abs(float(self.move_vars["maximum"].get())
                       - float(self.move_vars["minimum"].get())) / 2
        except ValueError:
            half = 1.0
        center = float(spec.position[AXIS_INDEX[self.move_choices["axis"]]])
        self.move_vars["minimum"].set(round(center - half, 9))
        self.move_vars["maximum"].set(round(center + half, 9))
        self._store_move_settings()

    def _run_move_scan(self):
        component = self._find_component_by_name(self.move_vars["component"].get())
        if component is None:
            self._error("Error", "Select a component to move.")
            return
        axis_name = self.move_vars["axis"].get()
        axis_index = AXIS_INDEX[axis_name]
        try:
            minimum = float(self.move_vars["minimum"].get())
            maximum = float(self.move_vars["maximum"].get())
            points = int(self.move_vars["points"].get())
        except ValueError as exc:
            self._fail("Error", f"Invalid scan settings: {exc}", exc)
            return
        if points < 2:
            self._error("Error", "Number of points must be at least 2.")
            return
        if minimum > maximum:
            self._error("Error", "Min position must be less than or equal to max position.")
            return
        if "detector_1" not in self.move_vars:
            self._error("Error", "Select two detectors for the move scan.")
            return
        detector_1_name = self.move_vars["detector_1"].get()
        detector_2_name = self.move_vars["detector_2"].get()
        available = {detector.name for detector in self.system.detectors}
        if detector_1_name not in available or detector_2_name not in available:
            self._error(
                "Error", "Selected detectors are not available in the current architecture."
            )
            return

        self._store_move_settings()
        positions = np.linspace(minimum, maximum, points)
        original_position = list(component.position)
        had_rays = self.current_rays is not None

        def action():
            values_1, values_2 = [], []
            try:
                for value in positions:
                    component.position[axis_index] = float(value)
                    system = self.model.build_system()
                    system.trace()
                    values_1.append(system.detector_by_name(detector_1_name).intensity)
                    values_2.append(system.detector_by_name(detector_2_name).intensity)
            finally:
                component.position = list(original_position)
            return np.asarray(values_1), np.asarray(values_2)

        result = None
        try:
            result = self._run_logged(action, success_message="Move scan completed.")
        finally:
            component.position = list(original_position)
            self._rebuild_system()
            if had_rays:
                self.current_rays = self.system.trace()
            else:
                self._clear_rays()
            self._render_scene()
        if result is None:
            return
        self._show_move_result_window(
            component.name, axis_name, positions, *result, detector_1_name, detector_2_name
        )

    def _show_move_result_window(
        self, component_name, axis_name, positions, detector_1, detector_2,
        detector_1_name, detector_2_name,
    ):
        window = QDialog(self)
        window.setWindowTitle(f"Move scan - {component_name}")
        window.resize(900, 500)
        with matplotlib.rc_context(self.theme.mpl_rc()):
            figure = Figure(figsize=(8, 4), dpi=100)
            ax = figure.add_subplot(111)
            ax.plot(positions, detector_1, label=detector_1_name)
            ax.plot(positions, detector_2, label=detector_2_name)
            ax.set_xlabel(f"{component_name} {axis_name.upper()} position [mm]")
            ax.set_ylabel("Intensity")
            ax.grid(True)
            ax.legend()
            figure.tight_layout()
        layout = QVBoxLayout(window)
        layout.addWidget(FigureCanvasQTAgg(figure))
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        window.show()
        self.move_result_window = window

    # ==================================================================
    # Config tab
    # ==================================================================

    def _build_config_panel(self):
        """One entry per setting of the core (tracing) and of the display."""
        old_layout = self.config_tab.layout()
        if old_layout is not None:
            # Called from the Apply button or a Return in a field of this
            # panel: delete the old widgets later, not during their signal.
            while old_layout.count():
                _defer_delete(old_layout.takeAt(0).widget())
            _defer_delete(old_layout)
        outer = QVBoxLayout(self.config_tab)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        form = QFormLayout(body)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.config_vars = {}
        for title, settings in SETTING_GROUPS:
            label = QLabel(title)
            label.setObjectName("subtitle")
            form.addRow(label)
            for name, value in settings.as_dict().items():
                if isinstance(value, bool):
                    field = BoolField(value)
                else:
                    field = TextField(value, "str", on_return=self._apply_config)
                form.addRow(name, field.widget)
                self.config_vars[name] = (settings, field)
                description = settings.description(name)
                if description:
                    note = QLabel(description)
                    note.setObjectName("muted")
                    note.setWordWrap(True)
                    form.addRow(note)
        button = QPushButton("Apply")
        button.clicked.connect(self._apply_config)
        form.addRow(button)
        scroll.setWidget(body)

    def _apply_config(self):
        """Validate, apply in memory and persist the configuration values."""
        try:
            for name, (settings, field) in self.config_vars.items():
                settings.update({name: field.get()})
        except Exception as exc:
            self._fail("Invalid value", str(exc), exc)
            return
        try:
            for name, (settings, _) in self.config_vars.items():
                set_setting(name, getattr(settings, name))
        except Exception as exc:
            self._fail("Save error", str(exc), exc)
            return
        self._log("Configuration saved.")
        self._build_config_panel()
        self._render_scene()

    # ==================================================================
    # Model
    # ==================================================================

    def _rebuild_system(self):
        self.system = self.model.build_system()
        # Built components by name, used for picking.
        self.system.display_objects = {
            component.name: component for component in self.system.components
        }

    def _clear_rays(self):
        self.current_rays = None

    def _find_component_by_name(self, name: str):
        for component in self.model.components:
            if component.name == name:
                return component
        return None

    def _selected_name(self) -> str | None:
        if self.selected_index is None or self.selected_index >= len(self.model.components):
            return None
        return self.model.components[self.selected_index].name

    def _add_part(self):
        part_id = self.add_part_combo.currentData()
        if not part_id:
            return
        try:
            spec = self.model.add_part(part_id)
            self.selected_index = len(self.model.components) - 1
            self._clear_rays()
            self._rebuild_system()
        except Exception as exc:
            if self.model.components and self.model.components[-1].part == part_id:
                self.model.components.pop()
            self.selected_index = None
            self._rebuild_system()
            self._fail("Invalid part", f"Cannot add part {part_id}: {exc}", exc)
            return
        self._show_component_panel()
        self._render_scene()
        self._log(f"Added {spec.name} ({part_id}).")

    def _add_component(self):
        spec = self.model.add_component(self.add_type_combo.currentText())
        try:
            self.selected_index = len(self.model.components) - 1
            self._clear_rays()
            self._rebuild_system()
        except Exception as exc:
            self.model.components.pop()
            self.selected_index = None
            self._rebuild_system()
            self._fail("Invalid component parameters", f"Invalid component parameters: {exc}", exc)
            return
        self._show_component_panel()
        self._render_scene()
        self._log(f"Added component {spec.name}.")

    def _remove_selected_component(self):
        if self.selected_index is None:
            return
        removed_index = self.selected_index
        removed = self.model.components.pop(removed_index)
        self.selected_index = None
        try:
            self._clear_rays()
            self._rebuild_system()
        except Exception as exc:
            self.model.components.insert(removed_index, removed)
            self.selected_index = removed_index
            self._rebuild_system()
            self._fail("Invalid component removal", f"Invalid component removal: {exc}", exc)
            return
        self._show_component_panel()
        self._render_scene()
        self._log(f"Removed component {removed.name}.")

    # ==================================================================
    # Files
    # ==================================================================

    def _set_model(self, model: Layout, path=None, message=""):
        self.model = model
        self.current_file = path
        self.selected_index = None
        self.source_index = 0
        self.move_choices.update(component="", detector_1="", detector_2="")
        self._clear_rays()
        self._rebuild_system()
        self._show_component_panel()
        self._render_scene(preserve_limits=False, reset_camera=True)
        if message:
            self._log(message)

    def _save_architecture_as(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save architecture", get_dialog_directory(self.current_file),
            "JSON files (*.json)",
        )
        if not path:
            return
        if not path.endswith(".json"):
            path += ".json"
        self._run_logged(
            lambda: self.model.save_json(path),
            success_message=f"Architecture saved to {path}.",
        )
        self.current_file = path
        set_last_directory(Path(path).parent)
        set_setting("last_architecture", path)

    def _save_architecture(self):
        if not self.current_file:
            self._save_architecture_as()
            return
        self._run_logged(
            lambda: self.model.save_json(self.current_file),
            success_message=f"Saved {self.current_file}",
        )

    def _load_architecture(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, "Load architecture", get_dialog_directory(self.current_file),
                "Layouts (*.json);;Zemax files (*.zmx *.ZMX)",
            )
        if not path:
            return

        def action():
            if Path(path).suffix.lower() == ".zmx":
                model = read_zmx(path).to_layout()
                model.build_system()
                set_last_directory(Path(path).parent)
                self._set_model(model)  # no path: never save over the Zemax file
                return
            model = Layout.load_json(path)
            model.build_system()
            set_setting("last_architecture", str(path))
            set_last_directory(Path(path).parent)
            self._set_model(model, path)

        self._run_logged(action, success_message=f"Architecture loaded from {path}.")

    def _new_architecture(self):
        self._set_model(Layout(), message="Created new architecture.")

    def _new_from_preset(self, preset_name: str):
        try:
            model = PRESETS[preset_name]()
        except FileNotFoundError as exc:  # design files not distributed with rays
            self._fail("Preset not available", str(exc), exc)
            return
        self._set_model(model, message=f"Created new architecture from preset {preset_name}.")

    # ==================================================================
    # Views
    # ==================================================================

    def _set_view(self, view: str):
        if view == "3d":
            self._show_view_3d()
            return
        self.view_stack.setCurrentWidget(self.canvas)
        self.current_view = view
        self.view_2d = view
        self.view_actions[view].setChecked(True)
        self._render_scene(preserve_limits=False)

    def _show_view_3d(self):
        """Show the read-only 3D view (pyvista) in place of the 2D plot."""
        if not viz3d.available_qt():
            self._log("The 3D view needs pyvista and pyvistaqt (pip install rays[3d]).")
            self.view_actions[self.current_view].setChecked(True)
            return
        if self.view_3d is None:
            from ..viz3d.qtview import QtView3D

            self.view_3d = QtView3D(
                self.view_stack,
                background=self.theme.background_3d,
                label_color=self.theme.text,
                color_of=self.theme.component_color,
                on_pick=self._on_pick_3d,
            )
            self.view_stack.addWidget(self.view_3d)
        self.view_stack.setCurrentWidget(self.view_3d)
        self.current_view = "3d"
        self.view_actions["3d"].setChecked(True)
        self._render_scene()

    def _on_pick_3d(self, name: str | None):
        """Select the component clicked in the 3D view (None: clicked beside)."""
        names = [spec.name for spec in self.model.components]
        if name not in names:
            return

        def select():
            self.selected_index = names.index(name)
            self._show_component_panel()
            self._render_scene()

        # Leave the VTK event handler before rebuilding the scene.
        QTimer.singleShot(0, select)

    def _render_scene(self, preserve_limits: bool = True, reset_camera: bool = False):
        if self.current_view == "3d":
            self.view_3d.set_scene(
                self.system,
                rays=self.current_rays,
                source=self.model.sources,
                source_labels=[
                    self.model.source_name(i) for i in range(len(self.model.sources))
                ],
                selected=self._selected_name(),
                keep_camera=not reset_camera,
            )
            return
        with matplotlib.rc_context(self.theme.mpl_rc()):
            self._draw_2d(preserve_limits)
        self.canvas.draw_idle()

    def _draw_2d(self, preserve_limits: bool):
        view = self.current_view
        current_limits = None
        if preserve_limits and self.axes.has_data():
            current_limits = (self.axes.get_xlim(), self.axes.get_ylim())
        self.axes.clear()
        # clear() keeps the colours of the axes: apply the theme's.
        colors = self.theme
        self.axes.set_facecolor(colors.plot)
        for spine in self.axes.spines.values():
            spine.set_edgecolor(colors.grid)
        self.axes.tick_params(colors=colors.text_muted, labelcolor=colors.text_muted)
        selected = self._selected_name()
        projected_limits = []
        for component in self.system.components:
            color = (
                self.theme.accent if component.name == selected
                else self.theme.component_color(type(component).__name__)
            )
            plot_component(component, view=view, ax=self.axes, color=color)
            projected_limits.extend(_projected_points(component, view))

        colors = [source_color(spec, i) for i, spec in enumerate(self.model.sources)]
        for index, spec in enumerate(self.model.sources):
            source_xy = _project_point(spec.position, view)
            direction_xy = _project_vector(spec.direction, view)
            projected_limits.append(source_xy)
            self.axes.plot(
                [source_xy[0]], [source_xy[1]], marker="*", color=colors[index] or "gold",
                markersize=14, zorder=40,
            )
            self.axes.annotate(
                self.model.source_name(index), xy=source_xy, xytext=(6, 6),
                textcoords="offset points", fontsize=8,
            )
            self.axes.arrow(
                source_xy[0], source_xy[1], direction_xy[0] * 10.0, direction_xy[1] * 10.0,
                width=0.15, color=colors[index] or "goldenrod", length_includes_head=True,
                zorder=30,
            )
        if self.current_rays is not None:
            key = (id(self.current_rays), view)
            if getattr(self, "_segment_cache", (None,))[0] != key:
                self._segment_cache = (key, ray_segments(self.current_rays, view))
            segments = self._segment_cache[1]
            if segments is not None:
                for index, (seg, level, escaped) in segments.items():
                    color = colors[index] if index < len(colors) else None
                    plot_segments(seg, level, escaped, ax=self.axes, color=color)
                    if len(seg):
                        projected_limits.extend(seg.reshape(-1, 2))
            else:
                groups = {}
                for ray in self.current_rays:
                    groups.setdefault(ray.source_index, []).append(ray)
                for index, group in groups.items():
                    color = colors[index] if index < len(colors) else None
                    for path in plot_rays(group, view=view, ax=self.axes, color=color):
                        projected_limits.extend(path)

        self.axes.grid(True)
        self.axes.set_aspect("equal", adjustable="datalim")
        self.axes.set_title(view.upper())
        self.axes.set_xlabel(view[0].upper() + " [mm]")
        self.axes.set_ylabel(view[1].upper() + " [mm]")
        if current_limits is not None:
            self.axes.set_xlim(current_limits[0])
            self.axes.set_ylim(current_limits[1])
        else:
            self._autoscale(projected_limits)

    def _autoscale(self, points):
        if not len(points):
            self.axes.set_xlim(-60, 60)
            self.axes.set_ylim(-60, 60)
            return
        data = np.asarray(points)
        x_min, y_min = data.min(axis=0)
        x_max, y_max = data.max(axis=0)
        dx = max(x_max - x_min, 20.0)
        dy = max(y_max - y_min, 20.0)
        self.axes.set_xlim(x_min - 0.1 * dx, x_max + 0.1 * dx)
        self.axes.set_ylim(y_min - 0.1 * dy, y_max + 0.1 * dy)

    # ==================================================================
    # 2D mouse: select, drag (move, shift: rotate), pan, zoom
    # ==================================================================

    @staticmethod
    def _shift_pressed(event) -> bool:
        modifiers = getattr(event, "modifiers", None) or ()
        return "shift" in modifiers or (event.key is not None and "shift" in event.key.lower())

    def _on_button_press(self, event):
        if event.inaxes != self.axes or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return

        picked_source = self._pick_source(event.xdata, event.ydata)
        if picked_source is not None:
            self.selected_index = None
            if self.panel_mode == "trace" and picked_source != self.source_index:
                self._apply_trace_settings()
            self.source_index = picked_source
            self._show_trace_panel()
            self.drag_state = {
                "mode": "move_source",
                "start_xy": (event.xdata, event.ydata),
                "start_position": list(self._source().position),
            }
            return

        picked = self._pick_component(event.xdata, event.ydata)
        if picked is None:
            self.drag_state = {
                "mode": "pan",
                "start_xy": (event.x, event.y),
                "xlim": self.axes.get_xlim(),
                "ylim": self.axes.get_ylim(),
            }
            return

        self.selected_index = picked
        self._show_component_panel()
        self._render_scene()
        spec = self.model.components[picked]
        self.drag_state = {
            "mode": "rotate" if self._shift_pressed(event) else "move",
            "index": picked,
            "start_xy": (event.xdata, event.ydata),
            "start_position": list(spec.position),
            "start_rotation": list(spec.rotation_deg),
        }

    def _on_mouse_move(self, event):
        state = self.drag_state
        if state is None or event.inaxes != self.axes:
            return

        if state["mode"] == "pan":
            xlim, ylim = state["xlim"], state["ylim"]
            dx = (event.x - state["start_xy"][0]) * (xlim[1] - xlim[0]) / max(self.axes.bbox.width, 1)
            dy = (event.y - state["start_xy"][1]) * (ylim[1] - ylim[0]) / max(self.axes.bbox.height, 1)
            self.axes.set_xlim(xlim[0] - dx, xlim[1] - dx)
            self.axes.set_ylim(ylim[0] - dy, ylim[1] - dy)
            self.canvas.draw_idle()
            return

        if event.xdata is None or event.ydata is None:
            return
        i, j = VIEW_MAP[self.current_view]
        dx = event.xdata - state["start_xy"][0]
        dy = event.ydata - state["start_xy"][1]

        if state["mode"] == "move_source":
            position = list(state["start_position"])
            position[i] = _snap_drag_coordinate(position[i] + dx)
            position[j] = _snap_drag_coordinate(position[j] + dy)
            self._source().position = position
            self._clear_rays()
            self._rebuild_system()
            if self.panel_mode == "trace":
                self._update_trace_vars_from_source()
            self._render_scene()
            return

        spec = self.model.components[state["index"]]
        previous_position = list(spec.position)
        previous_rotation = list(spec.rotation_deg)
        if state["mode"] == "move":
            position = list(state["start_position"])
            position[i] = _snap_drag_coordinate(position[i] + dx)
            position[j] = _snap_drag_coordinate(position[j] + dy)
            spec.position = position
        else:
            axis = _screen_rotation_axis(self.current_view)
            rotation = list(state["start_rotation"])
            rotation[axis] = round(rotation[axis] + dx + dy)
            spec.rotation_deg = rotation

        self._clear_rays()
        try:
            self._rebuild_system()
        except Exception as exc:
            spec.position = previous_position
            spec.rotation_deg = previous_rotation
            self._rebuild_system()
            self._log(f"Drag update rejected: {exc}")
            errors.report(exc, "drag update rejected")
            return
        if self.panel_mode == "component":
            self._update_component_vars_from_spec(spec)
        self._render_scene()

    def _on_button_release(self, _event):
        self.drag_state = None

    def _on_scroll(self, event):
        if event.inaxes != self.axes or event.xdata is None or event.ydata is None:
            return
        scale = 0.9 if event.button == "up" else 1.1
        x_min, x_max = self.axes.get_xlim()
        y_min, y_max = self.axes.get_ylim()
        width, height = x_max - x_min, y_max - y_min
        if width == 0 or height == 0:
            return
        x_ratio = (event.xdata - x_min) / width
        y_ratio = (event.ydata - y_min) / height
        self.axes.set_xlim(
            event.xdata - width * scale * x_ratio, event.xdata + width * scale * (1 - x_ratio)
        )
        self.axes.set_ylim(
            event.ydata - height * scale * y_ratio, event.ydata + height * scale * (1 - y_ratio)
        )
        self.canvas.draw_idle()

    def _pick_tolerance(self) -> float:
        x_min, x_max = self.axes.get_xlim()
        y_min, y_max = self.axes.get_ylim()
        return max(1.5, 0.02 * max(x_max - x_min, y_max - y_min))

    def _pick_source(self, x: float, y: float) -> int | None:
        """Index of the source under (x, y), or None."""
        best, best_distance = None, self._pick_tolerance()
        for index, spec in enumerate(self.model.sources):
            source_xy = _project_point(spec.position, self.current_view)
            distance = np.linalg.norm(np.array([x, y]) - source_xy)
            if distance <= best_distance:
                best, best_distance = index, distance
        return best

    def _pick_component(self, x: float, y: float) -> int | None:
        tolerance = self._pick_tolerance()
        best_index, best_score = None, np.inf
        for index in range(len(self.model.components) - 1, -1, -1):
            element = self.system.display_objects.get(self.model.components[index].name)
            if element is None:
                continue
            projected = _element_projection(element, self.current_view)
            if projected is None:
                continue
            score = _projection_distance(projected, x, y)
            if score < best_score:
                best_index, best_score = index, score
        return best_index if best_score <= tolerance else None

    # ==================================================================
    # Shutdown
    # ==================================================================

    def restore_geometry(self):
        geometry = get_setting("qt_window_geometry")
        if geometry:
            self.restoreGeometry(QByteArray.fromBase64(geometry.encode()))

    def closeEvent(self, event):
        errors.set_console(None)
        if self.move_vars:
            self._store_move_settings()
        try:
            set_setting("last_view", self.view_2d)
            set_setting(
                "qt_window_geometry", bytes(self.saveGeometry().toBase64()).decode()
            )
            if self.current_file:
                set_setting("last_architecture", self.current_file)
        except Exception as exc:
            self._log(f"Warning while saving settings: {exc}")
        if self.view_3d is not None:
            # Destroy the VTK widget now, while the window is alive: left to
            # the garbage collector, its OpenGL context can be destroyed
            # after the Python objects its signals call (segfault).
            self.view_3d.close()
            self.view_stack.removeWidget(self.view_3d)
            sip.delete(self.view_3d)
            self.view_3d = None
        logger.set_logger(None)
        super().closeEvent(event)
