"""
Component parameter panel.

The panel is generated from the component's constructor signature
(:func:`rays.core.components.describe`): adding a new component class to
``rays.core.optics`` makes it editable here with no further work.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from ..core.components import component_info
from ..core.layout import ComponentSpec
from ..core.materials import CUSTOM, material_from_name, material_names
from .constants import AXIS_NAMES

#: Parameters whose value is a length in mm.
_LENGTH_PARAMETERS = {
    "width", "height", "thickness", "diameter", "outer_diameter", "aperture", "size",
}

#: Explicit labels for a few common parameter names.
_LABELS = {
    "R": "Reflectance",
    "T": "Transmittance",
    "front_R": "Front reflectance",
    "front_T": "Front transmittance",
    "back_R": "Back reflectance",
    "back_T": "Back transmittance",
    "phase_reflection": "Reflection phase [rad]",
    "material1": "Material 1",
    "material2": "Material 2",
    "radius": "Radius of curvature [mm] (0: flat)",
    "radius1": "Front radius [mm] (0: flat)",
    "radius2": "Back radius [mm] (0: flat)",
    "retardance": "Retardance [waves]",
    "design_wavelength_nm": "Design wavelength [nm]",
    "face_R": "Face reflectance",
    "Rs": "Rs (s reflectance)",
    "Ts": "Ts (s transmittance)",
    "Rp": "Rp (p reflectance)",
    "Tp": "Tp (p transmittance)",
}


def parameter_label(name: str) -> str:
    """Human-readable label of a constructor parameter, with its unit."""
    if name in _LABELS:
        return _LABELS[name]
    unit = ""
    if name in _LENGTH_PARAMETERS:
        unit = " [mm]"
    elif name.endswith("_deg"):
        name, unit = name[: -len("_deg")], " [deg]"
    return name.replace("_", " ").capitalize() + unit


def material_index(name: str, n) -> float:
    """Index shown next to a material (its value at 632.8 nm for named glasses)."""
    if name == CUSTOM:
        return float(n if n is not None else 1.5)
    return float(material_from_name(name).n(632.8e-9))


class ComponentPanelMixin:
    """Methods of the editor that build and apply the component panel."""

    def _show_component_panel(self):
        self.panel_mode = "component"
        self.panel_title.configure(text="Component parameters")
        self._clear_panel()
        self.component_vars = {}

        if self.selected_index is None:
            ttk.Label(self.panel_body, text="Select a component on the plot.").grid(
                row=0, column=0, sticky="w"
            )
            self.remove_button.state(["disabled"])
            return
        self.remove_button.state(["!disabled"])

        spec = self.model.components[self.selected_index]
        info = component_info(spec.component_type)
        row = 0

        ttk.Label(
            self.panel_body, text=spec.component_type, font=("TkDefaultFont", 10, "bold")
        ).grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1

        self.component_vars["name"] = tk.StringVar(value=spec.name)
        self._add_entry("Name", self.component_vars["name"], row)
        row += 1

        for group, values in (("position", spec.position), ("rotation", spec.rotation_deg)):
            title = "Position [mm]" if group == "position" else "Rotation [deg]"
            ttk.Label(self.panel_body, text=title).grid(
                row=row, column=0, columnspan=2, sticky="w", pady=(6, 0)
            )
            row += 1
            for axis, value in zip(AXIS_NAMES, values):
                variable = tk.DoubleVar(value=float(value))
                self.component_vars[f"{group}_{axis}"] = variable
                self._add_entry(axis.upper(), variable, row)
                row += 1

        if info.parameters:
            ttk.Label(self.panel_body, text="Parameters").grid(
                row=row, column=0, columnspan=2, sticky="w", pady=(6, 0)
            )
            row += 1

        for parameter in info.parameters:
            value = spec.params.get(parameter.name, parameter.default)
            label = parameter_label(parameter.name)
            if parameter.kind == "material":
                name, n = _material_value(value)
                name_var = tk.StringVar(value=name)
                n_var = tk.DoubleVar(value=round(material_index(name, n), 6))
                self.component_vars[parameter.name] = name_var
                self.component_vars[f"{parameter.name}.n"] = n_var
                self._add_combobox(label, name_var, material_names(), row)
                row += 1
                self._add_entry(f"{label} n", n_var, row)
            elif parameter.kind == "bool":
                variable = tk.BooleanVar(value=bool(value))
                self.component_vars[parameter.name] = variable
                ttk.Checkbutton(self.panel_body, text=label, variable=variable).grid(
                    row=row, column=0, columnspan=2, sticky="w", pady=2
                )
            else:
                variable = {
                    "float": tk.DoubleVar,
                    "int": tk.IntVar,
                    "str": tk.StringVar,
                }[parameter.kind](value=value)
                self.component_vars[parameter.name] = variable
                self._add_entry(label, variable, row)
            row += 1

        doc = info.doc.split("\n\n")[0]
        if doc:
            ttk.Label(
                self.panel_body, text=doc, wraplength=260, foreground="gray"
            ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(8, 0))
            row += 1

        ttk.Button(
            self.panel_body, text="Apply", command=self._apply_component_changes
        ).grid(row=row, column=0, columnspan=2, sticky="ew", pady=(10, 0))

    # ------------------------------------------------------------------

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
            variable = self.component_vars.get(parameter.name)
            if variable is None:
                continue
            if parameter.kind == "material":
                name = variable.get()
                n = float(self.component_vars[f"{parameter.name}.n"].get())
                params[parameter.name] = {"name": name, "n": material_index(name, n)}
            else:
                params[parameter.name] = variable.get()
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
            messagebox.showerror(
                "Invalid component parameters", f"Invalid component parameters: {exc}"
            )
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


def _material_value(value) -> tuple[str, float | None]:
    if isinstance(value, dict):
        return value["name"], value.get("n")
    if isinstance(value, str):
        return value, None
    # A Material default from the signature.
    from ..core.materials import material_to_name

    return material_to_name(value)
