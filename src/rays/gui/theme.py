"""
Dark and light themes of the editor.

The dark theme takes the colours of the IRFTS metrology GUI. A
:class:`Theme` gives the Qt stylesheet (:meth:`Theme.stylesheet`), the
matplotlib settings of the 2D plot (:meth:`Theme.mpl_rc`, used as an
``rc_context`` when drawing), the background and label colour of the 3D
view, and the colour of each component type (a few colours of
:mod:`rays.viz.style` disappear on a dark background and are lightened).

The chosen theme is saved in ``editor.json`` (key ``"ui_theme"``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..viz.style import component_color
from .settings import get_setting, set_setting

SETTING_KEY = "ui_theme"


@dataclass(frozen=True)
class Theme:
    name: str
    window: str
    panel: str
    plot: str
    button: str
    button_border: str
    button_hover: str
    button_pressed: str
    accent: str
    text: str
    text_muted: str
    grid: str
    #: Component colours of :mod:`rays.viz.style` replaced in this theme.
    color_overrides: dict = field(default_factory=dict)

    @property
    def background_3d(self) -> str:
        return self.plot

    def component_color(self, component_type: str) -> str:
        color = component_color(component_type)
        return self.color_overrides.get(color, color)

    def mpl_rc(self) -> dict:
        """matplotlib settings of the 2D plot."""
        return {
            "figure.facecolor": self.window,
            "axes.facecolor": self.plot,
            "axes.edgecolor": self.grid,
            "axes.labelcolor": self.text,
            "axes.titlecolor": self.text,
            "text.color": self.text,
            "xtick.color": self.text_muted,
            "ytick.color": self.text_muted,
            "grid.color": self.grid,
            "legend.facecolor": self.panel,
            "legend.edgecolor": self.grid,
            "savefig.facecolor": self.window,
        }

    def stylesheet(self) -> str:
        c = self
        return f"""
QMainWindow, QDialog {{ background-color: {c.window}; }}
QWidget {{ background-color: {c.window}; color: {c.text}; font-size: 10pt; }}
QLabel {{ background: transparent; }}
QLabel#title {{ font-size: 12pt; font-weight: bold; padding: 6px 0 4px 0; }}
QLabel#subtitle {{ font-weight: bold; color: {c.accent}; padding-top: 6px; }}
QLabel#muted {{ color: {c.text_muted}; }}
QPushButton, QToolButton {{
    background-color: {c.button}; color: {c.text};
    border: 1px solid {c.button_border}; border-radius: 5px;
    padding: 6px 12px; font-weight: bold;
}}
QPushButton:hover, QToolButton:hover {{ background-color: {c.button_hover}; }}
QPushButton:pressed, QToolButton:pressed {{ background-color: {c.button_pressed}; }}
QToolButton:checked {{ background-color: {c.button_pressed}; border-color: {c.accent}; }}
QPushButton:disabled, QToolButton:disabled {{
    background-color: {c.panel}; color: {c.text_muted}; border-color: {c.grid};
}}
QLineEdit, QComboBox, QPlainTextEdit, QDoubleSpinBox, QSpinBox {{
    background-color: {c.panel}; color: {c.text};
    border: 1px solid {c.button_border}; border-radius: 4px; padding: 3px 5px;
    selection-background-color: {c.button_pressed};
}}
QLineEdit:focus, QComboBox:focus {{ border-color: {c.accent}; }}
QComboBox QAbstractItemView {{
    background-color: {c.panel}; color: {c.text}; selection-background-color: {c.button};
}}
QCheckBox {{ background: transparent; spacing: 6px; }}
QCheckBox::indicator {{
    width: 14px; height: 14px; border: 1px solid {c.button_border};
    border-radius: 3px; background-color: {c.panel};
}}
QCheckBox::indicator:checked {{ background-color: {c.accent}; }}
QTabWidget::pane {{ border: 1px solid {c.grid}; border-radius: 4px; }}
QTabBar::tab {{
    background-color: {c.panel}; color: {c.text_muted}; padding: 6px 14px;
    border-top-left-radius: 4px; border-top-right-radius: 4px; margin-right: 2px;
}}
QTabBar::tab:selected {{ background-color: {c.button}; color: {c.text}; }}
QScrollArea {{ border: none; }}
QScrollBar:vertical {{ background: {c.window}; width: 10px; }}
QScrollBar::handle:vertical {{ background: {c.button}; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QMenuBar, QMenu {{ background-color: {c.window}; color: {c.text}; }}
QMenuBar::item:selected, QMenu::item:selected {{ background-color: {c.button}; }}
QToolBar {{ background-color: {c.window}; border: none; spacing: 6px; padding: 4px; }}
QStatusBar {{ background-color: {c.panel}; color: {c.text_muted}; }}
QSplitter::handle {{ background-color: {c.grid}; }}
QDockWidget {{ color: {c.text_muted}; }}
QDockWidget::title {{ background-color: {c.panel}; padding: 4px; }}
"""


DARK = Theme(
    name="dark",
    window="#1E2530",
    panel="#253040",
    plot="#161C25",
    button="#324A62",
    button_border="#4A6785",
    button_hover="#3F5A77",
    button_pressed="#567797",
    accent="#6FA8DC",
    text="#E8ECF1",
    text_muted="#93A1B3",
    grid="#34404F",
    color_overrides={
        "black": "#D0D7E1",
        "dimgray": "#A7B1BE",
        "purple": "#C77DFF",
        "royalblue": "#6C9BFF",
        "forestgreen": "#4CC36B",
    },
)

LIGHT = Theme(
    name="light",
    window="#F3F5F8",
    panel="#FFFFFF",
    plot="#FFFFFF",
    button="#DCE4EE",
    button_border="#AEBDCF",
    button_hover="#CBD7E5",
    button_pressed="#B3C6DC",
    accent="#1F6FB2",
    text="#1E2530",
    text_muted="#5B6878",
    grid="#D5DCE5",
)

THEMES = {theme.name: theme for theme in (DARK, LIGHT)}


def current() -> Theme:
    """The theme saved in editor.json (dark by default)."""
    return THEMES.get(get_setting(SETTING_KEY, DARK.name), DARK)


def save(theme: Theme):
    set_setting(SETTING_KEY, theme.name)
