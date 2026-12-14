"""
Dark theme of the Qt editor (colours of the IRFTS metrology GUI).

Qt widgets are styled with :data:`STYLESHEET`; matplotlib drawings with
:data:`MPL_RC` (used as an ``rc_context`` when drawing) and pyvista scenes
with :data:`BACKGROUND_3D`. A few component colours that are too dark on a
dark background are lightened by :func:`component_color_dark`.
"""

from __future__ import annotations

from ..viz.style import component_color

WINDOW = "#1E2530"
PANEL = "#253040"
PLOT = "#161C25"
BUTTON = "#324A62"
BUTTON_BORDER = "#4A6785"
BUTTON_HOVER = "#3F5A77"
BUTTON_PRESSED = "#567797"
ACCENT = "#6FA8DC"
TEXT = "#E8ECF1"
TEXT_MUTED = "#93A1B3"
GRID = "#34404F"

BACKGROUND_3D = PLOT

STYLESHEET = f"""
QMainWindow, QDialog {{ background-color: {WINDOW}; }}
QWidget {{ background-color: {WINDOW}; color: {TEXT}; font-size: 10pt; }}
QLabel {{ background: transparent; }}
QLabel#title {{ font-size: 12pt; font-weight: bold; padding: 6px 0 4px 0; }}
QLabel#subtitle {{ font-weight: bold; color: {ACCENT}; padding-top: 6px; }}
QLabel#muted {{ color: {TEXT_MUTED}; }}
QPushButton, QToolButton {{
    background-color: {BUTTON}; color: {TEXT};
    border: 1px solid {BUTTON_BORDER}; border-radius: 5px;
    padding: 6px 12px; font-weight: bold;
}}
QPushButton:hover, QToolButton:hover {{ background-color: {BUTTON_HOVER}; }}
QPushButton:pressed, QToolButton:pressed {{ background-color: {BUTTON_PRESSED}; }}
QToolButton:checked {{ background-color: {BUTTON_PRESSED}; border-color: {ACCENT}; }}
QPushButton:disabled, QToolButton:disabled {{
    background-color: {PANEL}; color: {TEXT_MUTED}; border-color: {GRID};
}}
QLineEdit, QComboBox, QPlainTextEdit, QDoubleSpinBox, QSpinBox {{
    background-color: {PANEL}; color: {TEXT};
    border: 1px solid {BUTTON_BORDER}; border-radius: 4px; padding: 3px 5px;
    selection-background-color: {BUTTON_PRESSED};
}}
QLineEdit:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{
    background-color: {PANEL}; color: {TEXT}; selection-background-color: {BUTTON};
}}
QCheckBox {{ background: transparent; spacing: 6px; }}
QCheckBox::indicator {{
    width: 14px; height: 14px; border: 1px solid {BUTTON_BORDER};
    border-radius: 3px; background-color: {PANEL};
}}
QCheckBox::indicator:checked {{ background-color: {ACCENT}; }}
QTabWidget::pane {{ border: 1px solid {GRID}; border-radius: 4px; }}
QTabBar::tab {{
    background-color: {PANEL}; color: {TEXT_MUTED}; padding: 6px 14px;
    border-top-left-radius: 4px; border-top-right-radius: 4px; margin-right: 2px;
}}
QTabBar::tab:selected {{ background-color: {BUTTON}; color: {TEXT}; }}
QScrollArea {{ border: none; }}
QScrollBar:vertical {{ background: {WINDOW}; width: 10px; }}
QScrollBar::handle:vertical {{ background: {BUTTON}; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QMenuBar, QMenu {{ background-color: {WINDOW}; color: {TEXT}; }}
QMenuBar::item:selected, QMenu::item:selected {{ background-color: {BUTTON}; }}
QToolBar {{ background-color: {WINDOW}; border: none; spacing: 6px; padding: 4px; }}
QStatusBar {{ background-color: {PANEL}; color: {TEXT_MUTED}; }}
QSplitter::handle {{ background-color: {GRID}; }}
QDockWidget {{ color: {TEXT_MUTED}; }}
QDockWidget::title {{ background-color: {PANEL}; padding: 4px; }}
"""

#: matplotlib settings of the 2D plot.
MPL_RC = {
    "figure.facecolor": WINDOW,
    "axes.facecolor": PLOT,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "text.color": TEXT,
    "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT_MUTED,
    "grid.color": GRID,
    "legend.facecolor": PANEL,
    "legend.edgecolor": GRID,
    "savefig.facecolor": WINDOW,
}

#: Colours of :mod:`rays.viz.style` that disappear on a dark background.
_DARK_OVERRIDES = {
    "black": "#D0D7E1",
    "dimgray": "#A7B1BE",
    "purple": "#C77DFF",
    "royalblue": "#6C9BFF",
    "forestgreen": "#4CC36B",
}


def component_color_dark(component_type: str) -> str:
    color = component_color(component_type)
    return _DARK_OVERRIDES.get(color, color)
