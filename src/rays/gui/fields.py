"""
Small input fields with ``get()``/``set()``.

The panels of the editor keep their fields in dictionaries (``component_vars``,
``trace_vars``...) and read them with ``get()``, which raises ``ValueError``
on an invalid number.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QCheckBox, QComboBox, QLineEdit

#: Height of the input fields, so that a long panel scrolls instead of
#: squeezing them.
FIELD_HEIGHT = 28


class TextField:
    """Line edit holding a float, an int or a string (``kind``)."""

    def __init__(self, value, kind: str = "float", on_return=None):
        self.kind = kind
        self.widget = QLineEdit()
        self.widget.setMinimumHeight(FIELD_HEIGHT)
        self.set(value)
        if on_return is not None:
            self.widget.returnPressed.connect(on_return)

    def get(self):
        text = self.widget.text().strip()
        if self.kind == "float":
            return float(text)
        if self.kind == "int":
            return int(text)
        return self.widget.text()

    def set(self, value):
        self.widget.setText("" if value is None else str(value))


class ChoiceField:
    """Read-only combo box holding one of ``values``."""

    def __init__(self, value, values, on_change=None):
        self.widget = QComboBox()
        self.widget.setMinimumHeight(FIELD_HEIGHT)
        self.widget.addItems([str(v) for v in values])
        self.set(value)
        if on_change is not None:
            self.widget.currentTextChanged.connect(lambda _text: on_change())

    def get(self) -> str:
        return self.widget.currentText()

    def set(self, value):
        self.widget.blockSignals(True)
        index = self.widget.findText(str(value))
        if index < 0 and value not in (None, ""):
            self.widget.addItem(str(value))
            index = self.widget.count() - 1
        self.widget.setCurrentIndex(index)
        self.widget.blockSignals(False)


class BoolField:
    def __init__(self, value, text: str = ""):
        self.widget = QCheckBox(text)
        self.set(value)

    def get(self) -> bool:
        return self.widget.isChecked()

    def set(self, value):
        self.widget.setChecked(bool(value))


class ColorField:
    """Colour chooser: a swatch button (opens a colour dialog) and a
    "Default" button; ``get()`` is a ``#rrggbb`` string, or "" for default."""

    def __init__(self, value="", default_label="Default", on_change=None):
        from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QWidget

        self.on_change = on_change
        self.widget = QWidget()
        layout = QHBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)
        self.button = QPushButton()
        self.button.setMinimumHeight(FIELD_HEIGHT)
        self.button.clicked.connect(self._choose)
        reset = QPushButton(default_label)
        reset.setMinimumHeight(FIELD_HEIGHT)
        reset.clicked.connect(lambda: self._changed(""))
        layout.addWidget(self.button, 1)
        layout.addWidget(reset)
        self.set(value)

    def _choose(self):
        from PyQt6.QtGui import QColor
        from PyQt6.QtWidgets import QColorDialog

        initial = QColor(self._value) if self._value else QColor("gold")
        color = QColorDialog.getColor(initial, self.widget, "Source colour")
        if color.isValid():
            self._changed(color.name())

    def _changed(self, value):
        self.set(value)
        if self.on_change is not None:
            self.on_change()

    def get(self) -> str:
        return self._value

    def set(self, value):
        from PyQt6.QtGui import QColor

        value = value or ""
        if value and not QColor(value).isValid():
            raise ValueError(f"Invalid colour {value!r}")
        self._value = QColor(value).name() if value else ""
        if self._value:
            self.button.setText(self._value)
            light = QColor(self._value).lightness() > 128
            self.button.setStyleSheet(
                f"background-color: {self._value}; color: {'black' if light else 'white'};"
            )
        else:
            self.button.setText("default")
            self.button.setStyleSheet("")


class PathField:
    """Line edit holding a file path, with a "…" button opening a file dialog."""

    def __init__(self, value="", caption="Open file", filters="All files (*)",
                 on_return=None):
        from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QWidget

        self.caption, self.filters = caption, filters
        self.widget = QWidget()
        layout = QHBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit()
        self.edit.setMinimumHeight(FIELD_HEIGHT)
        if on_return is not None:
            self.edit.returnPressed.connect(on_return)
        self.on_return = on_return
        browse = QPushButton("…")
        browse.setMinimumHeight(FIELD_HEIGHT)
        browse.clicked.connect(self._browse)
        layout.addWidget(self.edit, 1)
        layout.addWidget(browse)
        self.set(value)

    def _browse(self):
        from PyQt6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(self.widget, self.caption, self.get(), self.filters)
        if path:
            self.set(path)
            if self.on_return is not None:
                self.on_return()

    def get(self) -> str:
        return self.edit.text().strip()

    def set(self, value):
        self.edit.setText("" if value is None else str(value))
