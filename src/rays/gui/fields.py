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
