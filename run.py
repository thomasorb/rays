"""Launch the editor without installing the package: ``python run.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rays.gui import launch_optical_editor  # noqa: E402

if __name__ == "__main__":
    launch_optical_editor()
