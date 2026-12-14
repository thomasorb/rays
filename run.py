"""Run the ``rays`` command without installing the package: ``python run.py [FILE]``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rays.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
