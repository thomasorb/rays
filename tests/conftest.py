import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(autouse=True)
def default_config():
    """Every test starts from the default tracing settings."""
    from rays.core.config import config

    config.reset()
    yield
    config.reset()
