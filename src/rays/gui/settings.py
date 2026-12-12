"""Persistence of the editor state in ~/.config/rays/editor.json."""

from __future__ import annotations

import json

from pathlib import Path


# ==========================================================
# Paths
# ==========================================================

CONFIG_DIR = (
    Path.home()
    / ".config"
    / "rays"
)

CONFIG_FILE = (
    CONFIG_DIR
    / "editor.json"
)


# ==========================================================
# Utilities
# ==========================================================

def ensure_config_dir():

    CONFIG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


# ==========================================================
# Load
# ==========================================================

def load_settings():

    ensure_config_dir()

    if not CONFIG_FILE.exists():
        return {}

    try:

        return json.loads(
            CONFIG_FILE.read_text()
        )

    except Exception:

        backup_file = (
            CONFIG_FILE.with_suffix(
                ".bak"
            )
        )

        if backup_file.exists():

            try:

                return json.loads(
                    backup_file.read_text()
                )

            except Exception:
                pass

        return {}


# ==========================================================
# Save
# ==========================================================

def save_settings(
    settings,
):

    ensure_config_dir()

    tmp_file = (
        CONFIG_FILE.with_suffix(
            ".tmp"
        )
    )

    backup_file = (
        CONFIG_FILE.with_suffix(
            ".bak"
        )
    )

    try:

        tmp_file.write_text(

            json.dumps(
                settings,
                indent=2,
            )
        )

        if CONFIG_FILE.exists():

            backup_file.write_text(
                CONFIG_FILE.read_text()
            )

        tmp_file.replace(
            CONFIG_FILE
        )

    except Exception as exc:

        try:

            if backup_file.exists():

                CONFIG_FILE.write_text(
                    backup_file.read_text()
                )

        except Exception:
            pass

        raise RuntimeError(
            f"Unable to save settings: {exc}"
        ) from exc

    finally:

        if tmp_file.exists():

            try:
                tmp_file.unlink()
            except Exception:
                pass


# ==========================================================
# Convenience helpers
# ==========================================================

def get_setting(
    key,
    default=None,
):

    settings = load_settings()

    return settings.get(
        key,
        default,
    )


def set_setting(
    key,
    value,
):

    settings = load_settings()

    settings[key] = value

    save_settings(
        settings
    )

# ==========================================================
# File dialogs
# ==========================================================

def get_last_directory():

    directory = get_setting(
        "last_directory",
        None,
    )

    if directory:

        path = Path(directory)

        if path.exists():

            return str(path)

    return str(
        Path.home()
    )


def set_last_directory(
    path,
):

    path = Path(path)

    set_setting(
        "last_directory",
        str(path),
    )


def get_dialog_directory(
    current_file=None,
):
    """
    Preferred directory for open/save dialogs.

    Priority:

        1. current file directory
        2. last directory used
        3. home directory
    """

    if current_file:

        current_path = Path(
            current_file
        )

        if current_path.exists():

            return str(
                current_path.parent
            )

    return get_last_directory()


# ==========================================================
# Core and display settings
# ==========================================================

from ..core.config import config  # noqa: E402
from ..viz.style import style  # noqa: E402

#: Settings objects shown in the Config tab, with their titles.
SETTING_GROUPS = [
    ("Ray tracing", config),
    ("Display", style),
]


def apply_stored_settings():
    """Push the values saved in editor.json into the core and display settings."""
    stored = load_settings()
    for _, settings in SETTING_GROUPS:
        for name in settings.as_dict():
            if name in stored:
                try:
                    settings.update({name: stored[name]})
                except (TypeError, ValueError):
                    pass
