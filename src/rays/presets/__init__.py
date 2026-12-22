"""Ready-made layouts."""

from .michelson import classic_michelson, corner_cube_michelson
from .thesee import thesee, thesee_without_telescope

#: Presets offered by the editor's "New from preset" menu and by ``rays -p``.
PRESETS = {
    "Classic Michelson": classic_michelson,
    "Corner-cube Michelson": corner_cube_michelson,
    "THÉSÉE": thesee,
    "THÉSÉE without telescope": thesee_without_telescope,
}

__all__ = ["PRESETS", "classic_michelson", "corner_cube_michelson", "thesee", "thesee_without_telescope"]
