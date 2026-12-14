"""
Command line: ``rays [FILE] [options]``.

Without options it opens the editor on FILE, or on the last edited file.
``--report`` traces without opening a window and prints the detector
results, which is handy in scripts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__

VIEWS = ("xy", "xz", "yz", "3d")


def preset_slug(name: str) -> str:
    """Short command-line name of a preset: "Corner-cube Michelson" -> "corner-cube"."""
    return name.lower().replace(" michelson", "").replace(" ", "-")


def build_parser() -> argparse.ArgumentParser:
    from .presets import PRESETS

    slugs = sorted(preset_slug(name) for name in PRESETS)
    parser = argparse.ArgumentParser(
        prog="rays",
        description="Coherent ray tracer of planar interferometers. "
        "Opens the layout editor on FILE, or on the last edited file.",
    )
    parser.add_argument("file", nargs="?", type=Path, help="layout file (.json) to open")
    start = parser.add_mutually_exclusive_group()
    start.add_argument(
        "-p", "--preset", choices=slugs, help="start from a preset layout instead of a file"
    )
    start.add_argument(
        "-n", "--new", action="store_true",
        help="start from the default layout, ignoring the last edited file",
    )
    parser.add_argument("-v", "--view", choices=VIEWS, help="initial view")
    parser.add_argument(
        "--qt", action="store_true", help="open the Qt editor (dark theme) instead of the Tk one"
    )
    parser.add_argument(
        "-t", "--trace", action="store_true", help="trace the rays as soon as the editor opens"
    )

    source = parser.add_argument_group("source overrides (not saved unless you save)")
    source.add_argument(
        "-r", "--rays", type=int, metavar="N",
        help="trace a bundle of N rays (1: a single ray)",
    )
    source.add_argument("-s", "--seed", type=int, help="random seed of the bundle")
    source.add_argument(
        "-w", "--wavelength", type=float, metavar="NM", help="wavelength in nanometres"
    )

    parser.add_argument(
        "--report", action="store_true",
        help="trace without opening the editor and print the detector results",
    )
    parser.add_argument("--debug", action="store_true", help="print debug messages")
    parser.add_argument("--version", action="version", version=f"rays {__version__}")
    return parser


def load_layout(args, parser):
    """Layout and the file it comes from (None for a preset or a new layout)."""
    from .core.layout import Layout
    from .presets import PRESETS, classic_michelson

    if args.file is not None and (args.preset or args.new):
        parser.error("give either a FILE or --preset/--new, not both")
    if args.preset:
        presets = {preset_slug(name): factory for name, factory in PRESETS.items()}
        return presets[args.preset](), None
    if args.new:
        return classic_michelson(), None
    if args.file is not None:
        if not args.file.exists():
            parser.error(f"{args.file}: no such file")
        try:
            return Layout.load_json(args.file), args.file
        except Exception as exc:
            parser.error(f"{args.file}: cannot read layout ({exc})")
    return None, None  # the editor reopens the last file


def apply_source_options(layout, args, parser):
    source = layout.source
    if args.rays is not None:
        if args.rays < 1:
            parser.error("--rays must be at least 1")
        source.kind = "single" if args.rays == 1 else "bundle"
        source.n_rays = args.rays
    if args.seed is not None:
        source.seed = args.seed
    if args.wavelength is not None:
        source.wavelength = args.wavelength * 1e-9


def report(layout, name: str):
    import time

    system = layout.build_system()
    start = time.perf_counter()
    rays = system.trace()
    elapsed = time.perf_counter() - start
    source = layout.source
    n = 1 if source.kind == "single" else source.n_rays
    print(f"{name}: {n} source rays, {len(rays)} finished rays, traced in {elapsed:.3f} s")
    for detector in system.detectors:
        detector.report()


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    from .core import logger

    logger.set_debug(args.debug)

    layout, path = load_layout(args, parser)
    source_options = any(
        value is not None for value in (args.rays, args.seed, args.wavelength)
    )

    if args.report:
        if layout is None:
            parser.error("--report needs a FILE, --preset or --new")
        apply_source_options(layout, args, parser)
        report(layout, str(path or args.preset or "default layout"))
        return 0

    if args.qt:
        from .qtgui import launch_qt_editor as launch_optical_editor
    else:
        from .gui import launch_optical_editor

    if layout is None and source_options:
        # Apply the overrides to the file the editor would reopen.
        from .core.layout import Layout
        from .gui.settings import get_setting
        from .presets import classic_michelson

        last = get_setting("last_architecture")
        if last and Path(last).exists():
            layout, path = Layout.load_json(last), Path(last)
        else:
            layout = classic_michelson()
    if layout is not None:
        apply_source_options(layout, args, parser)

    launch_optical_editor(layout, path=path, view=args.view, trace=args.trace)
    return 0


if __name__ == "__main__":
    sys.exit(main())
