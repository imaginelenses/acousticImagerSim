"""Command-line entry point for the event-driven virtual acoustic imager."""
from __future__ import annotations

import argparse
import sys

from PIL import Image

from session import ImagingSession


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", metavar="PATH", help="save a headless PNG preview")
    parser.add_argument("--seed", type=int, default=0, help="non-negative simulation seed")
    parser.add_argument("--steps", type=int, default=0, help="advance this many blocks before rendering")
    args = parser.parse_args(argv)
    if args.seed < 0 or args.steps < 0:
        parser.error("--seed and --steps must be non-negative")
    if not args.preview:
        try:
            from ui.window import run_app
        except ModuleNotFoundError as exc:
            if exc.name == "PySide6":
                raise SystemExit("PySide6 is not installed. Install with: pip install '.[ui]'") from exc
            raise
    session = ImagingSession.create_default(args.seed)
    for _ in range(args.steps):
        session.step()
    if args.preview:
        Image.fromarray(session.render(25_000, 35_000, 62, 80, False, colorbar=False)).save(args.preview)
        print(f"saved {args.preview}")
        return 0
    return run_app(session)


if __name__ == "__main__":
    sys.exit(main())
