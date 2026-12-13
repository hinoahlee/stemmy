"""Command line: stemmy song.mp3 [more files] [-o output] [--device auto|cpu|dml] [--overlap 2]"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .models import DEFAULT_MODEL, MODELS

DEFAULT_OUT = Path("output")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="stemmy", description="Split songs into stems.")
    p.add_argument("inputs", nargs="+", type=Path, help="audio files (mp3, wav, flac, m4a, ...)")
    p.add_argument("-o", "--output", type=Path, default=DEFAULT_OUT, help="output folder (default: ./output)")
    p.add_argument("-m", "--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "dml", "cuda"])
    p.add_argument("--overlap", type=int, default=2,
                   help="chunk overlap; 2 = default, 4 = slightly cleaner seams, 2x slower")
    args = p.parse_args(argv)

    from .separate import Separator  # heavy import after arg parsing

    sep = Separator(args.model, args.device)
    for path in args.inputs:
        if not path.is_file():
            print(f"skip: {path} not found", file=sys.stderr)
            continue
        t0 = time.time()
        last = [-1]

        def progress(frac: float, msg: str):
            pct = int(frac * 100)
            if pct != last[0]:
                last[0] = pct
                print(f"\r{path.name}: {pct:3d}% {msg:<40}", end="", flush=True)

        out = sep.separate_file(path, args.output, overlap=args.overlap, progress=progress)
        print(f"\r{path.name}: done in {time.time() - t0:.0f}s -> {out}".ljust(80))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
