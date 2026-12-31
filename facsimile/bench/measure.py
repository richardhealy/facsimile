"""Command line for the cost report: ``python -m facsimile.bench.measure PDF``.

Prints :func:`facsimile.bench.cost.format_report` for one PDF.  It lives
apart from :mod:`facsimile.bench.cost` so that running it with ``-m`` does
not import the module twice (the package imports ``cost``).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from facsimile.bench.cost import format_report, measure_cost
from facsimile.ingest.embed import EMBEDDER_NAMES, make_embedder
from facsimile.ingest.rasterize import DEFAULT_DPI


def main(argv: Sequence[str] | None = None) -> int:
    """Command line: ``python -m facsimile.bench.measure PDF [--embedder] [--dpi]``."""
    parser = argparse.ArgumentParser(
        prog="python -m facsimile.bench.measure",
        description="Report per-page storage and embedding time, visual vs text.",
    )
    parser.add_argument("pdf", type=Path, help="PDF to measure")
    parser.add_argument(
        "--embedder",
        default="stub",
        choices=EMBEDDER_NAMES,
        help="embedder to measure (default stub, which understates vector cost)",
    )
    parser.add_argument("--model", default=None, help="Hugging Face checkpoint")
    parser.add_argument("--device", default="cpu", help="torch device (default cpu)")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="default 150")
    args = parser.parse_args(argv)

    if not args.pdf.is_file():
        parser.error(f"no such file: {args.pdf}")
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    embedder = make_embedder(args.embedder, model_name=args.model, device=args.device)
    if args.embedder == "stub":
        print(
            "Note: the stub embedder emits 16 vectors per page; real models emit "
            "far more, so vector bytes here are a floor.",
            file=sys.stderr,
        )
    print(format_report(measure_cost(args.pdf, embedder, dpi=args.dpi)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
