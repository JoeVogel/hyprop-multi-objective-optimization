"""Command-line exporter for HyProp result CSV files."""

import argparse
import csv
from itertools import islice
from pathlib import Path

from . import export_propeller_step, export_propeller_stl


EXPORTERS = {
    ".stl": export_propeller_stl,
    ".step": export_propeller_step,
    ".stp": export_propeller_step,
}


def main():
    parser = argparse.ArgumentParser(description="Export a HyProp candidate as STL or STEP in millimetres.")
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--row", type=int, default=0, help="zero-based CSV data row")
    parser.add_argument("--hub-height-mm", type=float)
    parser.add_argument("--samples", type=int, default=81, help="points per airfoil surface")
    parser.add_argument("--smooth", action="store_true", help="smooth the blade along its span")
    parser.add_argument("--smooth-passes", type=int, help="enable spanwise smoothing with this many passes")
    args = parser.parse_args()
    if args.row < 0:
        parser.error("--row must be non-negative")
    try:
        with args.csv_file.open(encoding="utf-8-sig", newline="") as stream:
            design = next(islice(csv.DictReader(stream), args.row, None), None)
        if design is None:
            raise ValueError(f"CSV has no data row {args.row}")
        if args.csv_file.resolve() == args.output.resolve():
            raise ValueError("Input CSV and output file must be different files")
        exporter = EXPORTERS.get(args.output.suffix.lower())
        if exporter is None:
            raise ValueError("Output extension must be .stl, .step or .stp")
        path = exporter(
            design, args.output, hub_height_mm=args.hub_height_mm, samples=args.samples,
            smooth=args.smooth, smooth_passes=args.smooth_passes,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(path)


if __name__ == "__main__":
    main()
