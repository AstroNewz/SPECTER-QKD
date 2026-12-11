"""Render the saved benchmark."""

import argparse
from pathlib import Path

from specter_qkd.plotting import render_figures
from specter_qkd.reporting import refresh_readme


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--assets-dir", type=Path, default=Path("assets"))
    parser.add_argument("--readme", type=Path, help="refresh the marked benchmark blocks in this file")
    args = parser.parse_args()
    render_figures(args.results_dir, args.assets_dir)
    print(f"Saved figures to {args.assets_dir}.")
    if args.readme is not None:
        refresh_readme(args.readme, args.results_dir, args.assets_dir)
        print(f"Rendered benchmark text in {args.readme}.")


if __name__ == "__main__":
    main()
