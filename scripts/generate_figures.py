"""Regenerate the PNG figures from saved benchmark outputs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from specter_qkd.plotting import render_figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--assets-dir", type=Path, default=Path("assets"))
    args = parser.parse_args()
    render_figures(args.results_dir, args.assets_dir)
    print(f"Saved figures to {args.assets_dir}.")


if __name__ == "__main__":
    main()
