"""Run the seeded SPECTER-QKD benchmark."""

import argparse
from pathlib import Path

from specter_qkd.benchmark import BenchmarkSettings, run_benchmark


def main() -> None:
    defaults = BenchmarkSettings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=defaults.seed, help="root random seed")
    parser.add_argument("--pulses", type=int, default=defaults.pulses, help="gates per protocol trace")
    parser.add_argument("--window", type=int, default=defaults.window, help="gates per telemetry window")
    parser.add_argument("--repeats", type=int, default=defaults.repeats, help="runs per distance and regime")
    parser.add_argument("--qrng-bits", type=int, default=defaults.qrng_bits, help="bits per QRNG stream")
    parser.add_argument("--qrng-streams", type=int, default=defaults.qrng_streams, help="streams per source")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        settings = BenchmarkSettings(args.seed, args.pulses, args.window, args.repeats,
                                     args.qrng_bits, args.qrng_streams)
    except ValueError as error:
        parser.error(str(error))
    print(f"Running seed {settings.seed} across fiber distances 10–100 km.", flush=True)
    summary = run_benchmark(settings, args.results_dir)
    print(f"Saved {summary['qkd']['test_runs_per_protocol']} runs per protocol to {args.results_dir}.")


if __name__ == "__main__":
    main()
