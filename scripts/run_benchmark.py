"""Prepare the Stage II inputs, run the benchmark and export figures and tables."""

import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SEED = 26122702
CALIBRATION_SEED = 730519
SPLITS = (400, 800, 1400, 2000, 2800)
TOTAL = 4000


def add_options(parser):
    parser.add_argument("--workers", type=int, default=8, help="parallel worker processes")
    parser.add_argument("--seed", type=int, default=SEED, help="main split and scaling seed")
    parser.add_argument("--calibration-seed", type=int, default=CALIBRATION_SEED,
                        help="independent seed for the two calibration studies")
    parser.add_argument("--splits", type=int, nargs="+", default=SPLITS, metavar="COUNT",
                        help="increasing validation counts for the 4000-label allocation study")


def validate_options(parser, args):
    if args.workers < 1 or min(args.seed, args.calibration_seed) < 0:
        parser.error("Use a positive worker count and nonnegative seeds.")
    if sys.platform == "win32" and args.workers > 61:
        parser.error("Windows ProcessPoolExecutor supports at most 61 workers.")
    if (list(args.splits) != sorted(set(args.splits))
            or not 1 <= args.splits[0] <= args.splits[-1] <= TOTAL - 2):
        parser.error("Validation counts must increase strictly from 1 through 3998.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="external input cache")
    parser.add_argument("--run", type=Path, required=True, help="new external run directory")
    parser.add_argument("--out", type=Path, required=True, help="new or empty external report directory")
    parser.add_argument("--offline", action="store_true", help="use the existing raw cache")
    add_options(parser)
    args = parser.parse_args()
    validate_options(parser, args)
    data, run, out = (d.resolve() for d in (args.data, args.run, args.out))
    cache = run.with_name(run.name + "-cache").resolve() if run.name else run
    paths = data, run, out, cache
    if run.exists() or any(d.is_relative_to(ROOT) for d in paths):
        parser.error("Use external paths and a new run directory.")
    if len(set(paths)) != len(paths) or any(x.is_relative_to(y) for x in paths for y in paths if x != y):
        parser.error("Keep inputs, run, exports and the sibling <run>-cache separate.")
    for path in paths:
        if path.exists() and not path.is_dir():
            parser.error(f"Expected a directory at {path}")
        for parent in (path, *path.parents):
            if any((parent / marker).exists() for marker in ("protocol.json", "receipt.json", "trials.csv")):
                parser.error(f"Keep all destinations outside previous runs, including {parent}")
    if out.exists() and any(out.iterdir()):
        parser.error("Use a new or empty report directory to avoid mixing results.")
    required = ("numpy", "scipy", "numba", "pandas", "matplotlib")
    missing = [name for name in required if find_spec(name) is None]
    if missing:
        parser.error(f"Missing {', '.join(missing)}. Install requirements.txt first.")
    cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, NUMBA_CACHE_DIR=str(cache / "numba"), MPLCONFIGDIR=str(cache / "mpl"),
               TEMP=str(cache), TMP=str(cache), TMPDIR=str(cache))
    env.pop("PYTHONOPTIMIZE", None)  # Keep worker and export assertions enabled.

    def launch(name, *params):
        subprocess.run([sys.executable, "-B", "-X", "utf8", ROOT / "scripts" / name, *params],
                       cwd=ROOT, env=env, check=True)

    launch("download_data.py", "--data-dir", data, *(["--offline"] if args.offline else []))
    launch("run_benchmarks.py", "--data", data, "--out", run, "--workers", str(args.workers),
           "--seed", str(args.seed), "--calibration-seed", str(args.calibration_seed),
           "--splits", *map(str, args.splits))
    for name in ("summarize_stage2.py", "plot_stage2.py"):
        launch(name, "--run", run, "--out", out)


if __name__ == "__main__":
    main()
