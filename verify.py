"""Check the public snapshot and recompute results using only the standard library."""
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"


def verify_files():
    manifest = (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    for item in manifest:
        expected, name = item.split("  ", 1)
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError(name)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    print(f"Verified SHA-256 for {len(manifest)} files.")


def check_notebook(path):
    """Run the checked-in code cells in order with a fresh, isolated namespace."""
    prior = Path.cwd()
    log = io.StringIO()
    cells = json.loads(path.read_text(encoding="utf-8-sig"))["cells"]
    env = {"__name__": "__main__"}
    try:
        os.chdir(path.parent)
        with contextlib.redirect_stdout(log):
            for index, cell in enumerate(cells):
                if cell["cell_type"] == "code":
                    src = "".join(cell["source"])
                    exec(compile(src, f"{path.name} cell {index + 1}", "exec"), env)
    except Exception:
        print(log.getvalue()[-600:], file=sys.stderr)
        raise
    finally:
        os.chdir(prior)
    print(f"Passed {path.name}", flush=True)


def check_allocation():
    folder = OUTPUTS / "sfs_pattern_20261221"
    sys.path.insert(0, str(folder))
    try:
        from allocate import designs
        with (folder / "tables/design.csv").open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        sizes = [int(row["count"]) for row in rows]
        assert len(sizes) == 80 and sum(sizes) == 5000
        for key, counts in designs(sizes, 3840).items():
            assert counts == [int(row[key]) for row in rows], key
        print("Verified the four allocations for 80 patterns.")
    finally:
        sys.path.pop(0)


if __name__ == "__main__":
    if not __debug__ or sys.version_info < (3, 10):
        raise SystemExit("Use Python 3.10+ without optimization.")
    verify_files()
    check_allocation()
    notebooks = sorted(OUTPUTS.glob("b*_notebook_*/*.ipynb"),
                       key=lambda p: int(p.parent.name[1:].split("_")[0]))
    assert len(notebooks) == 7
    for path in notebooks:
        check_notebook(path)
    main = OUTPUTS / "sfs_b13_20261225"
    for path in (main / "full_budget.py", main / "precision.py",
                 OUTPUTS / "b13_direction_stats_20261225/check.py"):
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(path), "--check"],
                                cwd=ROOT, stdout=subprocess.PIPE, check=True)
        print(f"Passed {path.name}", flush=True)
    print("All checks passed.")
