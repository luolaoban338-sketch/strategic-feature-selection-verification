"""Verify the public code release and run the deterministic Python suite."""

from __future__ import annotations

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
LEAN = ROOT / "lean"


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def check(path, digest):
    require(
        path.is_file() and sha256(path.read_bytes()).hexdigest() == digest,
        f"Missing or changed file: {path.name}",
    )


def verify_manifest():
    manifest = {}
    for entry in (ROOT / "SHA256SUMS").read_text("utf8").splitlines():
        digest, name = entry.split("  ", 1)
        require(
            name not in manifest and (ROOT / name).resolve().is_relative_to(ROOT),
            f"Invalid manifest entry: {name}",
        )
        manifest[name] = digest
    prefixes = (
        "src/strategic_rc/",
        "tests/",
        "examples/",
        "lean/",
        "scripts/",
        "notebooks/",
    )
    public = {n for n in manifest if n.startswith(prefixes)}
    public.update(
        [
            "README.md",
            "STAGE_ONE.md",
            "STAGE_TWO.md",
            "ALGORITHMS.md",
            "THEORY.md",
            "RATES.md",
            "ADAPTATION.md",
            "STATIC.md",
            "JOINT_ORACLE.md",
            "pyproject.toml",
            "requirements.txt",
            "requirements-advanced.txt",
            "constraints-stage2.txt",
        ]
    )
    for name in public:
        require(name in manifest, f"Missing manifest entry: {name}")
        check(ROOT / name, manifest[name])
    for directory in prefixes:
        for p in (ROOT / directory).rglob("*"):
            if ".ipynb_checkpoints" in p.parts:
                continue
            if p.suffix in {".py", ".lean", ".json", ".jsonl", ".ipynb"} and p.is_file():
                require(p.relative_to(ROOT).as_posix() in public, f"Unlisted file: {p}")
    print(f"Verified {len(public)} package, proof, test and guide files.", flush=True)


def verify_evidence():
    record = json.loads((LEAN / "Lean_run.json").read_text("utf8"))
    foundation = json.loads((LEAN / "foundation/Lean_run.json").read_text("utf8"))
    for name, digest in record["lean_sources_sha256"].items():
        source = (
            LEAN
            / ("foundation" if name in foundation["lean_sources_sha256"] else "")
            / name
        )
        check(source, digest)
    check(LEAN / "check_lean.py", record["replay_sha256"])
    check(LEAN / "Lean_results.tsv", record["declarations_sha256"])
    check(LEAN / "Lean_axioms.log", record["audit_sha256"])
    check(ROOT / "examples/InvalidCertificates.lean", record["rejection_file_sha256"])
    with (LEAN / "Lean_results.tsv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    require(
        record["status"] == "PASS"
        and len(rows) == record["theorems_and_lemmas"]
        and len({r["declaration"] for r in rows}) == len(rows)
        and {
            p: sum(r["module"] == p for r in rows)
            for p in record["lean_sources_sha256"]
        }
        == record["by_file"]
        and all(set(r["axioms"].split(", ")) - {""} <= allowed for r in rows),
        "Lean evidence is inconsistent",
    )
    print(
        f"Checked saved evidence for {len(rows)} declarations. "
        "Run lean/check_lean.py separately for kernel replay.",
        flush=True,
    )


def main():
    require(sys.version_info >= (3, 10), "Python 3.10 or later is required.")
    verify_manifest()
    verify_evidence()
    env = os.environ.copy()
    env.update(
        MPMATH_NOGMPY="1",
        SYMPY_GROUND_TYPES="python",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(ROOT / "src"),
    )
    for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    generated = subprocess.check_output(
        [sys.executable, "-B", "-X", "utf8", "lean/cases.py"],
        cwd=ROOT,
        env=env,
        text=True,
        encoding="utf8",
    )
    require(
        generated == (LEAN / "Cases.lean").read_text("utf8"),
        "Python and Lean price certificates disagree",
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "-W",
            "error",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests",
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
