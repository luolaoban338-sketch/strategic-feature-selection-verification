"""Verify the public code release and run the deterministic Python suite."""

from __future__ import annotations

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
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
    prefixes = ("src/strategic_rc/", "tests/", "examples/", "lean/", "scripts/", "notebooks/", "docs/")
    required = {
        ".gitignore", ".gitattributes", "README.md", "STAGE_TWO.md", "NOTICE.md",
        "pyproject.toml", "requirements.txt", "requirements-advanced.txt", "constraints-stage2.txt",
        "docs/README.md", "docs/README.zh-CN.md", "docs/licenses/strategic-feature-selection.txt",
        "docs/STAGE_ONE.md", "docs/ALGORITHMS.md", "docs/THEORY.md", "docs/RATES.md",
        "docs/ADAPTATION.md", "docs/STATIC.md", "docs/JOINT_ORACLE.md",
    }
    require(required <= manifest.keys(), f"Missing manifest entries: {sorted(required - manifest.keys())}")
    for name, digest in manifest.items():
        check(ROOT / name, digest)
    for directory in prefixes:
        for p in (ROOT / directory).rglob("*"):
            if ".ipynb_checkpoints" in p.parts:
                continue
            if p.suffix in {".py", ".lean", ".json", ".jsonl", ".ipynb", ".md", ".tsv", ".txt"} and p.is_file():
                require(p.relative_to(ROOT).as_posix() in manifest, f"Unlisted file: {p}")
    print(f"Verified {len(manifest)} files against SHA256SUMS.", flush=True)


def verify_evidence():
    record = json.loads((LEAN / "Lean_run.json").read_text("utf8"))
    foundation = json.loads((LEAN / "foundation/Lean_run.json").read_text("utf8"))
    require(set(record["lean_sources_sha256"]) ==
            {f.name for d in (LEAN,LEAN/"foundation") for f in d.glob("*.lean")},
            "Unverified Lean source or missing module")
    linked = record["stage2_python_sha256"]
    require({"lean/replay_cases.py","scripts/run_benchmarks.py",
             "src/strategic_rc/stream_batch.py","src/strategic_rc/power.py",
             "src/strategic_rc/evalues.py","scripts/summarize_stage2.py",
             "src/strategic_rc/multiple_test.py"} <= linked.keys(),"Missing Stage II records")
    for name,digest in linked.items():
        check(ROOT/name,digest)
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
    log = (LEAN / "Lean_axioms.log").read_text("utf8")
    results = {name:sorted(x.strip() for x in deps.split(",") if x.strip())
               for name,deps in re.findall(r"'([^']+)' depends on axioms:\s*\[([^\]]*)\]",log)}
    for name in re.findall(r"'([^']+)' does not depend on any axioms",log):
        results[name] = []
    require(set(results)=={r["declaration"] for r in rows},"Incomplete kernel audit output")
    lines = {name:(LEAN/("foundation" if name in foundation["lean_sources_sha256"] else "")/name)
                   .read_text("utf8").splitlines() for name in record["lean_sources_sha256"]}
    for row in rows:
        index = int(row["line"])-1
        source = lines[row["module"]]
        name = row["declaration"]
        words = source[index].split() if 0 <= index < len(source) else []
        require(len(words)>=2 and words[0] in {"theorem","lemma"} and
                (name==words[1] or name.endswith("."+words[1])),
                "Incorrect Lean source location: "+name)
        require(", ".join(results[name])==row["axioms"],"Incorrect dependencies: "+name)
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
    replay = subprocess.check_output(
        [sys.executable, "-B", "-X", "utf8", "-W", "error", "lean/replay_cases.py"],
        cwd=ROOT,env=env,text=True,encoding="utf8",
    )
    require(replay == (LEAN / "ReplayCases.lean").read_text("utf8"),
            "Python and Lean Stage II arithmetic certificates disagree")
    print("Regenerated Stage II arithmetic certificates.",flush=True)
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
