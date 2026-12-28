"""Rebuild every Lean module in a fresh directory. Recheck transitive axiom use.
Usage: python -B lean/check_lean.py --home PATH_TO_LEAN_AND_MATHLIB --report
The local toolchain and cached Mathlib oleans are inputs, not fetched by this script.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

from cases import generate

HERE = Path(__file__).resolve().parent
BASE = HERE / "foundation"
MLREV = "f897ebcf72cd16f89ab4577d0c826cd14afaafc7"
FOUNDATION = (
    "Risk",
    "Fresh",
    "Detection",
    "Inverse",
    "Endpoints",
    "Mixture",
    "Extensions",
    "Safety",
    "Bridge",
)
NEW = ("Price", "Execution", "Bellman", "Cases", "Adaptation", "Feedback", "Cover", "Revision")
STAGE = ("Threshold", "Fallback", "WealthBounds", "PowerCeiling", "JointDecision",
         "ReplayCases", "Accounting", "ReplayBridge")
NAMES = FOUNDATION + NEW + STAGE
ALLOW = {"propext", "Classical.choice", "Quot.sound"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contracts():
    paths = ["lean/replay_cases.py","scripts/run_benchmarks.py","scripts/run_benchmark.py",
             "scripts/summarize_stage2.py"]
    paths.extend("src/strategic_rc/"+m+".py" for m in (
        "stream_batch", "exact", "history", "cover", "continuum", "composite",
        "multiple_test", "baselines", "evalues", "power"))
    return {path: sha(HERE.parent / path) for path in paths}


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def declarations(file):
    scope = []
    for i, line in enumerate(file.read_text("utf8").splitlines(), 1):
        m = re.match(r"^namespace\s+(\S+)", line)
        if m:
            scope.append(m[1])
            continue
        if line.startswith("end ") and scope and line.split()[1] == scope[-1]:
            scope.pop()
            continue
        m = re.match(r"^(?:theorem|lemma)\s+(\S+)", line)
        if m:
            yield (file.name, i, ".".join([*scope, m[1]]))


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--home", type=Path, required=True)
    args.add_argument("--report", action="store_true")
    args.add_argument("--jobs", type=int, default=2)
    opt = args.parse_args()
    check(opt.jobs > 0, "A positive job count is required")
    home = opt.home.resolve(strict=True)
    math = home / "mathlib4"
    lean = home / "lean-4.24.0-windows/bin/lean.exe"
    if not lean.exists():
        lean = home / "lean/bin/lean"
    ver = subprocess.check_output(
        [str(lean), "--version"], text=True, encoding="utf8"
    ).strip()
    check("version 4.24.0," in ver, ver)
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=math, text=True
    ).strip()
    check(rev == MLREV, rev)
    subprocess.run(
        [
            "git",
            "diff",
            "--quiet",
            "HEAD",
            "--",
            "Mathlib",
            "Mathlib.lean",
            "lake-manifest.json",
        ],
        cwd=math,
        check=True,
    )
    smt = json.loads((BASE / "Lean_run.json").read_text("utf8"))
    for name, dig in smt["lean_sources_sha256"].items():
        check(sha(BASE / name) == dig, "Foundation changed: " + name)
    check(
        (HERE / "Cases.lean").read_text("utf8") == generate(),
        "Python price solver disagrees with Cases.lean",
    )
    linked = contracts()
    replay = subprocess.check_output(
        [sys.executable, "-B", "-X", "utf8", "-W", "error", str(HERE / "replay_cases.py")],
        env=dict(os.environ,NUMBA_DISABLE_JIT="1",PYTHONDONTWRITEBYTECODE="1"),
        text=True,encoding="utf8",
    )
    check((HERE / "ReplayCases.lean").read_text("utf8") == replay,
          "Stage II Python evidence disagrees with ReplayCases.lean")
    files = [(BASE if s in FOUNDATION else HERE) / (s + ".lean") for s in NAMES]
    inputs = {f.name: sha(f) for f in files}
    check(set(inputs) == {f.name for root in (HERE, BASE) for f in root.glob("*.lean")},
          "Lean module list must include all release sources")
    decls = [d for f in files for d in declarations(f)]
    audited = {d[2] for d in decls}
    check(len(decls) == len(audited), "Duplicate theorem")
    forbidden = r"\b(sorry|admit|axiom|unsafe|native_decide|sorryAx|run_tac|extern|implemented_by)\b"
    for f in files:
        check(
            not re.search(forbidden, f.read_text("utf8")),
            f"Forbidden declaration or tactic in {f.name}",
        )
    audit = (
        "\n".join(
            [
                *("import " + m for m in NAMES),
                "",
                *("#print axioms " + n for _, _, n in decls),
            ]
        )
        + "\n"
    )
    negative = HERE.parent / "examples" / "InvalidCertificates.lean"
    denied = negative.read_text(encoding="utf8")
    check(denied.startswith("import Cases\n"), "Unexpected rejection file")
    check(denied.count("example : certificate ") == 32, "Missing rejection examples")
    audit += "\n" + denied.removeprefix("import Cases\n")
    build = Path(tempfile.mkdtemp(prefix="algorithm-", dir=home))
    env = os.environ.copy()
    env["TEMP"] = env["TMP"] = str(build)
    env["PATH"] = str(lean.parent) + os.pathsep + env["PATH"]
    env["LEAN_PATH"] = os.pathsep.join(
        map(
            str,
            [
                build,
                math / ".lake/build/lib/lean",
                *sorted((math / ".lake/packages").glob("*/.lake/build/lib/lean")),
            ],
        )
    )
    print(ver, "Mathlib", rev, "build", build, flush=True)

    def run(name):
        cmd = [str(lean), "--trust=0", "-j2", "-DwarningAsError=true"]
        if name:
            cmd += ["-o", str(build / (name + ".olean")), name + ".lean"]
        else:
            cmd += ["--stdin"]
        p = subprocess.run(
            cmd,
            cwd=BASE if name in FOUNDATION else HERE,
            env=env,
            input=None if name else audit.encode(),
            capture_output=True,
            timeout=420,
        )
        log = (p.stdout + p.stderr).decode("utf8", "replace")
        (build / ((name or "Axioms") + ".log")).write_bytes(log.encode("utf8"))
        check(
            p.returncode == 0
            and "error:" not in log
            and "sorryAx" not in log
            and "warning:" not in log,
            str(name) + " failed\n" + log[:1600],
        )
        if name:
            print("kernel OK", name, flush=True)
        return log

    with ThreadPoolExecutor(max_workers=opt.jobs) as pool:
        for group in (
            NEW[:3] + FOUNDATION[:7],
            NEW[3:5] + FOUNDATION[7:] + ("Threshold", "Fallback", "PowerCeiling", "ReplayCases",
                                         "Accounting"),
            NEW[5:7],
            NEW[7:] + ("WealthBounds",),
            ("JointDecision",),
            ("ReplayBridge",),
        ):
            for job in as_completed([pool.submit(run, name) for name in group]):
                job.result()
    result = run(None)
    print("Kernel rejected all 32 invalid certificates", flush=True)
    rows = {}
    for name, deps in re.findall(
        r"'([^']+)' depends on axioms:\s*\[([^\]]*)\]", result
    ):
        used = set(s.strip() for s in deps.split(",") if s.strip())
        check(used <= ALLOW, "Extra trust at " + name + ": " + str(used - ALLOW))
        rows[name] = sorted(used)
    for name in re.findall(r"'([^']+)' does not depend on any axioms", result):
        rows[name] = []
    check(
        set(rows) == audited,
        "Incomplete axiom audit: " + str(audited.symmetric_difference(rows)),
    )
    check(
        inputs == {f.name: sha(f) for f in files},
        "Lean files changed during verification",
    )
    print("Axiom audit OK", len(rows), "theorems and lemmas", flush=True)
    check(contracts()==linked, "Stage II implementation changed during verification")
    rec = {
        "status": "PASS",
        "lean": ver,
        "mathlib_commit": rev,
        "theorems_and_lemmas": len(rows),
        "by_file": {f.name: sum(1 for d in decls if d[0] == f.name) for f in files},
        "axioms_found": sorted(set().union(*map(set, rows.values()))),
        "lean_options": ["--trust=0", "-j2", "-DwarningAsError=true"],
        "lean_sources_sha256": inputs,
        "stage2_python_sha256": linked,
        "rejection_examples": 32,
        "rejection_file_sha256": sha(negative),
        "replay_sha256": sha(Path(__file__)),
        "lean_executable_sha256": sha(lean),
    }
    if opt.report:
        (HERE / "Lean_axioms.log").write_bytes(result.encode())
        with (HERE / "Lean_results.tsv").open("w", encoding="utf8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["module", "line", "declaration", "axioms"])
            for file, i, n in decls:
                w.writerow([file, i, n, ", ".join(rows[n])])
        rec["audit_sha256"] = sha(HERE / "Lean_axioms.log")
        rec["declarations_sha256"] = sha(HERE / "Lean_results.tsv")
        (HERE / "Lean_run.json").write_text(
            json.dumps(rec, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()
