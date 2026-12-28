"""Replay the Stage II obligations, then require exact failures at mutated goals."""
import argparse
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
CHANGES = {
    "ons_below": (" false :=", " true :="),
    "historical_tie": (" true :=", " false :="),
    "underflow_3": (" true :=", " false :="),
    "joint_tie": ("(1, [0])", "(2, [])"),
    "fallback_pass": ("(2, [0, 1])", "(2, [0])"),
    "fallback_hold": ("(2, [0])", "(2, [0, 1])"),
    "power_pilot": (" 11 5 :=", " 11 0 :="),
    "coverage": ("29/200", "1/20"),
}


def mutate(source):
    lines = source.splitlines()
    changed = {}
    name = None
    for n, line in enumerate(lines):
        if line.startswith("theorem "):
            name = line.split()[1]
            start = n + 1
        if name in CHANGES:
            old,new = CHANGES[name]
            if old in line:
                if name in changed or line.count(old) != 1:
                    raise RuntimeError(f"Ambiguous substitution in {name}")
                lines[n] = line.replace(old,new)
                changed[name] = start
    if set(changed) != set(CHANGES):
        raise RuntimeError("Review the changed arithmetic obligations")
    return "\n".join(lines)+"\n",changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home",required=True,type=Path)
    home = parser.parse_args().home.resolve(strict=True)
    exe = home / "lean-4.24.0-windows/bin/lean.exe"
    if not exe.is_file():
        exe = home / "lean/bin/lean"
    math = home / "mathlib4/.lake"
    libs = [math/"build/lib/lean", *sorted((math/"packages").glob("*/.lake/build/lib/lean"))]
    env = dict(os.environ,LEAN_PATH=os.pathsep.join(map(str,libs)),
               PATH=str(exe.parent)+os.pathsep+os.environ["PATH"])

    def check(src):
        return subprocess.run([str(exe),"--trust=0","-j1","-DwarningAsError=true","--stdin"],
                              input=src,text=True,encoding="utf8",capture_output=True,
                              env=env,cwd=HERE,timeout=420)

    # Use only the arithmetic tactics. No project olean or prebuilt case module.
    source = (HERE/"ReplayCases.lean").read_text("utf8").replace(
        "import Risk\n","import Mathlib.Tactic.NormNum\n",1)
    positive = check(source)
    if positive.returncode or positive.stderr or positive.stdout:
        raise RuntimeError(positive.stdout+positive.stderr)
    changed,locations = mutate(source)
    negative = check(changed)
    log = negative.stdout+negative.stderr
    errors = re.findall(r"(?m)^.*?:(\d+):\d+: error: (.*)$",log)
    found = []
    for lineno,reason in errors:
        if reason.strip() != "unsolved goals":
            raise RuntimeError(log)
        # The failed tactic block starts at ':= by' inside the statement.
        statement = changed.splitlines()[:int(lineno)]
        name = next(line.split()[1] for line in reversed(statement) if line.startswith("theorem "))
        found.append(name)
    if (negative.returncode!=1 or log.count("error:")!=len(locations)
            or sorted(found)!=sorted(locations) or log.count("⊢ False")!=len(locations)):
        raise RuntimeError("Unexpected mutation verdicts\n"+log)
    print("Positive replay passed. Lean rejected each mutation:",", ".join(found))


if __name__ == "__main__":
    main()
