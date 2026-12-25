"""Read-only post hoc check of direction-dependent policy summaries.

Python 3.10+ standard library. The only numerical inputs are block-level counts
and the three candidates' scores. No approval paths or model code are loaded.
"""
import argparse
import csv
from hashlib import sha256
from itertools import product
import io
import json
from math import fsum, isfinite, sqrt
from pathlib import Path
from statistics import fmean, stdev


ROOT = Path(__file__).resolve().parent.parent
B = ROOT / "sfs_b13_20261225" / "tables" / "blocks.csv"
D = ROOT / "sfs_b13_direction_20261225"
PINS = {
    B: "e8ba5e765fe64518bfb5db06a40f3ca17b0d1e39dfcc1d688feb6033bc0f3061",
    D / "retained.csv": "7069f0faa34ea2f6770d8fa771706c173584b4009925f2f14976d850f1bb1355",
}
BLOCKS, REPEATS, POOL = 4096, 256, 3840
PILOTS = (960, 1536, 2178)
LAWS = ("O", "P", "N")
BRANCHES = ("A", "R", "M", "D")
MEASURES = ("W", "any", "loss", "test_W", "final")
METHODS = ("direct", "actual", "perfect", "free", *BRANCHES)
COMPARISONS = (("actual", "direct"), ("perfect", "direct"), ("free", "direct"),
               ("perfect", "actual"), ("perfect", "free"))
IDEAL = {"O": "A", "P": "R", "N": "M"}


def counts(path, modes):
    data = path.read_bytes()
    assert sha256(data).hexdigest() == PINS[path], path
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    assert len(reader.fieldnames) == len(set(reader.fieldnames))
    for row, (i, mode) in zip(reader, product(range(BLOCKS), modes), strict=True):
        assert (int(row["block"]), row["mode"]) == (i, mode)
        assert None not in row and None not in row.values()
        if mode in LAWS:
            yield row


def score(row, source, tag):
    s, j, bad, final = (int(source[tag + "_" + k]) for k in ("S", "J", "any", "final"))
    chosen = REPEATS - s - j, s, j
    assert min(chosen) >= 0 and 0 <= final <= bad <= s + j
    assert s <= REPEATS * int(row["eligible_S"])
    assert j <= REPEATS * int(row["eligible_J"])
    cut = 1.01 * float(row["A_N"]) + 1e-10
    unsafe_s, unsafe_j = (float(row[x + "_N"]) > cut for x in "SJ")
    assert final == s * unsafe_s + j * unsafe_j
    # Only a later safe J can replace a previously approved unsafe S.
    assert bad - final <= j * unsafe_s * (not unsafe_j)
    assert bad <= REPEATS * int(row["exposed"])

    def weighted(kind):
        return fsum(w * float(row[t + "_" + kind]) for t, w in zip("ASJ", chosen)) / REPEATS
    w, rate = weighted("W"), bad / REPEATS
    return w, rate, w + rate, weighted("test_W"), final / REPEATS


def reconstruct():
    # The U columns refer to a fixed M80 decision on the smaller sample.
    # They are distinct from M followed by a pilot size in the original table.
    data = {(m, d, a): [] for m, d, a in product(PILOTS, LAWS, METHODS)}
    for b, u in zip(counts(B, "GHTOPN"), counts(D / "retained.csv", LAWS), strict=True):
        d = b["mode"]
        assert (b["block"], d) == (u["block"], u["mode"])
        direct = score(b, b, "A90")
        free = score(b, b, {"O": "A90", "P": "R80", "N": "M80"}[d])
        for m in PILOTS:
            r, tag = str(m), "U" + str(m)
            fixed = {a: score(b, b, a + r) for a in "ARD"}
            fixed["M"] = score(b, u, tag)
            # R80 approval is a prefix of M80 approval on the same retained set.
            assert fixed["R"][1] <= fixed["M"][1]
            assert sum(int(b["R" + r + "_" + t]) for t in "SJ") <= sum(int(u[tag + "_" + t]) for t in "SJ")
            # The actual policy and fixed M80 must agree on negative alarms.
            available = REPEATS - int(b["neg" + r])
            delta = [int(b["S" + r + "_" + t]) - int(u[tag + "_" + t])
                     for t in ("S", "J", "any", "final")]
            assert max(map(abs, [*delta, delta[0] + delta[1]])) <= available
            fixed.update(direct=direct, free=free, actual=score(b, b, "S" + r),
                         perfect=fixed[IDEAL[d]])
            for method, values in fixed.items():
                data[m, d, method].append(values)

    for m, a in product(PILOTS, METHODS):
        rows = zip(*(data[m, d, a] for d in LAWS), strict=True)
        data[m, "MIX", a] = [tuple(fmean(xs) for xs in zip(*row)) for row in rows]
    assert all(len(v) == BLOCKS for v in data.values())
    return data


def paired(alt, ref):
    w, risk = [], []
    for a, b in zip(alt, ref, strict=True):
        w.append(b[0] - a[0])
        risk.append(a[1] - b[1])
    return {"gain": w, "risk": risk, "net": [g - r for g, r in zip(w, risk)]}


def describe(values):
    return dict(estimate=fmean(values), block_se=stdev(values) / sqrt(BLOCKS),
                nonzero=sum(abs(x) > 1e-15 for x in values),
                first=fmean(values[:BLOCKS // 2]), second=fmean(values[BLOCKS // 2:]))


def means(rows):
    return dict(zip(MEASURES, map(fmean, zip(*rows)), strict=True))


def recompute(data):
    # Compute from the counts before reading any of the four target tables.
    tables = {k: {} for k in ("outcomes", "differences", "oracle", "vertices")}
    summary = {k: means(v) for k, v in data.items()}
    winners = {}
    for m, d in product(PILOTS, (*LAWS, "MIX")):
        key = (str(m), d)
        for a in METHODS:
            tables["outcomes"][key + (a,)] = dict(remain=POOL - m, **summary[m, d, a])
        for a, b in COMPARISONS:
            for metric, values in paired(data[m, d, a], data[m, d, b]).items():
                tables["differences"][key + (a, b, metric)] = describe(values)
        if d != "MIX":
            for a in BRANCHES:
                delta = paired(data[m, d, a], data[m, d, "direct"])
                g, r = fmean(delta["gain"]), fmean(delta["risk"])
                crossing = g / r if r and g / r >= 0 else None
                tables["vertices"][key + (a,)] = dict(gain=g, risk=r, net=fmean(delta["net"]),
                                                   crossing=crossing)

        # The oracle minimizes each outcome within each setting. This is an
        # in-sample calculation. There is no common fitted policy across outcomes.
        for k in MEASURES:
            direct = summary[m, d, "direct"][k]
            settings = LAWS if d == "MIX" else (d,)
            chosen, minima = [], []
            for law in settings:
                scores = [summary[m, law, a][k] for a in BRANCHES]
                minima.append(min(scores))
                chosen.append(BRANCHES[scores.index(min(scores))])
            best = fmean(minima)
            if d == "MIX":
                # Check all 4^3 deterministic assignments, including tied solutions.
                feasible = [(fmean(summary[m, law, a][k] for law, a in zip(LAWS, route)), route)
                            for route in product(BRANCHES, repeat=len(LAWS))]
                assert min(v for v, _ in feasible) == best
                winners.setdefault(str(m), {})[k] = "".join(chosen)
            tables["oracle"][key + (k,)] = dict(chosen="".join(chosen), minimum=best,
                                             excess_vs_direct=best - direct, direct=direct)
    return tables, winners


SCHEMAS = {
    "outcomes": (96, ("pilot", "mode", "method")),
    "differences": (180, ("pilot", "mode", "method", "control", "metric")),
    "oracle": (60, ("pilot", "mode", "outcome")),
    "vertices": (36, ("pilot", "mode", "branch")),
}


def check_table(name, expected):
    number, fields = SCHEMAS[name]
    assert len(expected) == number
    seen = set()
    exact = numeric = blank = 0
    max_error = max_crossing_error = 0.0
    with (D / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        assert len(rows.fieldnames) == len(set(rows.fieldnames))
        columns = set(fields) | set(next(iter(expected.values())))
        assert set(rows.fieldnames) == columns
        for row in rows:
            key = tuple(row[k] for k in fields)
            assert key not in seen and key in expected and set(row) == columns, (name, key)
            seen.add(key)
            for k, want in expected[key].items():
                observed = row[k]
                if want is None:
                    matches = observed == ""
                    blank += 1
                elif isinstance(want, (int, str)):
                    matches = observed == str(want)
                    exact += 1
                else:
                    delta = abs(float(observed) - want)
                    numeric += 1
                    if k == "crossing":
                        # A small risk difference magnifies rounding in the ratio.
                        max_crossing_error = max(max_crossing_error, delta)
                        matches = isfinite(delta) and delta <= 1e-10 * max(1, abs(want))
                    else:
                        max_error = max(max_error, delta)
                        matches = isfinite(delta) and delta <= 1e-12
                assert matches, (name, key, k, observed, want)
    assert len(seen) == number
    results = dict(rows=number, exact=exact, numeric=numeric, empty=blank, max_abs=max_error)
    if name == "vertices":
        results["max_abs_crossing"] = max_crossing_error
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", required=True, action="store_true")
    parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    data = reconstruct()
    tables, winners = recompute(data)
    verified = {name: check_table(name, rows) for name, rows in tables.items()}
    vertices = tables["vertices"]
    losses = [(key, -x["net"]) for key, x in vertices.items()]
    closest = min(losses, key=lambda x: x[1])
    print(json.dumps(dict(status="passed", scope="Post hoc sample descriptions only",
                          inputs={p.name: h for p, h in PINS.items()},
                          paired_blocks=BLOCKS, retained_rows=len(LAWS)*BLOCKS,
                          tables=verified, choices_in_OPN_order=winners,
                          unit_cost_excess_positive=sum(v > 0 for _, v in losses),
                          minimum_unit_cost_excess=dict(key=closest[0], value=closest[1])),
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
