"""Download pinned Stage 2 inputs and prepare the three public benchmarks.

The script never fits a model, scale or feature boundary. See each JSON
sidecar for source attribution, the response definition and exclusions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REV = "9ca0c91dd2d3757b1522a6b5be0feecc37aee406"
KAUR = f"https://raw.githubusercontent.com/jivatneet/strategic-feature-selection/{REV}/"
UP = "data/upcoding/"
COSTS = "notebooks/outputs/cost_matrix_construction_diagnostics_outputs/data/"
PUMS = "https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/"
ASSETS = {
    "hcc": (
        (KAUR + UP + "upcoding_v28_top10_ha2025_export.zip",
         "fb68668814fb022f2a802f3e2ce1d524fa1052f04c8761b9c55cf69c7b42567f"),
        (KAUR + UP + "cms_v28_cna_coefficients_export_features.csv",
         "6a942d1a8f7391516ceef4735db3f30ce7f0fbbcece99590d39f3d08b3d411a5"),
        (KAUR + COSTS + "constructed_Hinv_active.csv",
         "df95d528fe777774cf36c5291b8ba175659a34023827f868bbf02569996f37f3"),
    ),
    "credit": (
        ("https://archive.ics.uci.edu/static/public/350/data.csv",
         "45bcf4df62ff2e237a74eb155cabfb4bbbc171219a0637daef44fdad07503dd0"),
    ),
    "acs": (
        (PUMS + "csv_por.zip", "b30bf29e041d816be73807c370475553010082808f63aeb4d8ae15501ee96dfa"),
        (PUMS + "csv_pwa.zip", "d4636db8e0ac80475e9b84b62d6517394802b1c90d5eacc99ab27bb1b28731e0"),
    ),
}
SEED = 710239


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def acquire(directory, url, expected, kaur_dir, offline):
    name = "credit.csv" if url.endswith("/350/data.csv") else url.rsplit("/", 1)[1]
    dest = directory / name
    if not dest.exists():
        local = kaur_dir / url[len(KAUR):] if kaur_dir and url.startswith(KAUR) else None
        if (not local or not local.is_file()) and offline:
            raise FileNotFoundError(f"Supply {dest} or omit --offline")
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            target = Path(tmp) / name
            reader = local.open("rb") if local and local.is_file() else urlopen(url, timeout=120)
            with reader, target.open("wb") as output:
                shutil.copyfileobj(reader, output)
            if sha(target) != expected:
                raise ValueError(f"Unexpected bytes for {name}. Inspect the upstream release.")
            os.replace(target, dest)
    if not dest.is_file() or sha(dest) != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return dest


def hcc(source, coefficients, inverse):
    """Retain Kaur et al.'s active diagnoses and correlated cost geometry."""
    with inverse.open(encoding="utf8", newline="") as f:
        table = csv.reader(f)
        names = next(table)[1:]
        rows = list(table)
    if [row[0] for row in rows] != names or len(names) != 30:
        raise ValueError("Unexpected HCC ordering")
    g = np.array([row[1:] for row in rows], dtype=float)
    with coefficients.open(encoding="utf8", newline="") as f:
        theta = {r["feature"]: float(r["cna_coef"]) for r in csv.DictReader(f)}
    with ZipFile(source) as archive:
        with archive.open("content/upcoding_v28_top10_ha2025_export/baseline_hier.csv") as f:
            rows = csv.DictReader(io.TextIOWrapper(f, encoding="utf8", newline=""))
            codes = np.array([[r[name] for name in names] for r in rows], dtype=float)
    if codes.shape != (5000, 30) or not np.isin(codes, [0, 1]).all():
        raise ValueError("Unexpected HCC matrix")
    rng = np.random.default_rng(SEED)
    signal = np.sum(codes * [theta[name] for name in names], axis=1)
    age = 65 + 30 * rng.beta(2, 3, len(codes))
    prior = (1 + signal) * (age / 75) * rng.lognormal(-0.7**2 / 2, 0.7, len(codes))
    mean = 0.5 + signal + 0.35 * prior + (age - 65) / 30
    y = mean * rng.lognormal(-0.85**2 / 2, 0.85, len(codes))
    features = dict(zip(names, codes.T))
    features.update(age=age, prior_spending=prior)
    return features, y, np.pad(g, ((0, 2), (0, 2))), None, {
        "source": f"https://github.com/jivatneet/strategic-feature-selection/tree/{REV}",
        "reference": "Kaur et al., Strategic Feature Selection, https://arxiv.org/abs/2606.18867",
        "design": "Semi-synthetic CMS-HCC V28 extension. Upstream diagnoses are simulated. "
                  "No patient-level claims or measured expenditure outcomes.",
        "target": "Relative annual spending in simulated units. S = sum(CNA * HCC), "
                  "age = 65 + 30 Beta(2,3), prior = (1+S)(age/75)L(.7), "
                  "y = (.5+S+.35 prior+(age-65)/30)L(.85). Independent L(s) = exp(sZ-s^2/2), "
                  "Z standard normal, drawn before any split.",
        "cost": "Upstream constructed_Hinv_active on 30 diagnoses. Age and prior spending are immutable.",
        "simulation_seed": SEED,
    }


def credit(source):
    """Predict next-month non-default so applicants prefer a higher score."""
    with source.open(encoding="utf8", newline="") as f:
        head = next(csv.reader(f))
        if head != ["ID", *(f"X{i}" for i in range(1, 24)), "Y"]:
            raise ValueError("Unexpected UCI schema")
        data = np.loadtxt(f, delimiter=",", usecols=[1, *range(5, 25)])
    if data.shape != (30000, 21) or not np.all(data[:, 0] > 0) or not np.isin(data[:, -1], [0, 1]).all():
        raise ValueError("Unexpected UCI data")
    features = dict(limit=data[:, 0], age=data[:, 1])
    for j, name in enumerate(("status", "bill", "payment")):
        for k in range(6):
            features[f"{name}_{k}"] = data[:, 2 + 6*j + k]
    features["utilization"] = features["bill_0"] / features["limit"]
    features["repayment_share"] = features["payment_0"] / features["limit"]
    mutable = {"utilization", "repayment_share"}
    g = np.diag([float(k in mutable) for k in features])
    return features, 1.0 - data[:, -1], g, None, {
        "source": "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients",
        "reference": "Yeh, I. (2009). Default of Credit Card Clients. https://doi.org/10.24432/C55S3H",
        "license": "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/",
        "design": "Taiwan credit history. 0 indexes September 2005 and 5 indexes April. "
                  "ID, sex, education and marital status excluded.",
        "target": "Next-month non-default (1 minus the UCI default indicator).",
        "cost": "Only short-term reported utilization and repayment ratios can be shifted. "
                "Archived balances, payments, credit limit, age and payment history are fixed. "
                "Costs are hypothetical, not measured customer behavior.",
    }


def acs(*inputs):
    """Apply the Folktables ACSIncome cohort filter but retain income amounts."""
    people = []
    total = 0
    for path, state in zip(inputs, (41, 53), strict=True):
        with ZipFile(path) as archive, archive.open(f"psam_p{state}.csv") as f:
            table = csv.reader(io.TextIOWrapper(f, encoding="utf8", newline=""))
            head = next(table)
            names = "ST SERIALNO AGEP PINCP WKHP PWGTP SCHL COW MAR JWMNP OCCP".split()
            idx = [head.index(k) for k in names]
            for row in table:
                total += 1
                st, household, age, income, hrs, wt, edu, job, mar, commute, occ = (row[j] for j in idx)
                if int(st) != state:
                    raise ValueError("Unexpected ACS state")
                if int(age) <= 16 or int(income.strip() or 0) <= 100 or int(hrs.strip() or 0) <= 0 or int(wt) < 1:
                    continue
                people.append((st+":"+household, (state, int(age), int(income), int(hrs),
                                                   int(edu), int(job.strip() or 0), int(mar),
                                                   int(commute.strip() or 0), int(occ.strip() or 0))))
    # Sample one qualifying adult per household before splitting. Do not expose household identifiers.
    chosen = {}
    for i in np.random.default_rng(SEED + 1).permutation(len(people)):
        household, record = people[i]
        chosen.setdefault(household, record)
    state, age, income, hours, education, job, marriage, minutes, occupation = np.array(list(chosen.values())).T
    features = dict(age=age, schooling=education, weekly_hours=hours, commute_minutes=minutes,
                    commute_per_work_hour=minutes/hours, no_commute_record=minutes==0,
                    married=marriage==1, private_worker=job==1, government=np.isin(job, [3,4,5]),
                    self_employed=np.isin(job, [6,7]), professional=(occupation>0) & (occupation<3600),
                    service=(occupation>=3600) & (occupation<4700),
                    sales_office=(occupation>=4700) & (occupation<6000))
    mutable = {"weekly_hours", "commute_minutes", "commute_per_work_hour"}
    return features, income, np.diag([float(k in mutable) for k in features]), state, {
        "source": "https://www.census.gov/programs-surveys/acs/microdata/documentation.2018.html",
        "reference": "ACSIncome adult_filter, https://github.com/socialfoundations/folktables/blob/main/folktables/acs.py",
        "design": "2018 ACS 1-year person records for Oregon (41) and Washington (53). "
                  "AGEP>16, PINCP>100, WKHP>0 and PWGTP>=1. One uniformly chosen qualifying person "
                  "per household. Unweighted. This is not a representative population estimate. "
                  "JWMNP unavailable is coded 0 with an indicator. Unknown work categories map to reference.",
        "target": "Reported PINCP income amount in dollars, a regression adaptation of Folktables ACSIncome.",
        "cost": "Reported hours, commute and their ratio have hypothetical independent shifts.",
        "source_rows": total, "eligible_people": len(people), "households": len(chosen),
        "household_seed": SEED + 1,
    }


LOADERS = {"hcc": hcc, "credit": credit, "acs": acs}


def prepare(features, target, cost, group, info):
    x = np.column_stack(list(features.values())).astype(float)
    y = np.array(target, dtype=float)
    g = np.array(cost, dtype=float)
    n, d = x.shape
    groups = np.zeros(n, dtype=int) if group is None else np.asarray(group, dtype=int)
    if not n or y.shape != (n,) or groups.shape != (n,) or g.shape != (d, d):
        raise ValueError("Incompatible data dimensions")
    if not all(np.isfinite(a).all() for a in (x, y, g)):
        raise ValueError("Nonfinite input")
    if not np.array_equal(g, g.T) or np.linalg.eigvalsh(g).min() < -1e-12:
        raise ValueError("Expected symmetric positive semidefinite inverse cost")
    # Shuffle before reduction to avoid sorting by a feature or choosing a target-dependent representative.
    order = np.random.default_rng(SEED + 2).permutation(n)
    first = np.unique(x[order], axis=0, return_index=True)[1]
    keep = order[np.sort(first)]
    fields = dict(X=x[keep], y=y[keep], G=g, manipulable=np.diag(g)>0,
                  group=groups[keep], feature_names=np.array(list(features)))
    report = dict(info, before_unique=n, distinct_rows=len(keep), dropped_duplicates=n-len(keep),
                  group_counts={str(k): int((groups[keep]==k).sum()) for k in np.unique(groups)},
                  feature_names=list(features), unique_seed=SEED+2,
                  sampling="One uniform representative per distinct original feature vector. "
                           "This defines the benchmark population. No ID or random jitter is used.")
    return fields, report


def _store(matrix, meta, folder, report):
    """Keep prepared inputs immutable, including their original provenance."""
    saved = folder / matrix.name
    sidecar = folder / meta.name
    if saved.exists() or sidecar.exists():
        if not (saved.is_file() and sidecar.is_file()):
            raise ValueError(f"Incomplete prepared inputs for {matrix.stem}. Use a new data directory.")
        previous = json.loads(sidecar.read_text("utf8"))
        # Compression and software versions can vary for identical arrays.
        provenance = {"script_sha256", "numpy", "sha256"}
        def content(record):
            return {k: v for k, v in record.items() if k not in provenance}
        if sha(saved) != previous.get("sha256") or content(previous) != content(report):
            raise ValueError(f"Conflicting prepared inputs for {matrix.stem}. Use a new data directory.")
        with np.load(saved, allow_pickle=False) as old, np.load(matrix, allow_pickle=False) as new:
            if set(old.files) != set(new.files) or any(
                old[k].dtype != new[k].dtype or not np.array_equal(old[k], new[k]) for k in new.files
            ):
                raise ValueError(f"Prepared arrays changed for {matrix.stem}. Use a new data directory.")
        return previous["sha256"]
    for source in (matrix, meta):
        # Never replace another job's input if two launches race.
        with source.open("rb") as reader, (folder / source.name).open("xb") as output:
            shutil.copyfileobj(reader, output)
    return report["sha256"]


def build(name, folder, kaur_dir=None, offline=False):
    folder = folder.resolve()
    raw = (folder / "raw").resolve()
    if folder.is_relative_to(ROOT) or raw.parent != folder:
        raise ValueError("Use an external data directory with its own raw cache.")
    for parent in (raw, folder, *folder.parents):
        if any((parent / marker).exists() for marker in ("protocol.json", "receipt.json", "trials.csv")):
            raise ValueError("Keep prepared inputs outside experiment runs.")
    raw.mkdir(parents=True, exist_ok=True)
    inputs = [acquire(raw, u, h, kaur_dir, offline) for u, h in ASSETS[name]]
    fields, report = prepare(*LOADERS[name](*inputs))
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        matrix = Path(tmp) / (name + ".npz")
        meta = matrix.with_suffix(".json")
        np.savez_compressed(matrix, **fields)
        with np.load(matrix, allow_pickle=False) as check:
            if set(check.files) != set(fields) or not all(np.array_equal(check[k], v) for k, v in fields.items()):
                raise ValueError("Array round trip failed")
        report.update(inputs=[{"name": path.name, "url": url, "sha256": h}
                              for path,(url,h) in zip(inputs, ASSETS[name], strict=True)],
                      script_sha256=sha(Path(__file__)), numpy=np.__version__, sha256=sha(matrix))
        meta.write_bytes((json.dumps(report, sort_keys=True, indent=2)+"\n").encode())
        digest = _store(matrix, meta, folder, report)
    print(name, fields["X"].shape, report["group_counts"], digest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="External prepared input directory")
    parser.add_argument("--datasets", choices=list(ASSETS), nargs="+", default=list(ASSETS))
    parser.add_argument("--kaur-dir", type=Path, help="Optional local copy of the upstream repository")
    parser.add_argument("--offline", action="store_true", help="Require all inputs to be cached locally")
    args = parser.parse_args()
    dest = args.data_dir.resolve()
    if dest.is_relative_to(ROOT.resolve()):
        parser.error("Keep the original data and arrays outside the source tree.")
    for name in args.datasets:
        build(name, dest, args.kaur_dir, args.offline)


if __name__ == "__main__":
    main()
