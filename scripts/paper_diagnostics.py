"""Post hoc paired diagnostics for Stage II.1, using saved observations only.

All approvals are counts, including any approvals flagged as unsafe. Risk
contrasts compare deployed models, including fallback to the incumbent.
The extended settings at 2,000 are a subset of the main synthetic benchmark.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import summarize_stage2 as report
else:
    import summarize_stage2 as report


SETTINGS = dict(training=512, validation=512, verification=2000, alpha=.05, eps=.01,
                native_cap=.95, common_caps=[.5, .95], kappa=.85, m0=16,
                budgets=[250, 500, 1000, 2000, 4000, 8000],
                noise=["Gaussian", "t2.2", "t3", "t5", "Lognormal", "Pareto"],
                public_4k=["credit", "acs"], public_budgets=[2000, 4000],
                reps=192, jobs=4032)
TEST = ["reference", "reference_test", "best"]
FIT = ["candidate_id", "candidate_W", "proxy_sd"]
TRIAL = TEST + FIT + ["stream_id", "n", "cap", "queue", "cert_queue"]
OUTCOMES = ["approved", "labels", "W", "population_W", "valid", "error"]


def _records(run):
    counts, plan = report.check(run)
    for field, expected in SETTINGS.items():
        if plan.get(field) != expected:
            raise ValueError(f"unexpected Stage II.1 setting {field}")
    if ("fair" not in counts or set(plan.get("data", {})) != {"hcc", "credit", "acs"}
            or plan.get("beta", .2) != .2):
        raise ValueError("incomplete or incompatible Stage II.1 design")

    def read(name):
        data = pd.read_csv(run / (name + ".csv"), float_precision="round_trip", low_memory=False)
        if len(data) != counts[name]:
            raise ValueError(f"{name} count differs from receipt")
        return data

    trials, pairs = read("trials"), read("paired")
    main = trials[trials.block.isin(["main", "main_4k"])]
    power = trials[trials.block.eq("power")]
    matched = pairs[pairs.block.eq("matched")]
    # Check the entire roster, cap grid, overlapping replays and saved risks.
    report.checked_accounts(main[main.block.eq("main")], power, matched, plan,
                            read("fair"), main[main.block.eq("main_4k")])
    if set(main.loc[main.dataset.eq("synthetic"), "d"]) != {20, 50, 150}:
        raise ValueError("unexpected synthetic dimensions")
    parts = pairs[pairs.block.eq("parts") & pairs.method.eq("Segment")]
    if not parts.n.eq(4000).all():
        raise ValueError("unexpected budget for paired Segment records")
    return main, power, matched, parts


def _index(rows):
    if (rows.empty or rows[report.SPLIT].isna().any().any()
            or rows.duplicated(report.SPLIT).any()):
        raise ValueError("empty, missing or duplicate split identifiers")
    for field in ("stream_id", "candidate_id"):
        valid = rows[field].astype("string").str.fullmatch("[0-9a-f]{64}", na=False)
        if field == "candidate_id":
            valid |= rows.queue.eq(0) & rows[field].isna()
        if not valid.all():
            raise ValueError(f"missing or invalid {field}")
    return rows.set_index(report.SPLIT).sort_index()


def _agree(a, b, fields):
    if not a.index.equals(b.index):
        raise ValueError("unmatched split identifiers")
    for field in fields:
        if not (a[field].eq(b[field]).fillna(False) | (a[field].isna() & b[field].isna())).all():
            raise ValueError(f"paired records disagree on {field}")


def _locked(vanilla, future, same):
    """Recover validation diagnostics only for an identical locked proposal.

    The 8,000-label prefix has its own ID. Neither its decisions nor its
    stopping times enter the 4,000-label groups or approval counts.
    """
    _agree(vanilla, future, TEST)
    if not vanilla.n.eq(4000).all() or not future.n.eq(8000).all():
        raise ValueError("incorrect budgets for locked diagnostics")
    if future.candidate_id.isna().any() or not vanilla.candidate_id.eq(future.candidate_id).all():
        return dict(available=False, reason="8k proposal differs from 4k Vanilla")
    _agree(vanilla, future, FIT + ["U", "cap"])
    values = future[["U", "gap", "n_eff"]]
    if not np.isfinite(values).all().all() or not values.gt(0).all().all():
        raise ValueError("invalid locked validation diagnostics")
    # The selector uses beta=.2 by default. RMS is not stored, so verify
    # the cap term as a lower bound and count where it attains the maximum.
    cap_term = np.log(100) * future.U / (.95 * future.gap)
    tight = np.isclose(future.n_eff, cap_term, rtol=1e-10, atol=1e-10)
    if (future.n_eff.lt(cap_term) & ~tight).any():
        raise ValueError("locked estimate below its cap term")
    within = future.n_eff.le(.85 * 4000)
    over = future.n_eff.gt(4000)
    result = dict(available=True, cap_driven=int(tight.sum()),
                  within_matches_unchanged=bool(within.eq(same).all()))
    for label, mask in (("within", within), ("margin", ~within & ~over), ("over_budget", over)):
        result[label] = int(mask.sum())
        result[label + "_passed"] = int((mask & vanilla.approved.eq(100)).sum())
    return result


def _selector(cert, vanilla, static, vanilla_static, future):
    """Cert-SFS minus Vanilla at the native cap on equal-sized strata."""
    _agree(cert, vanilla, TEST + ["n", "stream_id", "cap"])
    _agree(cert, static, TRIAL + ["U"])
    _agree(vanilla, vanilla_static, TRIAL + ["U"])
    present = cert.candidate_id.notna()
    same = present & cert.candidate_id.eq(vanilla.candidate_id)
    changed = present & ~same
    c, v = cert.approved.eq(100), vanilla.approved.eq(100)
    both = changed & c & v
    # A common fit on a common prefix must also give a common ONS outcome.
    _agree(cert[same], vanilla[same], FIT + ["U"] + OUTCOMES)
    test = cert.W - vanilla.W
    population = cert.population_W - vanilla.population_W
    return dict(splits=len(cert), empty=int((~present).sum()), changed=int(changed.sum()),
                discarded_passed=int((changed & v).sum()),
                changed_both_passed=int(both.sum()), higher_test_W=int((both & test.gt(0)).sum()),
                higher_population_W=int((both & population.gt(0)).sum()),
                cert_approved=int(c.sum()), vanilla_approved=int(v.sum()),
                cert_only=int((c & ~v).sum()), vanilla_only=int((v & ~c).sum()),
                test_W_diff=float(test.mean()), population_W_diff=float(population.mean()),
                labels_saved=float((vanilla.labels - cert.labels).mean()),
                static_test_W_diff=float((static.W - vanilla_static.W).mean()),
                locked=_locked(vanilla, future, same))


def _initial(arm):
    """Compute the shared starting stake and ONS squared initial norm."""
    target = np.sqrt(2 * np.log(20) / arm.n) / arm.proxy_sd
    # The benchmark settles the first stake using a directed rational
    # approximation. Refuse numerically ambiguous cap classifications.
    if (not np.isfinite(target).all() or not target.gt(0).all()
            or np.isclose(target, arm.cap, rtol=1e-12, atol=0).any()):
        raise ValueError("invalid or boundary-sensitive initial stake")
    a = np.minimum(target, arm.cap)
    return target.gt(arm.cap), np.maximum(4 * arm.proxy_sd / (1 - a), 1e-6)**2


def _accounts(ons, static, low=None):
    _agree(ons, static, TRIAL + ["U"])
    c, s = ons.approved.eq(100), static.approved.eq(100)
    active = ons.queue.gt(0)
    starts, high_norm = _initial(ons[active])
    result = dict(splits=len(ons), ons_approved=int(c.sum()), static_approved=int(s.sum()),
                  both=int((c & s).sum()), ons_only=int((c & ~s).sum()),
                  static_only=int((s & ~c).sum()), cap_starts=int(starts.sum()),
                  static_only_cap_starts=int(((s & ~c)[active] & starts).sum()),
                  ons_minus_static_labels=float((ons.labels - static.labels).mean()))
    if low is not None:
        _agree(ons, low, TEST + FIT + ["n", "stream_id", "U"])
        if not low.cap.eq(.5).all() or not ons.cap.eq(.95).all():
            raise ValueError("incorrect caps for curvature comparison")
        _, low_norm = _initial(low[active])
        ratio = high_norm / low_norm
        result["curvature_ratio_100"] = int(np.isclose(ratio, 100, rtol=1e-10, atol=0).sum())
    return result


def _endpoint(ons, endpoint):
    """Endpoint rows fall outside checked_accounts. Check their outcomes here."""
    _agree(ons, endpoint, TRIAL)
    c, e = ons.approved.eq(100), endpoint.approved.eq(100)
    synthetic = endpoint.index.get_level_values("dataset") == "synthetic"
    risk = endpoint.population_W.where(synthetic, endpoint.W)
    empty = endpoint.queue.eq(0)
    if (not endpoint.approved.isin([0, 100]).all() or e[empty].any()
            or not endpoint.labels.mod(1).eq(0).all()
            or not endpoint.labels.between((~empty).astype(int), endpoint.n).all()
            or not endpoint.labels[~e].eq(endpoint.n.where(~empty, 0)[~e]).all()
            or not np.allclose(endpoint.paid, 100 * endpoint.labels / endpoint.n, rtol=1e-12, atol=1e-12)
            or not endpoint.W.eq(endpoint.candidate_W.where(e, endpoint.reference_test)).all()
            or not np.isfinite(risk).all() or not endpoint.population_W.notna().eq(synthetic).all()
            or not risk[~e].eq(endpoint.reference[~e]).all()
            or not risk[c & e].eq(ons.population_W.where(synthetic, ons.W)[c & e]).all()
            or not endpoint.error.eq(e & risk.ge(1.01 * endpoint.reference)).all()
            or not endpoint.valid.eq(endpoint.approved - 100 * endpoint.error).all()):
        raise ValueError("inconsistent Endpoint labels, risk or decision")
    return dict(endpoint_approved=int(e.sum()), endpoint_only=int((e & ~c).sum()),
                ons_only_vs_endpoint=int((c & ~e).sum()),
                endpoint_minus_ons_approvals=int(e.sum() - c.sum()),
                endpoint_minus_ons_labels=float((endpoint.labels - ons.labels).mean()),
                endpoint_labels=float(endpoint.labels.mean()), ons_labels=float(ons.labels.mean()))


def _path_summary(main, traces):
    """Audit an existing trace per discordant pair. No model is fitted here."""
    keys = report.SPLIT + ["n"]
    ons, static = [main[main.method.eq(m)].set_index(keys).sort_index()
                   for m in ("ONS-Raw", "Naive-E")]
    _agree(ons, static, FIT + ["stream_id", "cap"])
    diff = ons.approved.ne(static.approved)
    traces = traces.set_index(keys).sort_index()
    if (not traces.index.is_unique or not diff.any()
            or not traces.index.equals(ons.index[diff])):
        raise ValueError("trace roster differs from discordant pairs")
    win = ons.loc[diff, "approved"].eq(100)
    if not traces.winner.eq(np.where(win, "ONS", "Static")).all():
        raise ValueError("incorrect trace winner")
    winner, loser = (traces.ons_wealth.where(win, traces.static_wealth),
                     traces.static_wealth.where(win, traces.ons_wealth))
    used = ons.loc[diff, "labels"].where(win, static.loc[diff, "labels"])
    if (not traces.cell.isin(range(4)).all() or not traces.time.between(1, used).all()
            or not traces.time.eq(traces.time.round()).all()
            or not winner.ge(20).all() or not loser.gt(0).all()
            or not traces.loser_upper.ge(loser).all() or not traces.loser_upper.lt(20).all()):
        raise ValueError("invalid interval, prefix or crossing")
    if (not np.isfinite(traces.log_diff).all()
            or not np.allclose(traces.log_diff, np.log(traces.static_wealth / traces.ons_wealth),
                               atol=1e-8, rtol=0)
            or not np.allclose(traces.log_diff, traces.favorable_log_diff + traces.adverse_log_diff,
                               atol=1e-10, rtol=0)):
        raise ValueError("path log decomposition")
    syn = traces.loc["synthetic"]
    if (not syn.cap_start.eq(1).all() or not syn.initial.eq(.95).all()
            or not syn.winner.eq("Static").all() or not syn.mean_ons.between(0, .95).all()
            or not syn.favorable_log_diff.ge(0).all() or not syn.adverse_log_diff.le(0).all()):
        raise ValueError("unexpected synthetic trace or sign")
    return dict(discordant=len(traces), synthetic=len(syn),
                favorable=float(syn.favorable_log_diff.mean()),
                adverse=float(syn.adverse_log_diff.mean()), gap=float(syn.log_diff.mean()),
                mean_ons=float(syn.mean_ons.mean()), max_loser_peak=float(traces.loser_upper.max()))


def compute(run: Path, paths=None):
    main, power, matched, parts = _records(run)
    result = {"main": {}, "extended": {}}
    hcc = main[main.dataset.eq("hcc") & main.method.eq("Minimax") & main.recovery.notna()]
    if not hcc.empty:
        worst = hcc.loc[hcc.recovery.idxmin()]
        result["hcc_min_gain"] = dict(gain=float(worst.recovery),
                                      gap=float(worst.reference_test - worst.best))
    if paths is not None:
        result["paths"] = _path_summary(main, pd.read_csv(paths, float_precision="round_trip"))
        result["paths"]["sha256"] = hashlib.sha256(paths.read_bytes()).hexdigest()

    for (dataset, n), rows in main.groupby(["dataset", "n"]):
        ons, static, endpoint = [_index(rows[rows.method.eq(m)])
                                 for m in ("ONS-Raw", "Naive-E", "Endpoint")]
        _agree(ons, static, ["gap", "n_eff", "D", "tau"])
        stats = _accounts(ons, static)
        stats.update(_endpoint(ons, endpoint))
        result["main"].setdefault(dataset, {})[str(int(n))] = stats

    for n, rows in matched.groupby("n"):
        native = rows[rows.cap.eq(.95)]
        ons, static = [_index(native[native.method.eq(m)]) for m in ("ONS-Raw", "Naive-E")]
        low = _index(rows[rows.cap.eq(.5) & rows.method.eq("ONS-Raw")])
        stats = _accounts(ons, static, low)
        if n == 4000:
            endpoint, cover = [_index(parts[parts.parts.eq(k)]) for k in (0, 4)]
            _agree(ons, cover, TRIAL + OUTCOMES)
            stats.update(_endpoint(ons, endpoint))
            vanilla, control = [_index(native[native.method.eq(m)])
                                for m in ("Vanilla-ONS-Raw", "Vanilla-Naive-E")]
            future = _index(power[power.n.eq(8000) & power.method.eq("ONS-Raw")])
            selector = _selector(ons, vanilla, static, control, future)
            current = _index(power[power.n.eq(n) & power.method.eq("ONS-Raw")])
            _agree(ons, current, TRIAL + OUTCOMES + ["U"])
            changed = current.candidate_id.notna() & current.candidate_id.ne(vanilla.candidate_id)
            selector["changed_within"] = int((changed & current.n_eff.le(.85 * n)).sum())
            result["selector_4000"] = selector
        result["extended"][str(int(n))] = stats
    return result


def build(run: Path, paired: Path, paths=None):
    """Add one file to the paired report without writing inside a saved run."""
    dest = paired.resolve()
    target = paired / "diagnostics.json"
    if (dest.is_relative_to(run.resolve()) or target.exists() or target.is_symlink()
            or any((p / f).exists() for p in (dest, *dest.parents)
                   for f in ("protocol.json", "receipt.json", "trials.csv", "paired.csv"))):
        raise ValueError("choose a fresh diagnostics target outside archived runs")
    result = compute(run, paths)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    paired.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf8") as out:
        out.write(payload)
    return result
