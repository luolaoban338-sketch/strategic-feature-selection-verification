"""Plot recorded Stage II rows. Usage: plot_stage2.py --run RUN_DIR --out PAPER_DIR

The archived paired.csv supplies separately labelled
exploratory comparisons. Error bars give one Monte Carlo standard error of
the mean, conditional on the source datasets. Each pooled panel assigns
equal weight to each independent dimension/noise stratum.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


INK, SLATE, GRID = "#192f48", "#5a6b80", "#d9e1e8"
TEAL, BLUE, ORANGE, PURPLE, BAND = "#007a77", "#2564ad", "#c34c19", "#824b94", "#fae2ac"
WIDTH = 6.75
NOISES = ("Gaussian", "t3", "Lognormal")
NAMES = {"Gaussian": "Gaussian", "t3": r"$t_3$", "Lognormal": "Lognormal", "t2.2": r"$t_{2.2}$"}
NOISE_STYLE = {"Gaussian": (BLUE, "o", "-"), "t3": (PURPLE, "s", "--"),
               "Lognormal": (ORANGE, "^", "-"), "t2.2": (TEAL, "o", "--")}
LEVELS = np.array([.005, .01, .025, .05, .1])
ERROR_METHODS = {
    "Student-t": ("Student-t", BLUE, "D", "-"),
    "Triple-Median": ("Triple median", ORANGE, "o", "-"),
    "Huber": ("Huber", PURPLE, "s", "--"),
    "ONS": ("ONS-Raw", TEAL, "^", "-"),
}
POWER = {
    "Naive-E": ("Naive-E", ORANGE, "D", "-"),
    "ONS-Raw": ("ONS-Raw", BLUE, "o", "-"),
    "EB-Raw": ("EB-Raw", TEAL, "x", "--"),
    "Historical": ("Historical", SLATE, "s", "-."),
    "CompositeRaw": ("CompositeRaw", PURPLE, "^", "-"),
}
SELECTORS = {"Vanilla-ONS-Raw": ("Vanilla-SFS", SLATE, "s"),
             "ONS-Raw": ("Cert-SFS", TEAL, "o")}


def _style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "pdf.compression": 9, "font.size": 7.0,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": SLATE,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": .55, "axes.labelsize": 7.1, "axes.labelpad": 2.,
        "axes.titleweight": "bold", "axes.titlesize": 7.5, "axes.titlepad": 4.,
        "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": .45,
        "legend.frameon": False, "legend.fontsize": 6.8,
        "legend.handlelength": 1.65, "legend.handletextpad": .4,
        "legend.borderpad": .05, "legend.columnspacing": 1.2,
        "xtick.labelsize": 6.4, "ytick.labelsize": 6.4,
        "xtick.major.width": .5, "ytick.major.width": .5,
        "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "xtick.major.pad": 2., "ytick.major.pad": 2.,
        "xtick.color": INK, "ytick.color": INK,
    })


def _save(fig, out, name):
    fig.savefig(out / (name + ".pdf"), metadata={
        "Title": "Strategic feature selection / " + name,
        "CreationDate": None, "ModDate": None, "Creator": "plot_stage2.py",
    })
    plt.close(fig)


def _key(label, color, marker="", ls="-", *, hollow=False):
    return Line2D([], [], label=label, color=color, marker=marker,
                  markerfacecolor="white" if hollow else color,
                  linestyle=ls, markersize=3.5, markeredgewidth=.8, linewidth=1.15)


def _legend(fig, items, center, y=.015, columns=None, **kw):
    fig.legend(handles=items, loc="lower center", bbox_to_anchor=(center, y),
               ncol=columns or len(items), borderaxespad=0, **kw)


def _stats(rows, key, value, strata=(), multiplier=1):
    """Return coordinates, equal-stratum means and SEs from independent repetitions."""
    fields = [key, *strata]
    if rows.empty or rows.duplicated(fields + ["rep"]).any():
        raise ValueError(f"expected one row per {fields} and repetition")
    tab = rows.groupby(fields, sort=True)[value].agg(["count", "mean", "sem"])
    if (tab["count"] < 2).any() or not np.isfinite(tab).all().all():
        raise ValueError(f"insufficient observations for {value}")
    nstrata = len(rows[list(strata)].drop_duplicates()) if strata else 1
    if not (tab.groupby(level=0).size() == nstrata).all():
        raise ValueError("unbalanced stratum set")
    mu = tab["mean"].groupby(level=0).mean()
    se = np.sqrt((tab["sem"]**2).groupby(level=0).sum()) / nstrata
    return mu.index.to_numpy(), mu.to_numpy()*multiplier, se.to_numpy()*multiplier


def _curve(ax, data, color, marker, ls="-", *, hollow=False, ms=3.0, z=3):
    x, y, se = data
    ax.errorbar(x, y, yerr=se, color=color, marker=marker, ls=ls, lw=1.15,
                elinewidth=.7, capsize=1.4, capthick=.7, ms=ms,
                markerfacecolor="white" if hollow else color,
                markeredgewidth=.8, zorder=z)


def _calibration_figure(cal, shift, eps, out):
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.08))
    fig.subplots_adjust(left=.08, right=.977, bottom=.33, top=.87, wspace=.38)
    for ax in axes[:3]:
        ax.set_xscale("log")
        ax.set_xlim(.42, 12)
        ax.set_xticks(100*LEVELS, [".5", "1", "2.5", "5", "10"])
        ax.minorticks_off()
        ax.set_xlabel(r"Level $\alpha$ (%)")
        reference = np.geomspace(100*LEVELS.min(), 100*LEVELS.max(), 160)
        ax.plot(reference, reference, ls=":", color=INK, lw=1., zorder=1)
    axes[0].set_ylabel("False approval (%)")
    for ax, noise in zip(axes[:2], ("Lognormal", "t2.2")):
        ax.set_yscale("symlog", linthresh=.5, linscale=.7)
        ax.set_ylim(-.09, 165)
        ax.set_yticks([0,.5,2,10,100], ["0",".5","2","10","100"])
        ax.set_title(f"Location / {NAMES[noise]}")
        rows = cal[(cal.scenario == "location") & (cal.noise == noise)]
        for method, (_, color, marker, ls) in ERROR_METHODS.items():
            x, y, se = _stats(rows[rows.method == method], "alpha", "error", multiplier=100)
            _curve(ax, (x*100, y, se), color, marker, ls,
                   hollow=method == "Triple-Median", ms=4 if method == "Triple-Median" else 2.6)
    ax = axes[2]
    ax.set_title("Cost segment")
    ax.set_ylim(-7, 107)
    ax.set_yticks([0, 50, 100])
    for method, ls in (("Endpoint-Only","--"), ("Continuum-ONS","-")):
        for noise in ("t2.2", "Lognormal"):
            rows = cal[(cal.scenario == "segment") & (cal.noise == noise) & (cal.method == method)]
            x, y, se = _stats(rows, "alpha", "error", multiplier=100)
            color, marker, _ = NOISE_STYLE[noise]
            _curve(ax, (x*100,y,se), color, marker, ls,
                   hollow=noise == "t2.2", ms=4.5 if noise == "t2.2" else 2.3)
    ax = axes[3]
    ax.set_title("Strict violation (θ > 0)")
    ax.set_xlabel(r"Shift $v$")
    ax.set_ylim(-7, 107)
    ax.set_yticks([0, 50, 100])
    ax.set_xlim(0, 1)
    ax.set_xticks([0,.25,.5,.75,1], ["0",".25",".5",".75","1"])
    h = shift[shift.noise == "Lognormal"].h.unique().item()
    ax.axvspan(np.sqrt(eps), h+np.sqrt(h*h+eps), color=BAND, linewidth=0, zorder=0)
    for noise in ("Lognormal", "t2.2"):
        x, y, se = _stats(shift[shift.noise == noise], "v", "error", multiplier=100)
        color, marker, _ = NOISE_STYLE[noise]
        ax.fill_between(x, y-se, y+se, color=color, alpha=.3, lw=0)
        ax.plot(x, y, color=color, lw=1.2, marker=marker, markevery=11, ms=2.6)
    _legend(fig, [_key(*s, hollow=k=="Triple-Median") for k,s in ERROR_METHODS.items()]
            + [_key("Nominal", INK, "", ":")], .274, columns=3)
    _legend(fig, [_key("Endpoints", INK, "", "--"), _key("Continuum", INK),
                  _key(NAMES["t2.2"], TEAL, "o", ""), _key("Lognormal", ORANGE, "^", ""),
                  Patch(label="Reversal interval", color=BAND)], .76, columns=3)
    _save(fig,out,"figure1")


def _mini(cal, out):
    rows = cal[(cal.noise == "Lognormal") & (cal.alpha == .05)]
    fig, ax = plt.subplots(figsize=(3.25, 1.32))
    fig.subplots_adjust(left=.315, right=.83, bottom=.19, top=.815)
    spec = [("Unverified", "Unverified"), ("Student-t", "Student-t"),
            ("Triple-Median", "Triple median"), ("ONS", "ONS-Raw"),
            ("Endpoint-Only", "Endpoints"), ("Continuum-ONS", "Continuum")]
    ticks = np.array([5.6,4.6,3.6,2.6,1,0])
    ax.axhline(1.8, lw=.6, color=GRID)
    ax.axvline(5, lw=.85, ls=":", color=INK)
    ax.grid(False)
    for (method, _), j in zip(spec, ticks):
        scenario = "location" if j > 1 else "segment"
        data = rows[(rows.method == method) & (rows.scenario == scenario)]
        _, mu, se = _stats(data, "alpha", "error", multiplier=100)
        color = TEAL if method in ("ONS", "Continuum-ONS") else ORANGE
        ax.hlines(j, 0, mu[0], color=color, lw=2)
        ax.errorbar(mu[0], j, xerr=se[0], color=color, fmt="o", ms=3.2, lw=.8, capsize=1.3)
        ax.text(1.043, j, f"{mu[0]:.1f}%", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=6.8, color=color)
    ax.set_xlim(-2.8,103)
    ax.set_xticks([0,25,50,75,100])
    ax.set_ylim(-.55,6.2)
    ax.set_yticks(ticks, [x[1] for x in spec])
    ax.tick_params(axis="y", length=0, pad=4, labelsize=6.8)
    ax.spines["left"].set_visible(False)
    fig.text(.045,.895,r"Lognormal false approvals at $\alpha=5\%$", fontsize=7.4,
             color=INK, weight="bold")
    _save(fig,out,"mini")


def _power(rows, out, native_cap=None):
    expected = native_cap if native_cap is not None else np.where(rows.method.eq("Naive-E"), .95, .5)
    if (native_cap not in (None, .95) or ("cap" in rows and not rows.cap.eq(expected).all())
            or (native_cap is not None and "cap" not in rows)):
        raise ValueError("native betting caps differ from the figure legend")
    # Combine identical clipped/raw historical paths only after a row-level check.
    values = rows.pivot(index=["rep", "noise", "n"], columns="method", values=["approved","labels"])
    if values.isna().any().any() or set(values.approved) != set(POWER) | {"Historical-Raw"}:
        raise ValueError("incomplete native betting comparison")
    duplicate = all(values[k]["Historical"].equals(values[k]["Historical-Raw"])
                    for k in ("approved", "labels"))
    methods = POWER.copy()
    if duplicate:
        methods["Historical"] = ("Historical (both)", *methods["Historical"][1:])
    else:
        methods["Historical-Raw"] = ("Historical-Raw", "#996800", "+", "--")
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 2.74))
    fig.subplots_adjust(left=.095, right=.978, bottom=.265, top=.90, wspace=.14, hspace=.18)
    for col, noise in enumerate(NOISES):
        axes[0, col].set_title(NAMES[noise])
        data = rows[rows.noise == noise]
        for i, value in enumerate(["approved", "labels"]):
            ax = axes[i, col]
            for method, (_, color, marker, ls) in methods.items():
                points = _stats(data[data.method == method], "n", value)
                # Distinct symbols preserve both marks when two estimates coincide.
                hollow = method in ("Historical","ONS-Raw")
                _curve(ax, points, color, marker, ls, hollow=hollow, ms=4.1 if hollow else 2.7)
            ax.set_xscale("log", base=2)
            ax.set_xlim(205, 9650)
            ax.set_xticks([250,500,1000,2000,4000,8000], ["250","500","1k","2k","4k","8k"])
            if i == 0:
                ax.set_ylim(-7, 108)
                ax.set_yticks([0,50,100])
                ax.tick_params(labelbottom=False)
            else:
                ax.set_ylim(-340, 8500)
                ax.set_yticks([0,2000,4000,6000,8000], ["0","2k","4k","6k","8k"])
            if col > 0:
                ax.tick_params(labelleft=False)
    axes[0,0].set_ylabel("Approval (%)")
    axes[1,0].set_ylabel("Labels used")
    axes[1,1].set_xlabel("Verification budget")
    keys = []
    for method, (name, color, marker, ls) in methods.items():
        cap = "0.95" if method == "Naive-E" or native_cap == .95 else "0.50"
        keys.append(_key(f"{name} (c={cap})", color, marker, ls, hollow=method in ("ONS-Raw","Historical")))
    _legend(fig, keys, .5, columns=3)
    _save(fig,out,"figure2")


def _selection_studies(trials, paired, native_cap=.5):
    main = trials[(trials.block == "main") & trials.method.isin(SELECTORS)]
    if "cap" in main and not main.cap.eq(native_cap).all():
        raise ValueError("unexpected ONS cap in main comparison")
    synth = main[(main.dataset == "synthetic") & (main.d == 20)]
    extra = paired[(paired.block == "matched") & paired.method.isin(SELECTORS) & (paired.d == 20)]
    studies = {"HCC (2k)": main[main.dataset == "hcc"], "Credit (2k)": main[main.dataset == "credit"],
               "ACS (2k)": main[main.dataset == "acs"], "Synthetic (2k)": synth}
    # All paired rows reuse exactly the same extended splits, including at 2k.
    fields = ["noise", "rep", "method"]
    locked = synth[synth.noise.isin(NOISES)].set_index(fields).sort_index().index
    if set(locked.get_level_values("noise")) != set(NOISES) or not locked.is_unique:
        raise ValueError("invalid extended split roster")
    for n in (2000,4000,8000):
        for cap in (.5,.95):
            sample = extra[(extra.n == n) & (extra.cap == cap)]
            if not sample.set_index(fields).sort_index().index.equals(locked):
                raise ValueError(f"incomplete ONS comparison at n={n} and c={cap}")
            studies[f"{n//1000}k   c={cap:.2f}"] = sample
    return studies


def _selection(trials, paired, out, native_cap=.5):
    studies = _selection_studies(trials, paired, native_cap)
    fig = plt.figure(figsize=(WIDTH, 2.55))
    a = fig.add_axes((.124, .255, .150, .642))
    b = fig.add_axes((.311, .255, .159, .642))
    delta = fig.add_axes((.493, .255, .148, .642))
    c = fig.add_axes((.734, .255, .241, .642))
    delta.set_ylim(len(studies)-.42, -.58)
    delta.set_title("Δ ± SE (pp)")
    delta.axhspan(3.5,len(studies)-.42, lw=0, facecolor="#f9f2e5", zorder=0)
    delta.set_axis_off()
    for ax, value, title in [(a,"U",r"Score bound $U$"), (b,"recovery","Gap closed (%)")]:
        for j, data in enumerate(studies.values()):
            # Match the head and the vanilla fit on runs with the quantity defined.
            wide = data.pivot(index=["noise","rep"], columns="method", values=value).dropna()
            group = wide.reset_index()
            if len(wide) == 0 or group.noise.nunique() != data.noise.nunique():
                raise ValueError(f"empty paired comparison for {value}")
            group["row"] = j
            if value == "recovery":
                group["difference"] = group["ONS-Raw"] - group["Vanilla-ONS-Raw"]
                _, diff, diff_se = _stats(group, "row", "difference", ("noise",))
                estimate = f"{diff[0]:+.2f}" if abs(diff[0]) >= .005 else "0.00"
                delta.text(.5, j, f"{estimate} ± {diff_se[0]:.2f}", ha="center",
                           va="center", fontsize=6.45, color=INK)
            for i, (method, (_, color, marker)) in enumerate(SELECTORS.items()):
                _, mu, se = _stats(group, "row", method, ("noise",))
                ax.errorbar(mu[0], j + (i-.5)*.28, xerr=se[0], color=color, fmt=marker,
                            markerfacecolor=color if i else "white",
                            ms=3.6, lw=.85, capsize=1.75, markeredgewidth=.9)
        ax.set_ylim(len(studies)-.42, -.58)
        ax.axhspan(3.5,len(studies)-.42, lw=0, facecolor="#f9f2e5", zorder=0)
        ax.set_title(title)
        ax.set_yticks(range(len(studies)), list(studies) if ax is a else [])
        ax.tick_params(axis="y", length=0, pad=4)
        ax.spines["left"].set_visible(False)
    a.set_xlim(left=0)
    a.locator_params(axis="x", nbins=3)
    b.set_xscale("symlog", linthresh=1, linscale=.7)
    left, right = b.get_xlim()
    b.set_xlim(min(-.25,left),max(165,right))
    ticks = [t for t in (-100,-10,-1,0,1,10,100) if b.get_xlim()[0]<=t<=b.get_xlim()[1]]
    b.set_xticks(ticks, [str(t) for t in ticks])
    b.minorticks_off()
    c.set_title("Budget split (4k)")
    c.set_ylabel("Gap closed (%)")
    split = trials[(trials.d == 20) & (trials.block == "split") & (trials.dataset == "synthetic")]
    for noise in NOISES:
        x,y,se = _stats(split[split.noise == noise], "ratio", "recovery")
        _curve(c, (x*100, y, se), *NOISE_STYLE[noise])
    c.set_xlabel("Validation share (%)")
    ticks = np.sort(split.ratio.unique()) * 100
    if len(ticks) <= 6 and (len(ticks) == 1 or np.diff(ticks).min() >= 6):
        c.set_xticks(ticks)
    c.set_xlim(ticks[0]-4,ticks[-1]+5)
    c.set_ylim(bottom=min(-5,c.get_ylim()[0]), top=max(70, c.get_ylim()[1]))
    fig.text(.340, .137, f"ONS-Raw   ·   Δ = Cert-SFS − Vanilla-SFS   ·   Top four rows c={native_cap:.2f}",
             ha="center", fontsize=6.25, color=INK)
    fig.text(.340, .080, "Shaded rows use three synthetic noise laws (exploratory).",
             ha="center", fontsize=6.25, color=INK)
    _legend(fig, [_key(*v, "", hollow=k.startswith("Vanilla")) for k,v in SELECTORS.items()], .336, y=.005)
    _legend(fig, [_key(NAMES[k], *NOISE_STYLE[k]) for k in NOISES], .804, columnspacing=.75)
    _save(fig,out,"figure3")


def _scaling(trials, paired, scaling, out):
    fig = plt.figure(figsize=(WIDTH,2.04))
    a,b,c,d = [fig.add_axes((left,.303,width,.566))
               for left,width in ((.076,.168),(.276,.152),(.568,.166),(.805,.175))]
    for ax, method in ((a,"Segment"),(b,"Rectangle")):
        ax.set_title(method)
        right = ax.twinx()
        right.grid(False)
        right.spines["right"].set_visible(True)
        right.spines["right"].set_color(BLUE)
        right.set_ylim(-.015,.235)
        right.set_yticks([0,.1,.2], ["0",".1",".2"])
        right.tick_params(color=BLUE, labelcolor=BLUE, labelright=ax is b)
        if ax is b:
            right.set_ylabel("Score width", color=BLUE)
        ax.set_ylim(-7,107)
        ax.set_yticks([0,50,100])
        ax.tick_params(labelleft=ax is a)
        ax.set_xlabel("Parts per axis")
        if ax is a:
            ax.set_ylabel("Approval (%)")
        for data, n, style in ((trials,2000,(TEAL,"o","-")), (paired,4000,(ORANGE,"^","--"))):
            rows = data[(data.block == "parts") & (data.n == n) & (data.method == method)]
            x,y,se = _stats(rows, "parts", "approved", ("d","noise"))
            at = np.arange(len(x))
            ax.set_xticks(at, ["E" if t == 0 else str(int(t)) for t in x])
            ax.set_xlim(-.35,len(x)-.65)
            # The endpoint-only comparison is a separate design.
            if x[0] == 0:
                _curve(ax, (at[:1],y[:1],se[:1]), *style)
            _curve(ax, (at[x>0], y[x>0], se[x>0]), *style)
            if n == 2000:
                _, width, width_se = _stats(rows[rows.parts>0], "parts", "width", ("d","noise"))
                right.set_ylim(top=max(right.get_ylim()[1],1.05*max(width+width_se)))
                _curve(right, (at[x>0],width,width_se),BLUE,"s",":",hollow=True)
    engines = [("Direct",SLATE,"s","-"), ("Schur",PURPLE,"o","--")]
    for ax, metric, title in ((c,"ms","Runtime (ms)"),(d,"W","Test MSE")):
        ax.set_title(title)
        for engine,color,marker,ls in engines:
            data = _stats(scaling[scaling.method == engine], "d", metric)
            _curve(ax, data, color, marker, ls, hollow=engine=="Direct",
                   ms=4.6 if engine=="Direct" else 2.5)
        ax.set_xscale("log")
        ax.set_xlim(16,375)
        ax.set_xticks([20,50,150,300], ["20","50","150","300"])
        ax.set_xlabel(r"Dimension $d$")
        ax.minorticks_off()
    c.set_yscale("log")
    c.set_yticks([10,100,1000],["10","100","1k"])
    c.minorticks_off()
    _legend(fig, [_key("2k",TEAL,"o"), _key("4k exploratory",ORANGE,"^","--"),
                  _key("Width at 2k",BLUE,"s",":",hollow=True)], .263)
    _legend(fig, [_key("Direct",SLATE,"s","-",hollow=True),
                  _key("Schur + direct",PURPLE,"o","--")], .764)
    _save(fig,out,"figure4")


def _read(run, receipt, name, columns, optional=()):
    path = run / (name + ".csv")
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != receipt["sha256"][path.name]:
        raise ValueError(f"checksum mismatch for {path.name}")
    fields = set(columns.split())
    wanted = fields.union(optional)
    frame = pd.read_csv(path, usecols=lambda col: col in wanted)
    if not fields.issubset(frame.columns):
        raise ValueError(f"missing fields for {path.name}")
    if len(frame) != receipt["rows"][name]:
        raise ValueError(f"row count mismatch for {path.name}")
    return frame


def _check_output(run, out):
    dest = out.resolve()
    # Summary exports and raw runs both contain fair.csv and calibration.csv.
    markers = ("receipt.json", "protocol.json", "trials.csv", "paired.csv")
    if dest.is_relative_to(run.resolve()) or any(
            (p / m).exists() for p in (dest, *dest.parents) for m in markers):
        raise ValueError("write outside the archived run")
    for name in ("mini", "figure1", "figure2", "figure3", "figure4"):
        pdf = dest / (name + ".pdf")
        if pdf.is_symlink() or (pdf.exists() and (not pdf.is_file() or pdf.stat().st_nlink > 1)):
            raise ValueError(f"refusing to overwrite linked or invalid PDF {pdf}")


def draw(run, out):
    _check_output(run, out)
    receipt = json.loads((run / "receipt.json").read_text(encoding="utf8"))
    source = (run / "protocol.json").read_bytes()
    if hashlib.sha256(source).hexdigest() != receipt["sha256"]["protocol.json"]:
        raise ValueError("protocol checksum mismatch")
    plan = json.loads(source)
    out.mkdir(exist_ok=True,parents=True)
    common = "block noise method rep d n U recovery approved parts width"
    trials = _read(run, receipt, "trials", common + " dataset ratio labels", optional=("cap",))
    if "common_caps" in plan and "cap" not in trials:
        raise ValueError("missing native betting caps")
    paired = _read(run, receipt, "paired", common + " cap")
    scaling = _read(run, receipt, "scaling", "rep d ms W method")
    cal = _read(run, receipt, "calibration", "rep noise scenario block method alpha error h v")
    shift = cal[cal.block == "shift"]
    cal = cal[cal.block == "calibration"]
    _style()
    _mini(cal, out)
    _calibration_figure(cal,shift,plan["eps"],out)
    _power(trials[(trials.block == "power") & (trials.d == 20) &
                  (trials.dataset == "synthetic")],out,plan.get("native_cap"))
    _selection(trials,paired,out,plan.get("native_cap",.5))
    _scaling(trials,paired,scaling,out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args()
    draw(arguments.run,arguments.out)
