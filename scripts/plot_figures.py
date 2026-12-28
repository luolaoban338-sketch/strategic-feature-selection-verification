"""Render the four Stage II figures from saved summary CSVs with Tectonic.

Example: python scripts/plot_figures.py --summaries SUMMARY --trials RUN/trials.csv
         --out NEW_DIRECTORY --cached

Only figure 3 needs the split file. Its HCC score bounds use the intersection
of proposals in the two arms, which cannot be inferred from marginal means.
Use --figures 1 2 4 to omit it. --cached restricts TeX to cached resources.
The coordinates, symbol sizes and line widths are in PDF points.
"""

import argparse
import csv
from hashlib import sha256
import json
from math import ceil, floor, isclose, isfinite, log, log10, sqrt
from pathlib import Path
from statistics import mean, stdev
import subprocess
import tempfile


INK, SLATE, GRID = "162D42", "4E627C", "D4DEE6"
TEAL, BLUE, ORANGE, PURPLE = "007673", "235DAB", "C0470F", "88458B"
BAND, WHITE = "FCE6AC", "FFFFFF"
DASH, DOT, MIX = "4 2.5", "0.75 2.05", "4 1.9 0.75 1.9"
NOISES = ["Gaussian", "t3", "Lognormal"]
SELECT = ["Vanilla-ONS-Raw", "ONS-Raw"]

# The axes describe the default benchmark grids. Missing coordinates could
# otherwise join two distant observations with a misleading continuous line.
GRIDS = {
    "calibration": (0.005, 0.01, 0.025, 0.05, 0.1),
    "shift": tuple(j / 100 for j in range(101)),
    "power": (250, 500, 1000, 2000, 4000, 8000),
    "budget": (0.1, 0.2, 0.35, 0.5, 0.7),
    "scaling": (20, 50, 150, 300),
}


def estimate(row, metric):
    mu = float(row[metric + "_mean"])
    se = float(row[metric + "_sem"])
    if not (isfinite(mu) and isfinite(se) and se >= 0):
        raise ValueError(f"invalid {metric} estimate or standard error")
    if (metric == "error" and not 0 <= mu <= 1) or (metric == "approved" and not 0 <= mu <= 100):
        raise ValueError(f"incorrect range or units for {metric}")
    return mu, se


class Summaries:
    """Read each CSV once and select recorded, unsmoothed estimates."""

    def __init__(self, folder):
        self.folder = folder
        self.tables = {}

    def rows(self, name, **keys):
        if name not in self.tables:
            with (self.folder / (name + ".csv")).open(encoding="utf8", newline="") as f:
                self.tables[name] = list(csv.DictReader(f))
        for row in self.tables[name]:
            if all(row[k] == v if isinstance(v, str) else float(row[k]) == v for k, v in keys.items()):
                yield row

    def series(self, file, x, y, factor=1, **keys):
        points = []
        for row in self.rows(file, **keys):
            k = float(row[x])
            mu, se = estimate(row, y)
            if file == "shift" and k <= 0.10 and (mu or se):
                raise ValueError("strict false approval must be zero at and below the boundary")
            if file == "resolution":
                # The two curves pool different numbers of settings.
                settings = {2000: 18, 4000: 3}[keys["n"]]
                if int(row[y + "_count"]) != settings * 192:
                    raise ValueError("unexpected sample size for cost resolution")
            if y == "labels" and not 0 <= mu <= k:
                raise ValueError("label usage outside its budget")
            if y == "ms" and mu <= se:
                raise ValueError("timing bar outside the log scale")
            points.append((k, factor * mu, factor * se))
        points.sort()
        grid = GRIDS.get(file)
        if file == "resolution":
            grid = (0, 1, 2, 4, 8, 16) if keys["method"] == "Segment" else (1, 2, 4, 8)
        if len(points) != len(grid) or not all(
            isclose(k, v, rel_tol=0, abs_tol=1e-12) for (k, _, _), v in zip(points, grid)
        ):
            raise ValueError(f"incomplete or unexpected {file} grid for {keys}")
        return points


def hcc_bounds(trials, summaries):
    """Match HCC splits before computing bounds. Keep separate gain denominators."""
    receipt = trials.with_name("receipt.json")
    revised = (summaries.folder / "selection_pairs.csv").is_file()
    cap = .95 if revised else .5
    if receipt.is_file():
        expected = json.loads(receipt.read_text("utf8"))["sha256"]["trials.csv"]
        digest = sha256()
        with trials.open("rb") as f:
            for buf in iter(lambda: f.read(1 << 20), b""):
                digest.update(buf)
        if digest.hexdigest() != expected:
            raise ValueError("trials.csv checksum differs from run receipt")

    arms = {method: {} for method in SELECT}
    with trials.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            method = row["method"]
            if row["dataset"] != "hcc" or row["block"] != "main" or method not in arms:
                continue
            rep = int(row["rep"])
            if rep in arms[method]:
                raise ValueError("duplicate HCC split")
            if (
                row["noise"] != "observed"
                or float(row["n"]) != 2000
                or ("cap" in row and float(row["cap"]) != cap)
                or (revised and ("cap" not in row or (method == SELECT[0] and int(row["queue"]) != 1)))
                or int(row["queue"]) not in range(5)
                or ("stream_id" in row and not row["stream_id"])
            ):
                raise ValueError("unexpected HCC benchmark settings")
            eligible = float(row["reference_test"]) - float(row["best"]) > 1e-10
            if bool(row["recovery"]) != eligible:
                raise ValueError("inconsistent HCC gain denominator")
            # The baseline fit remains available even if the selected queue is empty.
            empty = method == "ONS-Raw" and int(row["queue"]) == 0
            if (not row["U"]) != empty or (not empty and not 0 < float(row["U"]) < float("inf")):
                raise ValueError("inconsistent HCC queue and score bound")
            arms[method][rep] = row

    vanilla, cert = (arms[m] for m in SELECT)
    if not vanilla or vanilla.keys() != cert.keys() or set(vanilla) != set(range(len(vanilla))):
        raise ValueError("incomplete HCC split roster")
    for i in vanilla:
        for field in ("d", "reference_test", "best", "stream_id"):
            if vanilla[i].get(field) != cert[i].get(field):
                raise ValueError(f"different HCC split data for {field}")

    def stats(values):
        if len(values) < 2:
            raise ValueError("at least two HCC observations are required")
        return mean(values), stdev(values) / sqrt(len(values))

    both = sorted(i for i in vanilla if vanilla[i]["U"] and cert[i]["U"])
    result = {}
    for method, arm in arms.items():
        (summary,) = summaries.rows("strata", dataset="hcc", method=method)
        if (
            int(summary["error_count"]) != len(arm)
            or summary["noise"] != "observed"
            or any(row["d"] != summary["d"] for row in arm.values())
        ):
            raise ValueError("HCC stratum differs from trials")
        for metric in ("U", "recovery"):
            values = [float(row[metric]) for row in arm.values() if row[metric]]
            if int(summary[metric + "_count"]) != len(values) or not all(
                isclose(a, b, rel_tol=1e-9, abs_tol=1e-10)
                for a, b in zip(estimate(summary, metric), stats(values))
            ):
                raise ValueError(f"HCC {method} {metric} summary differs from trials")
        result[method] = stats([float(arm[i]["U"]) for i in both])
    print(f"HCC score bounds use {len(both)} of {len(vanilla)} splits.")
    return result


def color(h):
    return " ".join(f"{int(h[i : i + 2], 16) / 255:.4f}" for i in (0, 2, 4))


def scale(start, end, lo, hi, transform=lambda x: x):
    a = transform(lo)
    b = (end - start) / (transform(hi) - a)
    return lambda val: start + b * (transform(val) - a)


def hybrid(limit):
    """Linear below the positive threshold, log10 beyond it."""
    return lambda t: 0.7 * t / (0.9 * limit) if t <= limit else 0.7 / 0.9 + log10(t / limit)


def linear_axis(estimates, intervals=4, include_zero=True):
    """Choose ticks that include the outermost standard-error bars."""
    lo = min(mu - se for mu, se in estimates)
    hi = max(mu + se for mu, se in estimates)
    if include_zero:
        lo, hi = min(lo, 0.), max(hi, 0.)
    if hi == lo:
        hi += 1.
    increment = (hi - lo) / intervals
    unit = 10 ** floor(log10(increment))
    step = next(s * unit for s in (1, 2, 2.5, 5, 10) if s * unit >= increment)
    return [i * step for i in range(floor(lo / step), ceil(hi / step) + 1)]


class Plot:
    def __init__(self, height):
        self.height = height
        self.paint = []
        self.text = []

    def path(self, pts, col=SLATE, width=0.65, dash="", fill=None):
        x, y = pts[0]
        op = f"q 1 J 1 j {width} w [{dash}] 0 d {color(col)} RG {x:.3f} {y:.3f} m " + " ".join(
            f"{u:.3f} {v:.3f} l" for u, v in pts[1:]
        )
        op += (" h " + color(fill) + " rg B Q") if fill else " S Q"
        self.paint.append(r"\put(0,0){\special{pdf:content " + op + "}}%")

    def band(self, a, b, c, d, col):
        op = f"q {color(col)} rg {a:.3f} {b:.3f} {c - a:.3f} {d - b:.3f} re f Q"
        self.paint.append(r"\put(0,0){\special{pdf:content " + op + "}}%")

    def label(self, x, y, t, size=8.2, align="", bold=False, up=False):
        s = rf"\fontsize{{{size}bp}}{{{size + 1}bp}}\selectfont " + (r"\bfseries " if bold else "") + t
        if up:
            s = r"\rotatebox{90}{" + s + "}"
        self.text.append(rf"\put({x:.3f},{y:.3f}){{\makebox(0,0)[{align}]{{{s}}}}}%")

    def title(self, x, t):
        self.label(x, self.height - 6.7, t, 9.0, bold=True)

    def mark(self, x, y, style):
        col, symbol, _, r = style
        if not symbol:
            return
        if symbol == "x":
            for s in (-1, 1):
                self.path([(x - r, y + s * r), (x + r, y - s * r)], col, 1.0)
            return
        if symbol == "band":
            self.band(x - r * 1.8, y - r, x + r * 1.8, y + r, col)
            return
        shapes = {
            "s": [(-1, -1), (1, -1), (1, 1), (-1, 1)],
            "t": [(-1, -0.8), (1, -0.8), (0, 1.15)],
            "d": [(0, -1), (1, 0), (0, 1), (-1, 0)],
            "o": [
                (1, 0),
                (0.866, 0.5),
                (0.5, 0.866),
                (0, 1),
                (-0.5, 0.866),
                (-0.866, 0.5),
                (-1, 0),
                (-0.866, -0.5),
                (-0.5, -0.866),
                (0, -1),
                (0.5, -0.866),
                (0.866, -0.5),
            ],
        }
        self.path(
            [(x + u * r, y + v * r) for u, v in shapes[symbol.lower()]],
            col,
            0.91,
            fill=WHITE if symbol.isupper() else col,
        )

    def key(self, x, y, name, style):
        col, _, dash, _ = style
        if dash is not None:
            self.path([(x, y), (x + 15, y)], col, 1.15, dash)
        self.mark(x + 7.5, y, style)
        self.label(x + 18, y, name, 8.2, "l")

    def axes(self, left, right, bot, top, ticks_x, ticks_y, ylabels=True):
        for y, t in ticks_y:
            self.path([(left, y), (right, y)], GRID, 0.55)
            if ylabels:
                self.label(left - 4.5, y, t, 8.1, "r")
                self.path([(left - 2.4, y), (left, y)])
        self.path([(left, top), (left, bot), (right, bot)])
        for x, t in ticks_x:
            self.path([(x, bot - 2), (x, bot)])
            self.label(x, bot - 8, t, 8.1)

    def curve(self, data, fx, fy, style, every=1):
        col, sym, dash, _ = style
        if dash is not None and len(data) > 1:
            self.path([(fx(x), fy(y)) for x, y, _ in data], col, 1.12, dash)
        for i, (x, y, err) in enumerate(data):
            u, v = fx(x), fy(y)
            a, b = fy(y - err), fy(y + err)
            if b - a > 0.2:
                self.path([(u, a), (u, b)], col, 0.78)
                for k in (a, b):
                    self.path([(u - 1.5, k), (u + 1.5, k)], col, 0.78)
            if i % every == 0:
                self.mark(u, v, style)

    def compile(self, number, cached, work):
        h = self.height
        header = r"""\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage{times,graphicx}
\pagestyle{empty}
\begin{document}
\setlength{\unitlength}{1bp}
\setbox0=\hbox{\begin{picture}(486,HEIGHT)%"""
        end = r"""\end{picture}}
\hoffset=-1in
\voffset=-1in
\shipout\vbox{\special{papersize=486bp,HEIGHTbp}\box0}
\end{document}
"""
        source = "\n".join([header, *self.paint, *self.text, end]).replace("HEIGHT", str(h))
        tex = Path(work) / f"figure{number}.tex"
        tex.write_text(source, encoding="ascii")
        cmd = ["tectonic", "--reruns", "0"] + (["--only-cached"] if cached else [])
        p = subprocess.run([*cmd, tex.name], cwd=work, capture_output=True, text=True, errors="replace")
        if p.returncode:
            raise RuntimeError(p.stderr[-2000:])
        pdf = tex.with_suffix(".pdf")
        return pdf


def calibration(source):
    fig = Plot(139)
    loc = {
        "Triple-Median": (ORANGE, "O", "", 2.6),
        "Huber": (PURPLE, "s", DASH, 1.2),
        "Student-t": (BLUE, "d", "", 1.75),
        "ONS": (TEAL, "t", MIX, 1.6),
    }
    logs, ts = (ORANGE, "t", "", 1.4), (TEAL, "O", "", 2.6)
    bot, top = 50, 124
    levels = [0.5, 1, 2.5, 5, 10]
    for j, noise in enumerate(["Lognormal", "t2.2", "Segment", "Shift"]):
        left, right = [(32, 119), (144, 231), (256, 343), (394, 481)][j]
        mid = (left + right) / 2
        fig.title(
            mid,
            [
                r"(a) Lognormal",
                r"(b) Student {\mdseries\itshape t}\raisebox{-1.6bp}{\fontsize{7.2bp}{8bp}\selectfont 2.2}",
                "(c) Cost segment",
                "(d) Triple median",
            ][j],
        )
        if j < 3:
            fx = scale(left + 5, right - 5, 0.5, 10, log)
            xt = [(fx(x), str(x)) for x in levels]
            fig.label(mid, 30.5, r"Level (\%)")
        else:
            fx = scale(left + 3, right - 3, 0, 1)
            xt = [(fx(x), t) for x, t in zip([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"])]
            fig.label(mid, 30.5, r"Shift \textit{v}")
            (h,) = {float(r["h"]) for r in source.rows("shift", noise="Lognormal")}
            if not isfinite(h) or h <= 0:
                raise ValueError("invalid location shift for lognormal noise")
            fig.band(fx(0.1), bot, fx(h + sqrt(h * h + 0.01)), top, BAND)
        if j < 2:
            fy = scale(bot + 4, top - 4, 0, 100, hybrid(0.5))
            yt = [0, 0.5, 2, 10, 100]
        else:
            fy = scale(bot + 4, top - 4, 0, 100)
            yt = [0, 50, 100]
        fig.axes(left, right, bot, top, xt, [(fy(y), str(y)) for y in yt])
        if j < 3:
            t = [0.5 * 20 ** (i / 50) for i in range(51)]
            fig.path([(fx(x), fy(x)) for x in t], INK, 1.0, DOT)
        if j < 2:
            for m, style in loc.items():
                data = source.series("calibration", "alpha", "error", 100, method=m, noise=noise)
                fig.curve(data, lambda x: fx(100 * x), fy, style)
        elif j == 2:
            for m, dash in [("Endpoint-Only", DASH), ("Continuum-ONS", "")]:
                for n, style in [("t2.2", ts), ("Lognormal", logs)]:
                    data = source.series("calibration", "alpha", "error", 100, method=m, noise=n)
                    fig.curve(data, lambda x: fx(100 * x), fy, (style[0], style[1], dash, style[3]))
        else:
            for n, style in [("t2.2", ts), ("Lognormal", logs)]:
                fig.curve(source.series("shift", "v", "error", 100, noise=n), fx, fy, style, every=11)
    fig.label(5.5, 87, r"False approval (\%)", up=True)
    fig.label(364, 87, r"Strict false approval (\%)", up=True)
    fig.key(14, 17.5, "Student-t", loc["Student-t"])
    fig.key(85, 17.5, "Huber", loc["Huber"])
    fig.key(145, 17.5, "Nominal", (INK, "", DOT, 0))
    fig.key(14, 6, "Triple median", loc["Triple-Median"])
    fig.key(95, 6, "ONS", loc["ONS"])
    fig.key(243, 17.5, "Endpoints", (INK, "", DASH, 0))
    fig.key(243, 6, "Continuum", (INK, "", "", 0))
    fig.key(
        314,
        17.5,
        r"Student {\mdseries\itshape t}\raisebox{-1.6bp}{\fontsize{7.2bp}{8bp}\selectfont 2.2}",
        (TEAL, "O", None, 2.6),
    )
    fig.key(314, 6, "Lognormal", (ORANGE, "t", None, 1.6))
    fig.key(391, 17.5, "Reversal interval", (BAND, "band", None, 3.3))
    return fig


STUDENT = r"{\mdseries\itshape t}\raisebox{-1.6bp}{\fontsize{7.2bp}{8bp}\selectfont 3}"


def power(source):
    fig = Plot(140)
    specs = {
        "ONS-Raw": (BLUE, "O", "", 2.9),
        "Historical": (SLATE, "S", MIX, 2.3),
        "Naive-E": (ORANGE, "d", "", 1.85),
        "EB-Raw": (TEAL, "x", DASH, 1.25),
        "CompositeRaw": (PURPLE, "t", DOT, 1.4),
    }
    # Merge the two historical legends only if every plotted point and SE agrees.
    data = {
        (noise, metric): {
            method: source.series("power", "n", metric, method=method, noise=noise)
            for method in [*specs, "Historical-Raw"]
        }
        for noise in NOISES for metric in ("approved", "labels")
    }
    same = all(series["Historical"] == series["Historical-Raw"] for series in data.values())
    if not same:
        specs["Historical-Raw"] = ("9B6A00", "D", DASH, 1.6)
    for j, noise in enumerate(NOISES):
        left = 34 + j * 153
        right = left + 138
        fig.title((left + right) / 2, ["(a) Gaussian", "(b) Student " + STUDENT, "(c) Lognormal"][j])
        fx = scale(left + 6, right - 6, 250, 8000, log)
        for metric, bot, top in [("approved", 84, 126), ("labels", 36, 78)]:
            upper = metric == "approved"
            fy = scale(bot + 4, top - 4, 0, 100 if upper else 8000)
            xt = (
                []
                if upper
                else [(fx(250 * 2**i), k) for i, k in enumerate(["250", "500", "1k", "2k", "4k", "8k"])]
            )
            yt = (
                [(fy(i), str(i)) for i in (0, 50, 100)]
                if upper
                else [(fy(1000 * i), str(i) + ("k" if i else "")) for i in (0, 4, 8)]
            )
            fig.axes(left, right, bot, top, xt, yt, j == 0)
            tracks = data[noise, metric]
            for m, style in specs.items():
                fig.curve(tracks[m], fx, fy, style)
    # Put the common x label below the shared middle column.
    fig.label(6.5, 105, r"Approval (\%)", 7.8, up=True)
    fig.label(6.5, 57, r"Labels used", 7.8, up=True)
    fig.label(256, 17, r"Verification budget")
    legend = [
        (29, "Naive-E", "Static (Naive-E)"),
        (123, "ONS-Raw", "ONS"),
        (186, "EB-Raw", "EB"),
        (238, "Historical", "Historical (both)"),
        (353, "CompositeRaw", "CompositeRaw"),
    ] if same else [
        (6, "Naive-E", "Static (Naive-E)"),
        (91, "ONS-Raw", "ONS"),
        (145, "EB-Raw", "EB"),
        (189, "Historical", "Historical (clip)"),
        (286, "Historical-Raw", "Historical (raw)"),
        (383, "CompositeRaw", "CompositeRaw"),
    ]
    for x, m, name in legend:
        fig.key(x, 5.5, name, specs[m])
    return fig


def selection_points(source, bounds):
    """Equal-weight strata after pairing the selectors separately for each metric."""
    revised = (source.folder / "selection_pairs.csv").is_file()
    samples = [
        ("HCC (2k)", "hcc", 2000),
        ("Credit (2k)", "credit", 2000),
        ("ACS (2k)", "acs", 2000),
        ("Synthetic (2k)", "synthetic", 2000),
        ("Synthetic (4k)" if revised else "4k exploratory", "synthetic", 4000),
    ]
    if revised:
        samples.insert(3, ("ACS (4k)", "acs", 4000))
        samples.insert(2, ("Credit (4k)", "credit", 4000))
    estimates = {}
    for j, (_, dataset, n) in enumerate(samples):
        expected = {"observed"}
        if dataset == "synthetic":
            expected = set(NOISES) if n == 4000 else {*NOISES, "t2.2", "t5", "Pareto"}
        for i, method in enumerate(SELECT):
            keys = {"method": method, "dataset": dataset}
            if dataset == "synthetic":
                keys["d"] = 20
            if revised:
                sub = list(source.rows("selection_pairs", **keys, n=n, cap=.95))
            elif n == 4000:
                sub = list(source.rows("matched_pooled", method=method, cap=.5, n=n))
                if len(sub) != 1:
                    raise ValueError("incomplete matched comparison")
            else:
                sub = list(source.rows("strata", **keys))
            if (revised or n == 2000) and (
                len(sub) != len(expected) or {r["noise"] for r in sub} != expected
            ):
                raise ValueError(f"incomplete selection comparison for {method}, {dataset}, n={n}")
            for variable in ("U", "recovery"):
                parts = [estimate(row, variable) for row in sub]
                mu = mean(u for u, _ in parts)
                se = sqrt(sum(e**2 for _, e in parts)) / len(parts)
                if dataset == "hcc" and variable == "U":
                    if revised and not all(
                        isclose(u, v, rel_tol=1e-9, abs_tol=1e-10)
                        for u, v in zip((mu, se), bounds[method])
                    ):
                        raise ValueError("paired HCC bounds differ from the raw records")
                    mu, se = bounds[method]
                estimates[variable, j, i] = mu, se
    return samples, estimates


def selection(source, bounds):
    fig = Plot(136)
    methods = [(SLATE, "S", None, 2.0), (TEAL, "o", None, 1.9)]
    samples, estimates = selection_points(source, bounds)
    revised = len(samples) == 7
    for a, b, variable, title in [
        (61, 171, "U", r"(a) Score bound {\mdseries\itshape U}"),
        (194, 305, "recovery", r"(b) Gap closed (\%)"),
    ]:
        fig.title((a + b) / 2, title)
        if revised:
            labels = linear_axis([v for k, v in estimates.items() if k[0] == variable])
            fx = scale(a + 4, b - 4, labels[0], labels[-1])
        elif variable == "U":
            fx = scale(a + 4, b - 4, 0, 620)
            labels = [0, 200, 400, 600]
        else:
            fx = scale(a + 4, b - 4, 0, 130, hybrid(1))
            labels = [0, 1, 10, 100]
        fig.band(a, 34.5, b, 47.3 if revised else 52., "FFF4DE")
        for j, (name, _, _) in enumerate(samples):
            y = 116 - 12.5 * j if revised else 114 - 17.7 * j
            if variable == "U":
                fig.label(a - 4, y, name, 8.15, "r")
            fig.path([(a, y), (b, y)], GRID, 0.55)
            for i in range(2):
                mu, se = estimates[variable, j, i]
                t = y + 2.5 - 5 * i
                x1, x2 = fx(mu - se), fx(mu + se)
                if x2 - x1 > 0.25:
                    fig.path([(x1, t), (x2, t)], methods[i][0], 0.87)
                    for k in (x1, x2):
                        fig.path([(k, t - 1.5), (k, t + 1.5)], methods[i][0], 0.87)
                fig.mark(fx(mu), t, methods[i])
        fig.path([(a, 34.5), (b, 34.5)])
        for k in labels:
            fig.path([(fx(k), 34.5), (fx(k), 32.5)])
            fig.label(fx(k), 26.5, f"{k:g}", 8.1)
    fig.key(105, 8, "Vanilla", methods[0])
    fig.key(184, 8, "Cert-SFS", methods[1])
    a, b = 345, 481
    fig.title((a + b) / 2, "(c) Budget split")
    fx = scale(a + 5, b - 5, 10, 70)
    budget = {noise: source.series("budget", "ratio", "recovery", method="ONS-Raw", noise=noise)
              for noise in NOISES}
    if revised:
        ticks = linear_axis([(mu, se) for seq in budget.values() for _, mu, se in seq])
        fy = scale(38.5, 117.5, ticks[0], ticks[-1])
    else:
        ticks = (0, 20, 40, 60)
        fy = scale(38.5, 117.5, 0, 70)
    fig.axes(
        a,
        b,
        34.5,
        122,
        [(fx(x), str(x)) for x in (10, 20, 35, 50, 70)],
        [(fy(y), f"{y:g}") for y in ticks],
    )
    fig.label(318, 78, r"Gap closed (\%)", up=True)
    fig.label((a + b) / 2, 16.5, r"Validation share (\%)")
    for noise, x, style, name in [
        ("Gaussian", 313, (BLUE, "O", "", 2.8), "Gaussian"),
        ("t3", 373, (PURPLE, "S", DASH, 1.9), STUDENT),
        ("Lognormal", 409, (ORANGE, "t", MIX, 1.3), "Lognormal"),
    ]:
        fig.curve(budget[noise], lambda v: fx(v * 100), fy, style)
        fig.key(x, 5.5, name, style)
    return fig


def resolution(source):
    fig = Plot(146)
    small, large, width = (TEAL, "o", "", 1.65), (ORANGE, "t", DASH, 1.85), (BLUE, "S", DOT, 1.8)
    direct, fast = (SLATE, "S", "", 2.6), (PURPLE, "o", DASH, 1.3)
    bot, top = 41, 131
    widths = {m: source.series("resolution", "parts", "width", method=m, n=2000)
              for m in ("Segment", "Rectangle")}
    high = max(mu + se for vals in widths.values() for x, mu, se in vals if x)
    width_ticks = [0, .1, .2] if high <= .22 else linear_axis([(high, 0)], intervals=3)
    width_max = max(.22, width_ticks[-1])
    for i, (a, b, m) in enumerate([(32, 114, "Segment"), (126, 207, "Rectangle")]):
        fig.title((a + b) / 2, ("(a) " if i == 0 else "(b) ") + m)
        levels = [0, 1, 2, 4, 8, 16] if i == 0 else [1, 2, 4, 8]
        fx = scale(a + 4, b - 4, 0, len(levels) - 1)
        fy = scale(bot + 5, top - 5, 0, 100)
        fw = scale(bot + 5, top - 5, 0, width_max)
        fig.axes(
            a,
            b,
            bot,
            top,
            [(fx(j), str(x) if x else "E") for j, x in enumerate(levels)],
            [(fy(y), str(y)) for y in (0, 50, 100)],
            i == 0,
        )
        fig.label((a + b) / 2, 22.5, "Parts per axis")
        fig.path([(b, bot), (b, top)], BLUE)
        for z in width_ticks:
            fig.path([(b, fw(z)), (b + 2, fw(z))], BLUE)
            if i:
                fig.label(b + 4.5, fw(z), f"{z:g}", 8.1, "l")
        for budget, style in [(2000, small), (4000, large)]:
            vals = source.series("resolution", "parts", "approved", method=m, n=budget)
            if [k for k, _, _ in vals] != levels:
                raise ValueError(m)
            if not i:
                fig.curve(vals[:1], fx, fy, style)
            fig.curve([p for p in vals if p[0]], lambda x: fx(levels.index(x)), fy, style)
        fig.curve([p for p in widths[m] if p[0]], lambda x: fx(levels.index(x)), fw, width)
    fig.label(6, 86, r"Approval (\%)", up=True)
    fig.label(229, 86, "Score width", up=True)
    fig.key(3, 7, "2k (18 settings)", small)
    fig.key(81, 7, "4k (3 settings)", large)
    fig.key(160, 7, "Width at 2k", width)
    for a, b, metric, title in [(264, 350, "ms", "(c) Runtime (ms)"), (389, 480, "W", "(d) Test MSE")]:
        fig.title((a + b) / 2, title)
        fx = scale(a + 5, b - 6, 20, 300, log)
        values = {e: source.series("scaling", "d", metric, method=e) for e in ("Direct", "Schur")}
        points = [(mu, se) for seq in values.values() for _, mu, se in seq]
        low = min(mu - se for mu, se in points)
        high = max(mu + se for mu, se in points)
        if metric == "ms":
            lo = 5 if low >= 5 else 10 ** floor(log10(low))
            hi = max(1000, 10 ** ceil(log10(high)))
            fy = scale(bot + 4, top - 4, lo, hi, log)
            yt = [(fy(10**i), f"{10**i:g}") for i in range(ceil(log10(lo)), ceil(log10(hi)) + 1)]
        elif low < .275 or high > .41:
            ticks = linear_axis(points, include_zero=False)
            fy = scale(bot + 4, top - 4, ticks[0], ticks[-1])
            yt = [(fy(y), f"{y:.3f}") for y in ticks]
        else:
            fy = scale(bot + 4, top - 4, 0.275, 0.41)
            yt = [(fy(y), f"{y:.3f}") for y in [0.275, 0.300, 0.325, 0.350, 0.375, 0.400]]
        fig.axes(a, b, bot, top, [(fx(k), str(k)) for k in [20, 50, 150, 300]], yt)
        fig.label((a + b) / 2, 22.5, r"Dimension \textit{d}")
        for engine, style in [("Direct", direct), ("Schur", fast)]:
            fig.curve(values[engine], fx, fy, style)
    fig.key(290, 7, "Direct", direct)
    fig.key(365, 7, "Schur + direct", fast)
    return fig


def check_destination(out, summaries, trials=None):
    dest = out.resolve()
    if out.exists() or out.is_symlink():
        raise ValueError("choose a new output directory")
    if dest.is_relative_to(summaries.resolve()):
        raise ValueError("write outside the summary directory")
    markers = ("receipt.json", "protocol.json", "trials.csv", "paired.csv")
    if (trials and dest.is_relative_to(trials.resolve().parent)) or any(
        (p / m).exists() for p in dest.parents for m in markers
    ):
        raise ValueError("write outside archived runs")


def draw(summaries, out, trials=None, figures=(1, 2, 3, 4), cached=False):
    check_destination(out, summaries, trials)
    if len(set(figures)) != len(figures):
        raise ValueError("duplicate figure numbers")
    if 3 in figures and trials is None:
        raise ValueError("figure 3 needs --trials RUN/trials.csv to compute complete HCC pairs")

    source = Summaries(summaries)
    makers = {
        1: calibration,
        2: power,
        3: lambda data: selection(data, hcc_bounds(trials, data)),
        4: resolution,
    }
    plots = {i: makers[i](source) for i in figures}

    # Finish every requested rendering before creating the destination.
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        rendered = [plot.compile(i, cached, Path(work)) for i, plot in plots.items()]
        out.mkdir()
        for pdf in rendered:
            with (out / pdf.name).open("xb") as target:
                target.write(pdf.read_bytes())
            print(f"Wrote {pdf.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", type=Path, required=True, help="CSV export from summarize_stage2.py")
    parser.add_argument("--out", type=Path, required=True, help="new directory outside all inputs")
    parser.add_argument("--trials", type=Path, help="the same run's trials.csv, required for figure 3")
    parser.add_argument("--cached", action="store_true", help="use only cached Tectonic resources")
    parser.add_argument("--figures", type=int, nargs="+", choices=[1, 2, 3, 4], default=[1, 2, 3, 4])
    args = parser.parse_args()
    draw(args.summaries, args.out, args.trials, args.figures, args.cached)
