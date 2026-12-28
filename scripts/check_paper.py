"""Read-only checks for the 21-page Stage II.1 edition. Manuscript inputs stay local."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import re
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("synthetic", "hcc", "credit", "acs")
METHODS = ("Nominal", "Minimax", "Student", "Triple", "Huber", "Endpoint",
           "Vanilla-Historical", "Vanilla-ONS-Raw", "Historical", "Historical-Raw",
           "Naive-E", "ONS-Raw", "EB-Raw", "CompositeRaw")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def index(path, *keys):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        require(set(keys) <= set(fields) and len(set(fields)) == len(fields),
                f"Invalid columns in {path.name}")
        result = {}
        for row in reader:
            key = tuple(row[k] for k in keys)
            require(None not in row and all(key) and key not in result,
                    f"Duplicate or invalid key in {path.name}: {key}")
            result[key] = row
        return result


def cell(row, field, digits=None, paired=False):
    """Only the error columns need conversion from rates to percentages."""
    x = float(row[field if paired else field + "_mean"])
    se = float(row[field + ("_se" if paired else "_sem")])
    require(math.isfinite(x) and math.isfinite(se) and se >= 0, field)
    if field == "error":
        x, se = 100 * x, 100 * se
    if digits is None:
        if not se and x in (0, 100):
            return str(int(x)), "0"
        digits = 3 if field == "W" else 2 if 0 < abs(x) < .1 or 0 < se < .05 else 1
    if paired and x == se == 0:
        return "0", "0"
    return f"{x:.{digits}f}", f"{se:.{digits}f}"


def check_block(text, number, header, expected):
    """Check the row and column even when two methods have identical results."""
    parts = text.split(f"\nTable {number}. ")
    require(len(parts) == 2, f"Missing or duplicate caption for Table {number}")
    body = parts[1].split("\nTable ", 1)[0]
    heading = "\n" + header.split()[0] + "\n"
    require(heading in body, f"Missing header in Table {number}")
    body = body[body.index(heading):]
    if number == 5:  # Stop at the next paragraph heading before an inline estimate.
        body = re.split(r"\n[A-Z][^\n]*\.\n", body, maxsplit=1)[0]
    matches = list(re.finditer(r"(-?\d+(?:\.\d+)?)\s*±\s*(\d+(?:\.\d+)?)", body))
    require(len(matches) == sum(len(values) for _, values in expected),
            f"Wrong number of cells in Table {number}")
    start = pos = 0
    for label, values in expected:
        for j, value in enumerate(values):
            found = matches[pos]
            before = body[start:found.start()].split()
            want = ((header if pos == 0 else "") + " " + (label if j == 0 else "")).split()
            require(before == want, f"Table {number}, row {label}, column {j + 1}: label or header")
            require(found.groups() == value, f"Table {number}, row {label}, column {j + 1}: value or SE")
            start = found.end()
            pos += 1
    return 2 * pos


def comparison_rows(records, datasets, methods, account=()):
    names = dict(zip(METHODS, ("Nominal", "Minimax", "Student", "Triple", "Huber", "Endpoints",
                              "Vanilla + hist.", "Vanilla + ONS", "Hist. clip", "Hist. raw",
                              "Static", "ONS", "EB", "CompositeRaw"), strict=True))
    names.update(fixed_sequence="Sequence", fallback="Fallback", holm="Holm", e_holm="e-Holm")
    labels = dict(zip(DATASETS, ("Synthetic", "HCC", "Credit", "ACS"), strict=True))
    result = []
    for ds in datasets:
        for i, name in enumerate(methods):
            row = records[(ds, *account, name)]
            label = (labels[ds] + " " if i == 0 else "") + names[name]
            result.append((label, [cell(row, k) for k in ("error", "W", "recovery", "valid", "paid")]))
    return result


def risk_terms(row, delta):
    # The decomposition CSV uses the reverse sign of the Cert minus Vanilla contrast.
    a, b = -float(row["fewer_fallbacks"]), -float(row["fit_change"])
    for value in (a + b, -float(row["test_gain"]), float(row["cert_W"]) - float(row["vanilla_W"])):
        require(math.isclose(delta, value, rel_tol=0, abs_tol=1e-10), "Risk decomposition")
    return [f"{v:+.5f}" for v in (a, b)]


def check_tables(pages, summaries, paired):
    base = index(summaries / "table1.csv", "dataset", "method")
    family = index(summaries / "table2.csv", "dataset", "account", "method")
    pooled = index(summaries / "matched_pooled.csv", "method", "n", "cap")
    effects = index(paired / "paired_effects.csv", "a", "b", "n", "cap")
    dec = index(paired / "deployment_decomposition.csv", "n", "c")
    require((len(pooled), len(effects), len(dec)) == (36, 24, 6), "Wrong compact summary grid")
    short = ("Minimax", "Naive-E", "ONS-Raw")
    procedures = ("fixed_sequence", "fallback", "holm", "e_holm")
    header = "Set Rule Err. Test W ↓ Gain ↑ Valid Paid"
    longer = index(summaries / "table1_4k.csv", "dataset", "method")
    extended = index(summaries / "table2_4k.csv", "dataset", "account", "method")
    require({d for d, _ in longer} == {d for d, _, _ in extended} == {"credit", "acs"},
            "Wrong public comparison groups")
    main_rows, family_rows = [], []
    for ds in DATASETS:
        for n in ((2000, 4000) if ds in ("credit", "acs") else (2000,)):
            records, queues = (base, family) if n == 2000 else (longer, extended)
            rows = comparison_rows(records, [ds], short)
            ds_name, first = rows[0][0].split(" ", 1)
            label = f"{ds_name} {n:,}"
            rows[0] = label + " " + first, rows[0][1]
            main_rows.extend(rows)
            fields = [cell(queues[ds, "ONS-Raw", rule], field)
                      for rule in procedures for field in ("error", "valid")]
            family_rows.append((label, fields))
    count = check_block(pages[8], 1, "Set n" + header[3:], main_rows)
    count += check_block(pages[8], 2, "Set n Sequence Fallback Holm e-Holm" + " Err. Valid"*4,
                         family_rows)
    for number, sets in [(6, DATASETS[:2]), (7, DATASETS[2:])]:
        count += check_block(pages[14 + number], number, header, comparison_rows(base, sets, METHODS))
    ns, cs = ("2000", "4000", "8000"), ("0.5", "0.95")
    approvals = []
    for prefix, label in [("Vanilla-", "Vanilla "), ("", "Cert-SFS ")]:
        for method, name in [("ONS-Raw", "ONS"), ("EB-Raw", "EB"), ("Naive-E", "Static")]:
            values = [cell(pooled[prefix + method, n, c], "approved", 1) for n in ns for c in cs]
            approvals.append((label + name, values))
            label = ""
    count += check_block(pages[19], 4, "2,000 4,000 8,000 Selection Bet" + " c = .50 c = .95" * 3,
                         approvals)
    deltas, terms = [], []
    for c in cs:
        for n in ns:
            row = effects["ONS-Raw", "Vanilla-ONS-Raw", n, c]
            values = []
            for k, digits in [("approved", 2), ("recovery", 2), ("W", 5), ("labels", 1)]:
                diff = (float(pooled["ONS-Raw", n, c][k + "_mean"])
                        - float(pooled["Vanilla-ONS-Raw", n, c][k + "_mean"]))
                require(math.isclose(diff, float(row[k]), rel_tol=0, abs_tol=1e-9),
                        f"Inconsistent paired {k} for {n}, {c}")
                values.append(cell(row, k, digits, paired=True))
            deltas.append(((c + " " if n == ns[0] else "") + f"{int(n):,}", values))
            parts = risk_terms(dec[n, c], float(row["W"]))
            if c == cs[1] and n != ns[2]:
                terms.extend(parts)
    count += check_block(pages[19], 5, "Cap Budget Approval Gain Test W Labels used", deltas)
    require(re.findall(r"[+-]\d+\.\d{5}\b", pages[20]) == terms, "Printed risk decomposition")
    require(count == 956, "Total printed estimate and SE count")
    hcc = base["hcc", "ONS-Raw"]
    require(tuple(int(hcc[f + "_count"]) for f in ("W", "U", "recovery")) == (192, 192, 191),
            "HCC denominators")
    check_budget_text(pages, pooled, effects, base, longer)
    print(f"{count} estimates and SEs checked by row and column, six risk decompositions reconciled.")


def check_budget_text(pages, pooled, effects, base, longer):
    """Recompute the paired statements quoted in the abstract and main results."""
    report = {i: " ".join(t.replace("-\n", "").split()) for i, t in pages.items()}
    a, b, cap = "ONS-Raw", "Vanilla-ONS-Raw", "0.95"
    low, mid, high = (effects[a, b, n, cap] for n in ("2000", "4000", "8000"))
    for metric in ("approved", "recovery"):
        values = [float(pooled[m, "2000", cap][metric + "_mean"]) for m in (b, a)]
        phrase = f"{values[0]:.1f}% to {values[1]:.1f}%"
        require(phrase in report[6], f"Page 6 {metric}")
        if metric == "approved":
            require(phrase in report[1], "Abstract approval rates")
    savings = -float(mid["labels"])
    risks = [float(pooled[m, "4000", cap]["W_mean"]) for m in (b, a)]
    require(float(low["W"]) < 0 < float(mid["W"]) and savings > 0
            and all(f"{savings:,.0f} labels" in report[i] for i in (1, 6))
            and f"{risks[0]:.4f} to {risks[1]:.4f}" in report[6], "Budget comparison")
    paired_risk = f"{float(mid['W']):.4f} (SE {float(mid['W_se']):.4f})"
    require(paired_risk in report[6], "Paired risk and standard error")
    require(int(low["only_b"]) == 2 and "Vanilla alone on two" in report[6]
            and all(f"{int(r[k])} splits" in report[6] for r, k in
                    [(low, "only_a"), (mid, "both"), (high, "both")]), "Paired decisions")
    require(int(high["both"]) == 576 and all(float(high[k]) == 0 for k in
            ("W", "approved", "recovery", "labels")), "Eight-thousand-label tie")
    for table in (base, longer):
        for ds in ("credit", "acs"):
            for metric in (["valid", "recovery"] if ds == "credit" else ["valid"]):
                value = float(table[ds, a][metric + "_mean"])
                require(f"{value:.1f}%" in report[6], f"Quoted {ds} {metric}")


def check_selection(pages, paired, summaries):
    """Audit split identifiers, quoted diagnostics and paired budget differences."""
    counts = index(paired / "selection_counts.csv", "n")
    public = index(paired / "public_budget.csv", "dataset")
    require(set(public) == {("credit",), ("acs",)} and len(counts) == 3, "Budget roster")
    # The CSV writer may retain whole-valued floating point horizons.
    keys = {float(n): row for (n,), row in counts.items()}
    require(set(keys) == {2000, 4000, 8000}, "Synthetic horizons")
    text = {i: " ".join(t.replace("-\n", "").split()) for i, t in pages.items()}
    require(all(int(r["splits"]) == 576 for r in counts.values())
            and int(keys[8000]["same"]) == 576, "Synthetic proposal identities")
    within = [int(keys[n]["within"]) for n in (2000, 4000, 8000)]
    require(f"from {within[0]} to {within[1]} and then to {within[2]}" in text[18]
            and f"on {keys[4000]['same']} splits" in text[18], "Budget cutoff counts")
    short, long = (index(summaries / name, "dataset", "method")
                   for name in ("table1.csv", "table1_4k.csv"))
    income = public["acs",]
    require(f"{float(income['valid']):.1f} percentage points" in text[6]
            and f"{float(income['recovery']):.1f}-point" in text[6],
            "Income budget differences")
    for (ds,), row in public.items():
        require(int(row["splits"]) == int(row["eligible"]) == 192, "Public denominators")
        for key in ("W", "valid", "recovery"):
            delta = (float(long[ds, "ONS-Raw"][key + "_mean"])
                     - float(short[ds, "ONS-Raw"][key + "_mean"]))
            require(math.isclose(delta, float(row[key]), abs_tol=1e-9), (ds, key))
        require(math.isclose(float(row["decisions"]) + float(row["fits"]),
                             float(row["recovery"]), abs_tol=1e-9), "Public gain components")
    for field in ("recovery", "recovery_se", "decisions", "fits"):
        x, y = (f"{float(public[ds,][field]):.1f}" for ds in ("credit", "acs"))
        if field == "recovery":
            pattern = rf"{re.escape(x)} percentage points on credit .+? {re.escape(y)} on ACS"
        elif field == "recovery_se":
            pattern = rf"paired SE {re.escape(x)}\).+?paired SE {re.escape(y)}\)"
        elif field == "decisions":
            pattern = rf"{re.escape(x)} points on credit and {re.escape(y)} on ACS"
        else:
            pattern = rf"{re.escape(x)} and {re.escape(y)} points"
        require(re.search(pattern, text[21]), f"Printed paired {field}")
    print("Budget cutoffs, proposal identities and public paired effects reconciled.")


def check_boundary(pages, summaries):
    path = summaries / "shift_null.csv"
    if not path.exists():
        raise ValueError("Supply shift_null.csv for the equality audit")
    data = index(path, "noise", "v")
    for noise, label in [("Lognormal", "lognormal"), ("t2.2", "Student")]:
        row = data[noise, "0.1"]
        hits = int(row["null_sum"])
        require(float(row["theta"]) == 0 and int(row["strict_sum"]) == 0
                and int(row["null_count"]) == 4096 and hits == int(row["approved_sum"])
                and f"{hits:,} {label}" in " ".join(pages[7].split()), f"Boundary count for {noise}")
    print("Figure 1: strict violations and null counts at equality reconciled.")


def check_lean(text):
    """Cross-check Table 3 with the declaration index without invoking Lean."""
    with (ROOT / "lean" / "Lean_results.tsv").open(encoding="utf8") as f:
        codes = {(Path(row["module"]).stem, row["declaration"].split(".")[-1])
                 for row in csv.DictReader(f, delimiter="\t")}
    table = " ".join(text.split("\nTable 3. ", 1)[-1].split())
    expected = {
        "Risk": ("population_shift, approval_limit, reversal_interval", "score_cap, family_control"),
        "Safety": ("anytime_ae", "raw_dominance"), "Cover": ("joint_hit",),
        "Revision": ("ons_safe, eb_safe, holm_anytime, eholm_closure, eholm_anytime",),
        "Detection": ("chosen_max, predictable",), "Bridge": ("finite_detection",),
    }
    for module, names in expected.items():
        for group in names:
            require(re.search(rf"\b{module} {group}\b", table), f"Table 3: {module}")
            for name in group.split(", "):
                require((module, name) in codes, f"Missing Lean entry: {module}.{name}")
    print("Table 3: 16 declaration names checked against the Lean index.")


def check_figures(doc, figures, pymupdf):
    """Compare the four drawing streams and embedded font programs in this TeX layout."""
    for p, numbers in [(7, (1, 2, 3)), (8, (4,))]:
        page = doc[p - 1]
        forms = [obj for obj in page.get_xobjects() if obj[2] == 0]
        require(len(forms) == len(numbers), f"Missing or extra figures on page {p}")
        calls = re.findall(rb"/(\w+)\s+Do\b", page.read_contents())
        require(calls == [obj[1].encode("ascii") for obj in forms], f"Figure order on page {p}")
        for n, (xref, _, _, box) in zip(numbers, forms, strict=True):
            with pymupdf.open(figures / f"figure{n}.pdf") as fig:
                require(len(fig) == 1 and tuple(fig[0].rect) == tuple(box), f"Figure {n} bounds")
                require(doc.xref_stream(xref) == fig[0].read_contents(), f"Figure {n} stream mismatch")
                embedded = {f[4]: doc.extract_font(f[0])[-1] for f in page.get_fonts(full=True)
                            if f[-1] == xref}
                separate = {f[4]: fig.extract_font(f[0])[-1] for f in fig[0].get_fonts(full=True)}
                require(embedded and embedded == separate, f"Figure {n} font mismatch")
                widths = [d["width"] for d in fig[0].get_drawings() if d["type"] != "f"]
                require(widths and min(widths) >= .5, f"Figure {n} thin strokes")
    print("All four embedded drawing streams and font programs match the supplied figures.")


def check_source(links, source):
    tex = "\n".join(p.read_text("utf8") for p in source.glob("*.tex"))
    keys = re.findall(r"\\bibitem\[.*?\]\{(.*?)\}", tex)
    cites = [k.strip() for g in re.findall(r"\\cite[pt]\w*(?:\[.*?\])?\{([^}]+)\}", tex)
             for k in g.split(",")]
    linked = {link["nameddest"][5:] for link in links if link.get("nameddest", "").startswith("cite.")}
    require(len(keys) == len(set(keys)) == 36 and set(cites) == set(keys) == linked, "Citations")
    print(f"{len(cites)} citations, {len(keys)} distinct bibliography entries, all linked.")
    log = (source / "main.log").read_text("utf8", errors="replace")
    issue = re.search(r"Overfull|Missing character:|undefined (?:references|citations)|"
                      r"(?:Citation|Reference).*undefined|multiply defined|^! ", log, re.I | re.M)
    require(log.strip() and not issue, "Empty compilation log or compilation problems")
    print("No overfull boxes, missing glyphs, or unresolved citations or references in the log.")


def check(path, summaries, paired, figures, source=None):
    import pymupdf

    print("SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    with pymupdf.open(path) as doc:
        require(len(doc) == 21 and doc.metadata["author"] == "Anonymous Authors", "Edition")
        pages = {}
        fonts = set()
        links = []
        for i, p in enumerate(doc, 1):
            require(p.rect == pymupdf.Rect(0, 0, 612, 792), (i, p.rect))
            pages[i] = unicodedata.normalize("NFKC", p.get_text()).replace("−", "-")
            require("??" not in pages[i] and "\ufffd" not in pages[i], (i, "unknown text"))
            require(pages[i].strip().splitlines()[-1] == str(i), (i, "folio"))
            labels = [s["text"] for b in p.get_text("dict", flags=0)["blocks"]
                      for line in b["lines"] for s in line["spans"]
                      if s["bbox"][0] < 40 and re.fullmatch(r"\d{3,4}", s["text"])]
            require(labels == [f"{k:03d}" for k in range(55*(i-1), 55*i)], (i, labels))
            fonts.update(f[0] for f in p.get_fonts())
            links.extend(p.get_links())
        require("Impact Statement" in pages[9] and "AI Disclosure Statement" in pages[9]
                and "References" in pages[9] and "A. Proof of Proposition 1" in pages[11],
                "Main text or appendix moved")
        for n, p in enumerate([8, 8, 16, 19, 19, 20, 21], 1):
            require(f"Table {n}." in pages[p], ("Table", n))
        for n, p in enumerate([7, 7, 7, 8], 1):
            require(f"Figure {n}." in pages[p], ("Figure", n))
        for ref in fonts:
            name, _, kind, data = doc.extract_font(ref)
            require(kind == "Type1" and data, (ref, name, kind))
        print(f"21 Letter pages, 8 main pages, lines 000-1154, {len(fonts)} embedded Type 1 fonts.")
        internal = [link for link in links if "uri" not in link]
        for link in internal:
            require(0 <= link.get("page", -1) < len(doc), link)
            if link.get("nameddest", "").startswith("cite."):
                require(link["page"] + 1 in (9, 10), link)
        urls = {link["uri"] for link in links if "uri" in link}
        require(len(urls) == 37 and all(u.startswith("https://") for u in urls), "External links")
        require(len(internal) == 133, "Internal link count for this edition")
        print(f"{len(internal)} resolved internal links, {len(urls)} distinct HTTPS URLs (offline).")
        destinations = {link.get("nameddest", "") for link in internal}
        require(len([key for key in destinations if key.startswith("cite.")]) == 36,
                "Expected 36 distinct linked references")
        if source is not None:
            check_source(links, source)
        else:
            print("No source directory supplied. TeX and log checks skipped.")
        check_lean(pages[16])
        check_tables(pages, summaries, paired)
        check_selection(pages, paired, summaries)
        check_boundary(pages, summaries)
        check_figures(doc, figures, pymupdf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True, help="Local, compiled 21-page PDF")
    parser.add_argument("--summaries", type=Path, required=True, help="Existing Stage II CSV directory")
    parser.add_argument("--paired", type=Path, help="Compact paired_tables.py export (default: summaries)")
    parser.add_argument("--figures", type=Path, help="Four vector figures (default: next to PDF)")
    parser.add_argument("--source", type=Path, help="Local TeX directory with main.log, for additional checks")
    args = parser.parse_args()
    check(args.pdf, args.summaries, args.paired or args.summaries,
          args.figures or args.pdf.parent, args.source)


if __name__ == "__main__":
    main()
