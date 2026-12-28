"""Rebuild the Stage II paper exhibits from saved records, optionally checking a local PDF."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import check_paper, paired_tables, plot_figures, summarize_stage2
else:
    import check_paper
    import paired_tables
    import plot_figures
    import summarize_stage2


def build(run, out, pdf=None, source=None, cached=False):
    """Write a fresh directory only after all requested checks succeed."""
    if source is not None and pdf is None:
        raise ValueError("--source requires --pdf")
    if pdf is not None and not pdf.is_file():
        raise ValueError("missing local PDF")
    if source is not None and not source.is_dir():
        raise ValueError("missing local source directory")
    if not (run / "receipt.json").is_file():
        raise ValueError("pass an existing Stage II record directory with receipt.json")
    inputs = [run, *([source] if source else []), *([pdf.parent] if pdf else [])]
    dest = out.resolve()
    if (out.exists() or out.is_symlink() or any(dest.is_relative_to(p.resolve()) for p in inputs)
            or any((parent / name).exists() for parent in dest.parents
                   for name in ("receipt.json", "protocol.json", "trials.csv", "paired.csv"))):
        raise ValueError("choose a new output directory outside the input and manuscript directories")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        report = Path(scratch) / "report"
        summaries, pairs, figs = (report / name for name in ("summaries", "paired", "figures"))
        summarize_stage2.build(run, summaries)
        paired_tables.build(summaries, pairs, run)
        plot_figures.draw(summaries, figs, run / "trials.csv", cached=cached)
        if pdf is not None:
            check_paper.check(pdf, summaries, pairs, figs, source)
        else:
            print("No manuscript supplied. Only exhibits were rebuilt.")
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        report.rename(out)
    print("Saved summaries, paired statistics and figures in", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Existing Stage II split files and receipt")
    parser.add_argument("--out", required=True, type=Path, help="Fresh directory outside inputs")
    parser.add_argument("--pdf", type=Path, help="Read-only local 21-page PDF")
    parser.add_argument("--source", type=Path, help="Optional local TeX directory including main.log")
    parser.add_argument("--cached", action="store_true", help="Use only cached Tectonic resources")
    args = parser.parse_args()
    build(args.run, args.out, args.pdf, args.source, args.cached)
