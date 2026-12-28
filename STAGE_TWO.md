# Stage II reproduction

The benchmark selects ridge supports and penalties, verifies a frozen queue on fresh observations, and evaluates the deployed model or incumbent. The primary score is the candidate loss minus 1.01 times the incumbent loss at the same inverse cost.

## Paper exhibits from saved records

Use [paper_report.py](scripts/paper_report.py) for the figures and paired tables of the 21-page edition. This path reads a completed run. It never calls a benchmark worker, refits a model, resamples observations or fetches study data. The repository supplies the reporting code. The original split records, manuscript PDF and manuscript sources remain outside Git.

Install the repository requirements and put Tectonic on PATH. The optional PDF check also needs PyMuPDF. The reference check used Python 3.14.6, the [pinned dependencies](constraints-stage2.txt), Tectonic 0.17.0 and PyMuPDF 2.0. For offline plotting add `--cached` once the required TeX packages are cached.

### One command

Point `--run` at the saved directory containing `receipt.json`, `protocol.json` and the CSVs listed in the receipt. Use a new destination outside the input and manuscript folders. The output contains `summaries/`, `paired/` and `figures/`. The command checks recorded hashes and comparison grids before preparing the exhibits.

```bash
python -m pip install -r requirements.txt
python -B -X utf8 scripts/paper_report.py --run ../saved-run --out ../paper-report
```

For a full local comparison, choose the following variant instead. Omit `--source` if you have only the compiled PDF. The checker opens the supplied files locally and checks the format of external links offline. No manuscript is copied into the output. A failed check leaves the requested output directory uncreated.

```bash
python -m pip install PyMuPDF
python -B -X utf8 scripts/paper_report.py --run ../saved-run --out ../checked-report --pdf ../private/main.pdf --source ../private --cached
```

Exact agreement requires the original v2 records, including the original timing observations. A different run can produce different values. A different TeX engine or font package may also change the PDF drawing streams. The newer benchmark code has separate verification coverage. This workflow measures no effects of subsequent changes to the algorithms.

### Individual steps

Use fresh sibling directories for the three exports. The broader assessment in `summaries/paired_effects.csv` is kept separate from the compact four-contrast analysis in `paired/paired_effects.csv`.

```bash
python -B -X utf8 scripts/summarize_stage2.py --run ../saved-run --out ../summary
python -B -X utf8 scripts/paired_tables.py --run ../saved-run --summaries ../summary --out ../pairs
python -B -X utf8 scripts/plot_figures.py --summaries ../summary --trials ../saved-run/trials.csv --out ../figures --cached
python -B -X utf8 scripts/check_paper.py --pdf ../private/main.pdf --summaries ../summary --paired ../pairs --figures ../figures
```

- [Vector figures](scripts/plot_figures.py) use the edition's default grids. Figure 1(d) plots strict violations. The checker compares the equality counts with `shift_null.csv` when present. Figure 2 uses each default cap. Figure 3 uses both proposals on the same HCC splits for the score bound, then the eligible recovery denominators for the gain plot. This requires the split file. With summary files alone use `--figures 1 2 4`. Figure 4 distinguishes 18 settings at 2,000 labels from three at 4,000.
- [Matched analysis](scripts/paired_tables.py) pairs by dataset, dimension, noise, replicate, horizon and cap. The compact output uses four contrasts, two caps and three horizons, each over three equally weighted strata of 192 splits. Standard errors use differences within each split before combining stratum variances. The numeric table fragments in `paired/caps.tex` contain the cells of Tables 4 and 5. The four contrasts cover ONS and Static under the two selectors, plus ONS and EB against Static under Cert-SFS.
- Table 5 uses Cert-SFS minus Vanilla. The six rows of `deployment_decomposition.csv` retain the archived opposite sign for the gain columns. The checker reverses both components for the printed decomposition. The calculation relies on fixed proposals within a split. Where Vanilla alone passes, the Cert-SFS risk must be observed from another approval on the same split. The script stops if that risk cannot be recovered.
- Without `--run`, the paired script requires all three saved files `matched_pooled.csv`, `paired_effects.csv` and `deployment_decomposition.csv`. This mode validates summary identities and renders tables. Independent recomputation of paired standard errors requires split records.
- [Local paper checks](scripts/check_paper.py) target this specific pagination and terminology. They check the 960 printed values including standard errors in Tables 1, 2 and 4–7, the module and declaration names in Table 3, selected budget comparisons, the risk decomposition, and all four embedded figure streams and fonts. They also check page size, numbering, embedded font type, link targets and citation counts. Supplying `--source` adds checks of local TeX citation keys and `main.log`. The Lean index check does not invoke the proof kernel. Review the page and table mappings if the paper is reflowed.

To check the reporting logic without any private files or TeX installation, run the deterministic fixtures with the standard dependencies.

```bash
python -B -X utf8 -m pytest -q tests/test_paper_plots.py tests/test_paired_tables.py tests/test_check_paper.py
```

## Run all four benchmarks

Use Python 3.11 or later with the dependencies below. From the repository root choose separate external paths for inputs, a **new** run and a **new or empty** report folder. Reserve the sibling `<run>-cache` for temporary files. The downloader verifies the pinned raw bytes, prepares arrays in temporary storage and compares existing arrays and metadata before reuse. Incomplete or conflicting inputs stop the run. Keep previous runs and their subdirectories separate.

```bash
python -m pip install -r requirements.txt
python -B -X utf8 scripts/verify.py
python -B -X utf8 scripts/run_benchmark.py --data /data/sfs --run /runs/sfs-replica --out /reports/sfs --workers 8 --seed 26122702 --calibration-seed 730519 --splits 400 800 1400 2000 2800
```

For the direct dependency versions used for verification on Python 3.14.6, use `python -m pip install -r requirements.txt -c constraints-stage2.txt` in a fresh environment. The [constraints](constraints-stage2.txt) record package versions. System libraries, BLAS, hardware and timing can vary.

The [driver](scripts/run_benchmark.py) takes the following options. The earlier `scripts/reproduce_stage2.py` spelling is an alias. The [worker script](scripts/run_benchmarks.py) accepts prepared inputs and performs the benchmark step alone.

| Option | Meaning |
|---|---|
| `--data` | Directory for verified source files under `raw/`, prepared arrays and JSON descriptions |
| `--run` | New directory for the locked protocol, per-split records and receipt |
| `--out` | Separate export directory for summary CSVs, LaTeX tables and vector PDFs |
| `--workers` | Number of worker processes, default 8 |
| `--seed` | Seed for the synthetic and public splits, default 26122702. Scaling uses the next integer. |
| `--calibration-seed` | Independent seed for calibration, default 730519. Data preparation retains seed 710239. |
| `--splits` | Strictly increasing validation counts from 1 through 3998. The allocation study assigns the rest of 4000 to verification, including the paid pilot. The main comparison uses separate fixed sizes. |

Add `--offline` with an existing raw cache. The scripts check the upstream hashes in [download_data.py](scripts/download_data.py). A new run records the inputs, seed, grids, software versions and source hashes before fitting. The receipt records counts and SHA-256 digests. The output directory receives aggregate CSVs, LaTeX tables, four vector figures and the introduction preview. Rebuild those alone from a completed run with the following commands.

```bash
python -B scripts/summarize_stage2.py --run /runs/sfs-replica --out /reports/sfs
python -B scripts/plot_stage2.py --run /runs/sfs-replica --out /reports/sfs
```

Alternatively, open the [analysis notebook](notebooks/Stage_II.ipynb) in Jupyter with the same Python environment. Set `SFS_STAGE2_RUN` to a completed run and `SFS_STAGE2_OUT` to a nonexistent export directory. It regenerates the four figures, a preview, tables and paired summaries without fitting. The notebook needs an existing local run. Original split files and upstream data are outside this repository.

## Version history and interpretation

The [frozen v2 source tree](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/tree/ae4d984c363eb084225f33df60d86e4ad7102883) preserves the implementation used for the original runs. In a separate checkout of that revision use its `scripts/reproduce_stage2.py` with the four path and worker arguments. It has fixed seeds and allocations.

The current code has deterministic tests and a reporting replay on existing v2 records. The impact of the new settlement and expanded controls on study outcomes remains unmeasured. Runtime measurements from v2 refer to its original implementation.

In split rows, `queue` now records the queue used for that allocation. Use `split_queue` when reading v2 split rows. Empty selected queues count as fallback with zero labels in the matched analysis. The shift panel reports strict violations only. At equality a decision can count as approval while contributing zero to that panel. The main test includes equality in its null.

## Decision audit

The [proof guide](lean/README.md#stage-ii-code-and-proofs) links the numerical and family decisions to Lean statements. The [cross-module proofs](lean/ReplayBridge.lean) include the scope of exact recovery, Fallback at the first nonempty look and the finite-budget bound for a covered witness. Inconsistent screen bounds trigger errors. A complete replay checks both the mathematics and fixed arithmetic examples regenerated from this revision.

For each closed cell C and cost G in C the relevant process is indexed by **both** G and C. At a shared endpoint different cells may use different past feedback. For a fixed witness cost, designate its first containing cell in the locked order. Its lower capital remains below the wealth of that same cost and cell. Ordinary approvals require the minimum of the within-cell peaks to pass. Closed e-Holm uses the minimum of simultaneous current capitals per candidate. Its intersection tests use the mean of those values at a common look.

The [replay](src/strategic_rc/stream_batch.py) accepts binary64 observations and normalized intervals. Use rational accounts for exact non-binary inputs. It keeps extreme squares separate from the residual sum. Constant segment scores and numerically ill-conditioned rows use rational score arithmetic before rounding outwards. ONS and EB commit floating-point bets from past information. Naive-E uses the exact locked rate from `direct_plan` subject to the selected cap.

Two directed passes bracket the conservative statistic. A straddled benchmark threshold requests a prefix recheck using the original intervals and actions. ONS, EB and static products use rational arithmetic. Historical and composite paths use certified rational lower bounds at the design precision. A discrepancy between possible and certified family decisions also triggers a recheck, including transferred Fallback thresholds. Upper screens and numerical tolerances never authorize a rejection. Outward score rounding, conservative cost cells and finite precision may still postpone passage relative to an ideal exact-cost process.

For an audit, call `CoverAccount.replay(plan, cells, proxy_sd=sd, trace=records.append)` with an empty list named `records`. Each record identifies the cell and modes, score endpoints, committed actions or stake intervals, lower wealth before and after rechecking, upper screens, peaks and a Boolean `refined` mask. Trace collection is off by default. See [first passage](tests/test_stream_batch.py), [boundary and underflow](tests/test_replay_decisions.py), [score precision](tests/test_score_cover_precision.py), [traces](tests/test_replay_trace.py) and [family and driver tests](tests/test_benchmark_drivers.py).

## Interpreting comparisons

| Records | Comparison and scope |
|---|---|
| Native main and power | Original Naive-E starts at the first pair and retunes its fixed stake for each budget. Its cap is 0.95. The adaptive cap is 0.50. These contrasts include the cap difference. |
| Matched | Both selectors and three accounts at each common cap, for 2,000, 4,000 and 8,000 pairs in three synthetic strata. This exploratory subset is also available in v2. |
| New `fair.csv` | Both selectors × six accounts × caps 0.50 and 0.95 on each main split. The three extended strata also have the full grid at all six deadlines. Historical accounts retain the paid pilot. A shared cap does not impose a shared waiting period. |
| New reference diagnostics | A validation-gated minimax fit falls back if even the minimum validation worst risk fails the strict tolerance. Synthetic population oracles minimize risk at the declared end cost and worst risk separately over the trained pool plus incumbent. These offline references never set a decision. Public rows have no population oracle. |

The [summary](scripts/summarize_stage2.py) checks the complete comparator grid, overlap of native and common-cap decisions, labels and fallback risk. New records include ordered stream and model fingerprints, queue membership, null indices and every rejected index. v2 permits only checks on fields it recorded. The family stops at the first nonempty rejection set, chooses its least validation-risk member and counts an error if **any** rejection is unsafe.

Use `paired_effects.csv` and `paired_effects_by_stratum.csv` for A minus B contrasts. Approval and recovery use percentage points. Positive W differences mean higher loss. Each paired estimate uses both outcomes on the same split before taking means and standard errors. Synthetic strata have equal weight. Missing recovery denominators retain their own counts. Compare the same strata across budgets, since the main 2,000-pair population is broader. `shift_null.csv` gives strict and inclusive error counts separately. Uncertainty estimates are descriptive and the matched splits are reused.

The [population calculators](src/strategic_rc/power.py) separate sufficient historical detection conditions from a constraint on achievable power. For a fixed witness with conditional mean gain Δ ≥ 0, upper score bound U, predictable normalized stakes bounded by c and m mandatory zero bets, dividing the raw wealth after k active steps by (1 + cΔ/U)^k gives a nonnegative supermartingale. Clipping can only lower same-bet wealth. Hence `betting_power_ceiling` bounds passage by min(1, α(1 + cΔ/U)^(n−m)). A mixture uses only the waiting period shared by all components. Validation estimates cannot establish this population bound. With exogenous cost coverage at least 1−η and conditional error at most α on coverage, `covered_cost_error` returns η + (1−η)α. The benchmark does not estimate a cost confidence set.

## Design

- [LockedClip](src/strategic_rc/preprocessing.py) fixes the input map before verification. Changes of reported features occur in transformed coordinates. Clipping the final strategic action changes the model.
- [certifiable_candidates](src/strategic_rc/selection.py) applies a prediction-change constraint to the directly solved ridge grid. A Schur pilot orders the supports. The main search solves all 28 grid points directly. The scaling study separately times single-column deletions. At each radius the selector keeps the least worst-risk feasible proposal with positive validation gap. The estimated budget uses validation RMS and the single-cost, order-two sufficient bound as a ranking proxy. It gives no population power certificate.
- [CoverAccount](src/strategic_rc/cover.py) supplies both rational reference accounts and a [prefix-causal benchmark replay](src/strategic_rc/stream_batch.py). Binary64 interval endpoints round outwards. A segment cell uses a rectangle enclosing both shifts. The projected online Newton and empirical Bernstein updates use the previous cell upper scores. Current capital enters e-Holm. Other procedures use the minimum of within-cell peaks. The offline replay reads all data for comparison and reports the first qualifying prefix as the deployment cost.
- [run_benchmarks.py](scripts/run_benchmarks.py) runs 192 repetitions per setting. Six noise laws and three dimensions give 3,456 synthetic splits. The other 576 splits use [semi-synthetic CMS-HCC](https://github.com/jivatneet/strategic-feature-selection), [Taiwan credit default](https://doi.org/10.24432/C55S3H), and [Oregon and Washington ACS](https://www.census.gov/programs-surveys/acs/microdata/documentation.2018.html) with [Folktables cohort criteria](https://github.com/socialfoundations/folktables/blob/main/folktables/acs.py). A distinct original feature vector is the sampling unit. A projection may repeat. Cost assumptions are hypothetical.
- [calibration.py](scripts/calibration.py) separately fits unsafe proposals in two controlled studies with 4,096 repetitions per noise law. The location study uses a known second moment. The shift grid reports strict violations. The main comparison counts the null boundary as unsafe. The main uncontrolled location heuristics operate on cross terms. Only the second controlled study makes the reference cost dependent.
- `trials.csv` contains primary deployment, family, power, budget split, resolution and state diagnostics. `paired.csv` contains explicitly exploratory common-cap and 4,000-label comparisons using the same extended splits. The original static cap is 0.95 versus 0.5 for the adaptive accounts. `calibration.csv`, `scaling.csv` and `speed.csv` contain separate controls. Execution times depend on hardware, cache and load.

In simulation the family error indicator uses the analytic population contrast. For public data it uses a noisy test-set proxy and split SEs conditional on the file. Worst MSE and recovery use held-out labels. Recovery divides the improvement by the best improvement among the same fits and incumbent, excluding denominators at or below 1e-10. Negative values are retained. The main tables include all splits for error, risk, approval and prefix use. The Lean index describes the formal scope. The new search and numerical replay have Python tests.

Compare selectors at fixed stakes and compare betting rules at fixed selection and a common cap. A higher approval rate can coexist with worse deployed risk at a long deadline. The main segment has an immutable reference, so endpoint safety suffices there. The separate calibration problem varies the reference to expose an unsafe interior cost. The public cost models use hypothetical shifts in reported coordinates, including separately reported ratios. The credit response is default and the modeled agent raises the score. Interpreting this as a borrower seeking approval would require a different behavioral justification.
