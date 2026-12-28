# Stage II.1 reproduction

The benchmark selects ridge supports and penalties, verifies a frozen queue on fresh observations, and evaluates the deployed model or incumbent. The primary score is the candidate loss minus 1.01 times the incumbent loss at the same inverse cost.

## Paper exhibits from saved records

Use [paper_report.py](scripts/paper_report.py) for the figures and paired tables of the 21-page edition. This path reads a completed run. It never calls a benchmark worker, refits a model, resamples observations or fetches study data. The repository supplies the reporting code. The original split records, manuscript PDF and manuscript sources remain outside Git.

Install the repository requirements and put Tectonic on PATH. The optional PDF check also needs PyMuPDF. The reference check used Python 3.14.6, the [pinned dependencies](constraints-stage2.txt), Tectonic 0.17.0 and PyMuPDF 2.0. For offline plotting add `--cached` once the required TeX packages are cached.

### One command

Point `--run` at the saved directory containing `receipt.json`, `protocol.json` and the CSVs listed in the receipt. Use a new destination outside the input and manuscript folders. The output contains `summaries/`, `paired/`, `tables/` and `figures/`. The command checks recorded hashes and comparison grids before preparing the exhibits.

```bash
python -m pip install -r requirements.txt
python -B -X utf8 scripts/paper_report.py --run ../saved-run --out ../paper-report
```

For a full local comparison, include the archived interval traces from the post hoc review. Omit `--source` if you have only the compiled PDF. The checker opens the supplied files locally and checks the format of external links offline. No manuscript is copied into the output. A failed check leaves the requested output directory uncreated.

```bash
python -m pip install PyMuPDF
python -B -X utf8 scripts/paper_report.py --run ../saved-run --out ../checked-report --pdf ../private/main.pdf --source ../private --paths ../audit/prefixes.csv --cached
```

Use the run that supplied the paper when checking exact values. Timings change with machine load. The TeX engine and fonts affect PDF drawing streams.

### What the revised report measures

The frozen exporter and its notebook retain their original definitions for reproducing historical records. Use `paper_report.py` for this edition. It verifies the original summaries and matched marginal statistics before applying the [reporting corrections](scripts/paper_statistics.py) in a new output directory. The low-level paired script expects the original exporter’s CSVs. To check an existing corrected report directly, run

```bash
python -B -X utf8 scripts/check_paper.py --pdf ../private/main.pdf --source ../private --summaries ../checked-report/summaries --paired ../checked-report/paired --figures ../checked-report/figures
```

- Tables 1, 6 and 7 show unsafe approvals over all splits. `total_count` retains the original denominator, `error_count` counts events and `error_mean` is their ratio. Synthetic absolute test MSE has infinite variance under the Student laws with 2.2 and 3 degrees of freedom and the Pareto law with shape 2.5. Affected absolute-risk SEs are blank. The main summaries include empirical quartiles, mean population risk, median recovery and its effective denominator. Paired risk differences cancel the common squared response on the same test split. Their reported SEs describe observed dispersion.
- Table 2 counts each locked queue once per procedure. `exposed_count` counts queues with at least one unsafe proposal. `null_count` counts such proposals and `head_count` counts unsafe first proposals. The family error numerator counts queues with any unsafe rejection, even if a safe proposal was deployed. The unconditional denominator is all queues. `conditional_error` is a separate descriptive fraction among exposed queues and is blank when no queue is exposed. On fixed files all safety labels are holdout proxies.
- Endpoint ONS uses the same proposal, cap and ordered records. With an immutable incumbent on the main segment the contrast is convex in the cost parameter. Both endpoints must pass. The example in Figure 1(c) changes the incumbent with cost.
- [Paired diagnostics](scripts/paper_diagnostics.py) separate changing the proposed fit from changing the betting rule. The 4,000-label breakdown joins validation-only diagnostics from the same fit at 8,000 after matching its fingerprint, risk and scale. It uses only 4,000-label decisions and marks the breakdown unavailable if identities differ. The optional `--paths` input is an additional local CSV from a prior replay. It records one interval per discordant split at the winning account’s first crossing on the losing account’s weakest interval. Without that file the checker explicitly skips the log-wealth decomposition. The original trial CSV has decisions and prefix lengths but no per-step bets.

- [Vector figures](scripts/plot_figures.py) use the default grids. Figure 1(d) reports strict violations. The checker reconciles equality separately against `shift_null.csv`. Figure 2 compares six betting rules at cap 0.95. Figure 3 uses `selection_pairs.csv` for the paired bound and gain panels. Figure 4 distinguishes all 18 synthetic settings from the three extended settings.
- [Matched analysis](scripts/paired_tables.py) pairs by dataset, dimension, noise, replicate, horizon and cap. The compact output uses four contrasts, two caps and three horizons, each over three equally weighted strata of 192 splits. Standard errors use differences within each split before combining stratum variances. The [table renderer](scripts/paper_tables.py) writes the six numerical tables in `tables/`. Table 3 lists proof declarations. The four contrasts cover ONS and Static under the two selectors, plus ONS and EB against Static under Cert-SFS.
- Table 5 uses Cert-SFS minus Vanilla. The gain columns in `deployment_decomposition.csv` use the opposite sign. The checker reverses both components for the printed decomposition. The split records store `candidate_W` for each proposed fit before fallback. An approval at a different deadline may concern a different model.
- `paired/public_budget.csv` compares the 4,000- and 2,000-label ONS deployments on the same public splits. Recovery is decomposed into changed approvals valued at the longer-budget fit and changed fits on the shorter-budget approvals. `paired/selection_counts.csv` compares the proposal identifiers and counts the fits meeting the budget cutoff in the three extended synthetic strata.
- Without `--run`, the paired script requires all three saved files `matched_pooled.csv`, `paired_effects.csv` and `deployment_decomposition.csv`. This mode validates summary identities and renders tables. Independent recomputation of paired standard errors requires split records.
- [Local paper checks](scripts/check_paper.py) target this specific pagination and terminology. They check the 992 printed numbers including event counts, denominators and empirical standard errors in Tables 1, 2 and 4–7, the module and declaration names in Table 3, selected budget comparisons, the risk decomposition, and all four embedded figure streams and fonts. They also check page size, numbering, embedded font type, link targets and citation counts. Supplying `--source` adds checks of local TeX citation keys and `main.log`. The combined `paper_report.py --pdf` command also matches the program hashes in the run protocol to the checkout. With `--source`, it compares each regenerated numerical table with its TeX input. The Lean index check does not invoke the proof kernel. Review the page and table mappings if the paper is reflowed.

To check the reporting logic without any private files or TeX installation, run the deterministic fixtures with the standard dependencies.

```bash
python -B -X utf8 -m pytest -q tests/test_paper_plots.py tests/test_paired_tables.py tests/test_check_paper.py tests/test_paper_tables.py tests/test_paper_statistics.py tests/test_paper_diagnostics.py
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

## Protocol and record identity

Use one checkout for the benchmark, Lean replay and exhibit generation. The protocol pins the inputs, model code, numerical replay, aggregation code, dependencies and seeds. The receipt binds that protocol to the records. Use a new input folder for this edition because the credit target is now next-month non-default. An existing `raw/` cache can be copied into this folder.

Each split uses 512 training and 512 validation rows. The main deadline is 2,000 labels. Credit and ACS have a second deadline of 4,000 on the same ordered stream, with a common test set after the longer prefix. The summary exports include `table1_4k.csv` and `table2_4k.csv`. The allocation study rebuilds its queue when validation size changes.

An empty queue costs zero verification labels and leaves the incumbent in place. The shift panel counts strict violations. An approval at equality is a null rejection under the main test.

## Decision audit

The [proof guide](lean/README.md#stage-ii-code-and-proofs) links the numerical and family decisions to Lean statements. The [cross-module proofs](lean/ReplayBridge.lean) include the scope of exact recovery, Fallback at the first nonempty look and the finite-budget bound for a covered witness. Inconsistent screen bounds trigger errors. A complete replay checks both the mathematics and fixed arithmetic examples regenerated from this revision.

For each closed cell C and cost G in C the relevant process is indexed by **both** G and C. At a shared endpoint different cells may use different past feedback. For a fixed witness cost, designate its first containing cell in the locked order. Its lower capital remains below the wealth of that same cost and cell. Ordinary approvals require the minimum of the within-cell peaks to pass. Closed e-Holm uses the minimum of simultaneous current capitals per candidate. Its intersection tests use the mean of those values at a common look.

The [replay](src/strategic_rc/stream_batch.py) accepts binary64 observations and normalized intervals. Constant segment scores and ill-conditioned rows use rational score arithmetic before rounding outwards. Static, ONS and EB settle the first factor at the same rational rate. The ONS and EB updates use binary64 states thereafter. Their initial norms are `max(4 * proxy_sd / (1 - a0), 1e-6)` and `proxy_sd`, respectively. The validation scale is the maximum score SD divided by the score bound, floored at 1e-12. A disputed family decision reuses the same scale and horizon.

Two directed passes bracket the conservative statistic. A straddled benchmark threshold requests a prefix recheck using the original intervals and actions. ONS, EB and static products use rational arithmetic. Historical and composite paths use certified rational lower bounds at the design precision. A discrepancy between possible and certified family decisions also triggers a recheck, including transferred Fallback thresholds. Upper screens and numerical tolerances never authorize a rejection. Outward score rounding, conservative cost cells and finite precision may still postpone passage relative to an ideal exact-cost process.

For an audit, call `CoverAccount.replay(plan, cells, proxy_sd=sd, trace=records.append)` with an empty list named `records`. Each record identifies the cell and modes, score endpoints, committed actions or stake intervals, lower wealth before and after rechecking, upper screens, peaks and a Boolean `refined` mask. Trace collection is off by default. See [first passage](tests/test_stream_batch.py), [boundary and underflow](tests/test_replay_decisions.py), [score precision](tests/test_score_cover_precision.py), [traces](tests/test_replay_trace.py) and [family and driver tests](tests/test_benchmark_drivers.py).

## Interpreting comparisons

| Records | Comparison and scope |
|---|---|
| Main, power, family, split and resolution | All six accounts use cap 0.95. The historical pair waits through a paid half-stream. All selectors see the same labels within a comparison. |
| Matched | Both selectors and three accounts at caps 0.50 and 0.95 for 2,000, 4,000 and 8,000 labels in three synthetic strata. Each cap comparison fixes the proposal and its validation scale within that deadline. |
| `fair.csv` | Both selectors × six accounts × two caps on every primary split and deadline. The three extended strata include all six deadlines. |
| New reference diagnostics | A validation-gated minimax fit falls back if even the minimum validation worst risk fails the strict tolerance. Synthetic population oracles minimize risk at the declared end cost and worst risk separately over the trained pool plus incumbent. These offline references never set a decision. Public rows have no population oracle. |

The [summary](scripts/summarize_stage2.py) checks the complete comparator grid, overlap of native and common-cap decisions, labels and fallback risk. Records include ordered stream and model fingerprints, queue membership, null indices and every rejected index. The family stops at the first nonempty rejection set, chooses its least validation-risk member and counts an error if **any** rejection is unsafe.

Use `paired_effects.csv` and `paired_effects_by_stratum.csv` for A minus B contrasts. Approval and recovery use percentage points. Positive W differences mean higher loss. Each paired estimate uses both outcomes on the same split before taking means and standard errors. Synthetic strata have equal weight. Missing recovery denominators retain their own counts. Compare the same strata across budgets, since the main 2,000-pair population is broader. `shift_null.csv` gives strict and inclusive error counts separately. Uncertainty estimates are descriptive and the matched splits are reused.

The [population calculators](src/strategic_rc/power.py) separate sufficient historical detection conditions from a constraint on achievable power. For a fixed witness with conditional mean gain Δ ≥ 0, upper score bound U, predictable normalized stakes bounded by c and m mandatory zero bets, dividing the raw wealth after k active steps by (1 + cΔ/U)^k gives a nonnegative supermartingale. Clipping can only lower same-bet wealth. Hence `betting_power_ceiling` bounds passage by min(1, α(1 + cΔ/U)^(n−m)). A mixture uses only the waiting period shared by all components. This limits crossing probability. Expected wealth below the threshold does not imply zero crossings. Validation statistics alone cannot establish this population bound. With exogenous cost coverage at least 1−η and conditional error at most α on coverage, `covered_cost_error` returns η + (1−η)α. The benchmark does not estimate a cost confidence set.

## Design

- [LockedClip](src/strategic_rc/preprocessing.py) expands both ends of each transformed training range by 5% of its width and clips all public splits to that box. The synthetic box is known. Agents move in transformed coordinates after preprocessing.
- [certifiable_candidates](src/strategic_rc/selection.py) ranks winners from 255 nonempty subsets of eight optional features and seven penalties. Reference terms remain in every fit. For each radius retain the minimum validation worst-risk fit with a positive validation gap. Set `n_eff = log(1/(alpha*beta)) * max(U/(c*gap), 2*(score_rms/gap)**2)`. For budget `n`, sort entries with `n_eff <= 0.85*n` by risk, `n_eff` and radius, then the rest by `n_eff`, risk and radius. `n_req` records the historical sufficient-budget formula for comparison. Only the fresh verification test can authorize deployment. The separate scaling study times Schur screening.
- [CoverAccount](src/strategic_rc/cover.py) supplies both rational reference accounts and a [prefix-causal benchmark replay](src/strategic_rc/stream_batch.py). Binary64 interval endpoints round outwards. A segment cell uses a rectangle enclosing both shifts. The projected online Newton and empirical Bernstein updates use the previous cell upper scores. Current capital enters e-Holm. Other procedures use the minimum of within-cell peaks. The offline replay reads all data for comparison and reports the first qualifying prefix as the deployment cost.
- [run_benchmarks.py](scripts/run_benchmarks.py) runs 192 repetitions per setting. Six noise laws and three dimensions give 3,456 synthetic splits. The other 576 splits use [semi-synthetic CMS-HCC](https://github.com/jivatneet/strategic-feature-selection), [Taiwan credit default](https://doi.org/10.24432/C55S3H), and [Oregon and Washington ACS](https://www.census.gov/programs-surveys/acs/microdata/documentation.2018.html) with [Folktables cohort criteria](https://github.com/socialfoundations/folktables/blob/main/folktables/acs.py). A distinct original feature vector is the sampling unit. A projection may repeat. Cost assumptions are hypothetical.
- [calibration.py](scripts/calibration.py) separately fits unsafe proposals in two controlled studies with 4,096 repetitions per noise law. The location study uses a known second moment. The shift grid reports strict violations. The main comparison counts the null boundary as unsafe. The main uncontrolled location heuristics operate on cross terms. Only the second controlled study makes the reference cost dependent.
- `trials.csv` contains deployment, family, power, budget split, resolution and state diagnostics. `paired.csv` contains the matched cap and 4,000-label partition studies. `calibration.csv`, `scaling.csv` and `speed.csv` contain separate controls.

In simulation the family error indicator uses the analytic population contrast. For public data it uses a noisy test-set proxy and split SEs conditional on the file. Worst MSE and recovery use held-out labels. Recovery divides the improvement by the best improvement among the same fits and incumbent, excluding denominators at or below 1e-10. Negative values are retained. The main tables include all splits for error, risk, approval and prefix use. The Lean index describes the formal scope. The new search and numerical replay have Python tests.

The main segment uses an immutable incumbent. The separate calibration problem varies the reference to expose an unsafe interior cost. In the credit study the agent seeks a higher predicted repayment score by adjusting reported ratios. Public costs represent hypothetical incentives.
