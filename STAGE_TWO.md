# Stage II reproduction

The benchmark selects ridge supports and penalties, verifies a frozen queue on fresh observations, and evaluates the deployed model or incumbent. The primary score is the candidate loss minus 1.01 times the incumbent loss at the same inverse cost.

## Run all four benchmarks

Use Python 3.11 or later with the dependencies below. From the repository root, replace the three example paths with external storage. Use a **new** run directory. The downloader replaces the prepared arrays in the specified data directory after checking the upstream inputs.

```bash
python -m pip install -r requirements-advanced.txt
python -B -X utf8 scripts/verify.py
python -B -X utf8 scripts/reproduce_stage2.py --data /data/sfs --run /runs/sfs-replica --out /reports/sfs --workers 8
```

Add `--offline` with an existing raw cache. The scripts check the upstream hashes in [download_data.py](scripts/download_data.py). A new run records the inputs, seed, grids, software versions and source hashes before fitting. The receipt records counts and SHA-256 digests. The output directory receives aggregate CSVs, LaTeX tables, four vector figures and the introduction preview. Rebuild those alone from a completed run with the following commands.

```bash
python -B scripts/summarize_stage2.py --run /runs/sfs-replica --out /reports/sfs
python -B scripts/plot_stage2.py --run /runs/sfs-replica --out /reports/sfs
```

## Design

- [LockedClip](src/strategic_rc/preprocessing.py) fixes the input map before verification. Changes of reported features occur in transformed coordinates. Clipping the final strategic action changes the model.
- [certifiable_candidates](src/strategic_rc/selection.py) applies a prediction-change constraint to the directly solved ridge grid. At each radius it keeps the least worst-risk feasible proposal with positive validation gap. The estimated budget uses validation RMS and the single-cost, order-two sufficient bound as a ranking proxy. It gives no population power certificate.
- [CoverAccount](src/strategic_rc/cover.py) supplies both rational reference accounts and a [prefix-causal benchmark replay](src/strategic_rc/stream_batch.py). Binary64 interval endpoints round outwards. A segment cell uses a rectangle enclosing both shifts. The projected online Newton and empirical Bernstein updates use the previous cell upper scores. Current capital enters e-Holm. Other procedures use the minimum of within-cell peaks. The offline replay reads all data for comparison and reports the first qualifying prefix as the deployment cost.
- [run_benchmarks.py](scripts/run_benchmarks.py) runs 192 repetitions per setting. Six noise laws and three dimensions give 3,456 synthetic splits. The other 576 splits use [semi-synthetic CMS-HCC](https://github.com/jivatneet/strategic-feature-selection), [Taiwan credit default](https://doi.org/10.24432/C55S3H), and [Oregon and Washington ACS](https://www.census.gov/programs-surveys/acs/microdata/documentation.2018.html) with [Folktables cohort criteria](https://github.com/socialfoundations/folktables/blob/main/folktables/acs.py). A distinct original feature vector is the sampling unit. A projection may repeat. Cost assumptions are hypothetical.
- [calibration.py](scripts/calibration.py) separately fits unsafe proposals in two controlled studies with 4,096 repetitions per noise law. The location study uses a known second moment. The shift grid reports strict violations. The main comparison counts the null boundary as unsafe. The main uncontrolled location heuristics operate on cross terms. Only the second controlled study makes the reference cost dependent.
- `trials.csv` contains primary deployment, family, power, budget split, resolution and state diagnostics. `paired.csv` contains explicitly exploratory common-cap and 4,000-label comparisons using the same extended splits. The original static cap is 0.95 versus 0.5 for the adaptive accounts. `calibration.csv`, `scaling.csv` and `speed.csv` contain separate controls. Execution times depend on hardware, cache and load.

In simulation the family error indicator uses the analytic population contrast. For public data it uses a noisy test-set proxy and split SEs conditional on the file. Worst MSE and recovery use held-out labels. Recovery divides the improvement by the best improvement among the same fits and incumbent, excluding denominators at or below 1e-10. Negative values are retained. Every table includes all splits for error, risk, approval and prefix use. The Lean index describes the formal scope. The new search and numerical replay have Python tests.
