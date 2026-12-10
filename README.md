# Similar Accuracy, Different Fairness?

This package reproduces a comparison of two rules for choosing an income
classifier on the 2018 California ACSIncome benchmark. Model A maximizes
validation balanced accuracy. Model B minimizes the absolute difference in
true-positive rates (TPR) between the two recorded sex groups, among models
within one percentage point of A's validation balanced accuracy.

## Reproduce the experiment

Clone <https://github.com/Grace309/ece750t-income-model-selection>, or extract
the entire supporting-materials ZIP attached to the report. Run the commands
from the directory containing this README. The reference environment
was Windows on a CPU with Python 3.12.10. Use Python 3.12 and a new environment.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_study.py --out reproduced
```

On macOS/Linux:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_study.py --out reproduced
```

With the environment active, the full experiment command is
`python run_study.py --out reproduced`. Choose an empty output directory for
each new training run. The script downloads the Census ZIP once, checks its
SHA-256, and caches it in `.acs-cache`. For an offline run after package
installation, place the official `csv_pca.zip` in that directory, or supply
`--cache PATH`. The download is about 64 MiB.

## What the run does

1. Read the public person records and apply the Folktables ACSIncome eligibility
   filter. The target is personal income strictly above USD 50,000. Draw 20,000
   eligible records without replacement and split them 12,000/4,000/4,000 by
   recorded sex and label. Sampling and splitting use seed 42. Row IDs are
   zero-based data-row positions in the checksummed CSV. All estimates are
   unweighted benchmark statistics.
2. Fit preprocessing only on the training partition. Age and weekly hours are
   numeric. The other retained features are one-hot encoded, including the
   recorded race category. The recorded sex field is used only for stratification
   and evaluation. The two model families use separate preprocessing objects
   so that numeric scaling is applied only to logistic regression.
3. Fit 12 L2 logistic regressions and 90 trees. Use a positive probability
   threshold of 0.5, inclusive. See `results/candidates.csv` for every parameter
   and fit status. Exact ties favor the first enumerated ID.
4. Compute the nine validation selections and write `frozen_selection.json`
   before generating test predictions. In the main analysis both families
   compete against the same validation best. Family-specific sensitivity
   analyses use the best validation configuration within that family.
5. Use the same held-out records for every fitted model. Estimate 95%
   percentile intervals with 1,000 paired bootstrap replicates within the four
   sex-by-label strata, seed 43. Sampling joint prediction patterns with their
   observed frequencies is equivalent to resampling the rows with replacement
   within each stratum. Fitted models, selections and stratum sizes are fixed.

The original data are [U.S. Census Bureau 2018 California PUMS person records](https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/csv_pca.zip).
The task and filter are defined by [Folktables](https://github.com/socialfoundations/folktables).
The exact source hash, number of records at each stage and software versions
are saved in `results/dataset.json`.

## Check the report against the results

| File inside `results/` | Contents |
| --- | --- |
| `selected_models.csv` | A and B on validation and test. The column `accuracy` is **balanced accuracy**. Rates and gaps are stored as fractions. |
| `sensitivity.csv`, `intervals.csv` | Nine prespecified settings, point estimates and conditional intervals. `all_1pp` is primary. Each delta is B minus A. |
| `changes_by_sex_label.csv` | Counts and direction of changed predictions, by recorded sex and true label. Code 1 is male, 2 female. |
| `figure.pdf`, `figure.png` | Test balanced accuracy versus absolute TPR gap for validation-eligible configurations. |
| `split_membership.csv`, `strata.csv` | Reproducible row assignments and stratum counts. |
| `validation_predictions.csv`, `test_predictions.csv` | One row per person, one prediction column per model. |
| `results.json` | Point estimates, intervals, selections, and group counts in a single file. |

To check the metric calculations and edge cases, run
`python -m unittest -v test_metrics`. To rebuild all nine analyses and both
figures using the supplied predictions without downloading data or refitting,
copy the reference `results` directory to `rechecked` and run
`python analysis.py analyze --out rechecked`. To repeat selection on validation
predictions alone, use `python analysis.py freeze --out rechecked`.

Two complete training and evaluation runs were compared on the same machine.
The split manifest, frozen selections, per-person predictions, numeric results,
and rendered plot were byte-identical. For a new run, compare the primary
model IDs, counts and estimates below. Package and platform differences can
change serialized model files or figure metadata.

- Eight configurations qualified at the main tolerance. All eight were logistic
  regressions. A was M008 (C = 1, balanced weights), and B was M005 (C = 0.1,
  equal weights).
- The validation absolute TPR gap was 0.93 pp for A and 0.46 pp for B. On test
  it was 1.66 pp for A and 1.74 pp for B. The paired test difference was
  +0.08 pp, with a 95% interval of −1.96 to +2.63 pp.
- Test balanced accuracy was 81.37% for A and 80.27% for B. A and B disagreed
  for 273 of 4,000 people. At least two of the eight candidates disagreed for
  513 of 4,000.

The report uses this benchmark to describe sensitivity to an explicit selection
rule. The observed gap range covers the finite candidate grid. The intervals
condition on the fitted models and benchmark sample. This experiment supplies
no deployment or population-level estimate.

## Four-model comparison

The original A and B differed in both class weights and regularization. A
post hoc comparison crosses their two values of `C` (0.1 and 1) with equal
and balanced class weights. It uses the four fitted models' predictions on
the same 4,000 held-out people. To reproduce the appendix table, run:

```sh
python compare_class_weights.py --input results --out results/four_model_comparison.csv
```

Rates in the CSV are fractions. With balanced weights, both recorded sex
groups had higher true-positive rates at each value of C. In percentage points,
the absolute gap widened from 1.74 to 3.74 at C = 0.1 and narrowed from 2.18
to 1.66 at C = 1. This descriptive comparison uses the original fitted models
and thresholds.

## Exploratory validation selection stability

After reviewing the main results, we checked how often each rule would select
the original fitted classifier on a resampled validation set. With the pinned
environment active, run this from the directory containing this README:

```sh
python selection_stability.py --input results --out results/selection_stability
```

The only inputs are the candidate list, the validation predictions and the
frozen primary selection record. The script checks their agreement, including
all eight original eligible IDs. It then samples validation records with
replacement within each recorded-sex and income-label stratum (1,125, 984,
1,220 and 671 records in that order, sex code first and label second). Each of
the 1,000 draws uses the same sampled rows for all 102 configurations. Seed 44
fixes the NumPy draws. Each draw determines its own best balanced accuracy,
applies the inclusive one-percentage-point tolerance and selects A and B.

- `replicates.csv` records the two selections, pool size and eligible IDs per draw.
- `model_frequencies.csv` gives the eligibility, A-selection and B-selection
  counts and fractions for all 102 candidates. Each fraction uses 1,000 draws.
- `summary.json` gives the original selections, joint recurrence, same-model
  frequency, pool size quartiles and the two stages of M005 selection.

A reselected M008 in 566/1,000 draws, B reselected M005 in 92/1,000, and both
original choices recurred together in 43/1,000. The two rules selected the same
model in 146 draws. The median pool size was 7 (quartiles 6 and 8). M005 missed
the accuracy cutoff in 484 draws; it qualified and lost to another candidate in
424. Conditional on qualifying, it won in 92/516 draws (17.8%). These frequencies
describe selection under changes in the validation sample with the fitted models
and sex-by-label stratum sizes held fixed.

### Whose predictions change when B is selected again?

To measure the consequences for individuals, score the saved B choices after
the validation selections are complete:

```sh
python selection_stability.py --input results --out results/selection_stability --score-saved-b
```

For each draw, compare its selected B with the original B (M005) on the same
4,000 test records. Count each person whose two predicted labels differ.
In `b_prediction_changes.csv` each row records the draw, B's ID and this count.
`b_prediction_summary.json` summarizes all 1,000 draws, including the 92 that
selected M005 and gave zero changes. The median was 210 people (5.25%).
The 25th and 75th percentiles were 204 and 311 people. These quartiles describe
variation across validation draws with the test people and trained models fixed.
This exploratory follow-up reads the saved choices and uses test predictions
only to count disagreements.

## Follow-up on auditing a model replacement

Both follow-ups were designed after the main study. The validation threshold,
audit designs, budgets, estimand and random seed were fixed in `protocol.json`
before the additional cohort was scored. All 155,220 remaining eligible people
were used after excluding every household identifier in the original sample.
These are unweighted 2018 California benchmark records. The cost simulation
assumes recorded group membership and both predictions are available before
checking a person's income. Every checked label costs one budget unit.

With the pinned environment active, reproduce the full extension after the main
training run above. The first two commands use the Census archive and the fitted
estimators in `reproduced`. Use the same optional `--cache PATH` as for training.

```sh
python deployment_audit.py freeze --input reproduced --out fresh-audit
python deployment_audit.py score --input reproduced --out fresh-audit
python deployment_audit.py analyze --input fresh-audit --out fresh-audit
```

To reproduce the audit simulation, threshold comparisons and figure directly
from packaged predictions, without downloading data or loading models:

```sh
python deployment_audit.py analyze --input results/deployment_audit --out rechecked-audit
python -m unittest -v test_deployment_audit
```

- `cohort.csv` contains the original Census row ID, group, three fixed predictions
  and income label. `cohort_info.json` records the size and checksum. The adjusted
  A uses one threshold for all groups, matched to B's original validation positive
  count. Counts are matched by closeness, then distance from 0.5, then the higher
  threshold. Equal scores always receive the same label.
- `threshold_metrics.csv` reports positive rate, balanced accuracy (column
  `accuracy`), TPR/FPR by group and absolute gaps as fractions. In
  `threshold_pairs.csv`, directions run from the first to the second model.
  For each pair, the added columns count errors corrected and introduced by the
  second model and their net difference. In a post hoc breakdown, switching
  from threshold-adjusted A to B corrected 3,437 errors and introduced 4,381
  on 7,818 disagreements, a net increase of 944 equally weighted errors.
- `audit_draws.csv` gives both group estimates for 500 draws per design and
  budget (100, 200, 500 labels). All draws sample people without replacement
  within a draw. For uniform random sampling the inclusion probability is
  budget/cohort size. The sex-stratified designs assign half the budget to
  each sex. The targeted design splits that quota by the relative sizes of
  the two disagreement directions, rounding to the nearest available counts
  and retaining at least one case from each nonempty direction. If a group
  has no more disagreements than its quota, every disagreement is checked and
  the remaining labels are drawn from that group's agreements. This rule never
  applies to the original A and B pair; it exists for the all-pairs check below.
- Each sampled person's contribution to a group's net new misses is their
  true label times (A prediction minus B prediction), if they belong to the
  group. Expand by the inverse sampling probability and divide by the full
  group size, then multiply by 1,000. Agreements contribute exactly zero.
  A group's absolute TPR would require additional data on true labels among
  agreements. The score uses only sampled labels; complete labels are used
  to evaluate error and calculate a design-based reference standard deviation.
- `audit_summary.csv` gives truth, simulated bias, MAE, RMSE and `exact_sd`
  in net misses per 1,000. The last is the standard deviation from the finite
  population variance formula for stratified simple random sampling. At 200
  labels random RMSE was 18.56 and 17.69, targeted RMSE 3.77 and 3.21, for
  male- and female-coded groups respectively. The RMSE curves are saved in
  `audit_rmse.pdf` and `audit_rmse.png`, with the designs labeled Random,
  Equal sex quotas and Targeted disagreements.
- `audit_group_order.csv` is a post hoc summary of the saved-draw design. It
  compares both groups' estimates from the same draw with the ordering in the
  fully labeled cohort. Differences within 1e-9 net misses per 1,000 count as
  ties. All draws remain in the denominator. With 200 labels the male group
  had the larger true increase (34.13 versus 22.94). Targeted audits correctly
  identified it in 495/500 draws, random audits in 337/500, and equal sex
  quotas in 304/500 (71 ties). These frequencies are conditional on this
  cohort, model pair and audit budget. Equal sex quotas give both groups the
  same expansion factor (2,000 divided by the budget), so small integer counts
  often tie; counting ties as half correct would give 67.9%.
- Per 1,000 high earners rather than per 1,000 members, the switch's net
  additional misses were 72.0 (male-coded) and 64.5 (female-coded), the same
  ordering. See `results/pair_robustness/denominators.csv`.

## Post hoc precision check of TPR gaps

This check asks whether the validation set was large enough to tell the eligible
models' TPR gaps apart. It reads saved predictions only and refits nothing:

```sh
python gap_noise.py --input results --cohort results/deployment_audit --out results/gap_noise
```

For the validation, test and fresh-cohort records it draws 1,000 bootstrap
samples (seed 45) within recorded sex among true positives, using the same draws
for every model in a sample. Gaps are stored as fractions.

- `gaps.csv` gives each eligible model's signed gap (male-coded minus
  female-coded TPR), its absolute value, bootstrap SD and 95% percentile interval.
  The cohort rows are A, threshold-adjusted A and B.
- `differences.csv` gives |gap of second| minus |gap of first| for A versus B on
  each sample (and adjusted A versus B on the cohort), its SD, interval and the
  fraction of draws in which the second model's gap was smaller.
- `summary.json` records the settings and the number of high earners per group.

Each validation gap had an SD of 1.9 to 2.2 pp. The validation difference
|gap B| − |gap A| was −0.48 pp with SD 1.57 pp (interval −2.86 to 3.19), and B's
gap was smaller in 52.1% of draws. Six of the eight eligible models had a higher
male TPR on validation, but all eight had a higher female TPR on test. On the
fresh cohort the SDs were 0.30 to 0.35 pp; A's gap was +0.12 pp and B's −0.64 pp,
and B's absolute gap was smaller in 18.7% of draws.

## Exploratory audit check on all eligible pairs

`pair_robustness.py` repeats the 200-label audit for all 28 pairs of the eight
originally eligible models on the same fresh cohort, with the same designs,
draws and seed. Its `prepare` stage scores the cohort with every eligible model
and needs the Census archive and the fitted models from the main training run:

```sh
python pair_robustness.py prepare --input reproduced --reference results/deployment_audit --out pair-check
python pair_robustness.py analyze --input pair-check --reference results/deployment_audit --out pair-check
```

To rerun the analysis from the packaged predictions without downloading data:

```sh
python pair_robustness.py analyze --input results/pair_robustness --reference results/deployment_audit --out rechecked-pairs
```

The analysis asserts that the original A and B pair reproduces
`audit_group_order.csv` exactly.

- `eligible_predictions.csv` holds the eight models' cohort predictions, and
  `protocol.json` the settings.
- `pair_results.csv` gives each pair's true per-1,000 increases, their absolute
  difference and the ranking counts for each design.
- `gap_bands.csv` averages correct-ranking fractions within bands of the true
  group difference (under 2, 2 to under 5, at least 5 per 1,000).

Targeted checks were more accurate than random checks in all 28 pairs (median
89.6% versus 52.9% correct). The original A and B pair had the highest targeted
accuracy (99.0%). For the nine pairs whose groups differed by less than 2 per
1,000, targeted accuracy averaged 67.9% (range 54.0% to 94.4%).

## Assistance

OpenAI Codex assisted with implementation, testing, analysis, literature checks,
writing, figure production, and presentation production. Claude (Anthropic)
reviewed the report against the course rubric, wrote `gap_noise.py`, relabeled
the audit figure, added a unit test, and revised the report, this README and the
video narration. The supplied video uses synthetic English narration. The report
and video use the saved experiment outputs.
