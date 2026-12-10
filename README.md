# ECE750T Final Project: Choosing and Auditing Income Classifiers

Code and saved results for my final project in ECE750T (Responsible AI,
University of Waterloo, Fall 2026). The report is titled *Similar Accuracy,
Different Fairness? Selecting and Auditing Income Classifiers*.

The project asks two questions:

1. When several classifiers are about equally accurate, does picking the one
   with the smallest validation gap in true-positive rate (TPR) between sex
   groups give a smaller gap on new data?
2. If an auditor can only check 200 incomes, whose incomes should they check to
   see how switching between two such models affects each group?

Everything uses the [Folktables](https://github.com/socialfoundations/folktables)
ACSIncome task, built from the
[2018 California ACS PUMS person file](https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/csv_pca.zip).
The label is personal income above $50,000.

## Setup

I used Python 3.12.10 on Windows, CPU only. Any Python 3.12 environment should
work.

```sh
git clone https://github.com/Grace309/ece750t-income-model-selection.git
cd ece750t-income-model-selection
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, create and activate the environment with
`py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

The same files are attached to the report PDF as `supporting-materials.zip`.
Run every command below from the folder that contains this README, with the
environment active.

## Quick check (no download)

```sh
python -m unittest -v test_metrics test_deployment_audit
cp -r results rechecked        # PowerShell: Copy-Item results rechecked -Recurse
python analysis.py analyze --out rechecked
```

This reruns the unit tests and rebuilds the main tables and the model figure
from the saved predictions. The CSV and JSON files in `rechecked/` should match
those in `results/`.

## Full run

```sh
python run_study.py --out reproduced
```

The first run downloads the Census file (about 64 MiB), checks its SHA-256 and
caches it in `.acs-cache/`. To run offline, put `csv_pca.zip` in that folder or
pass `--cache PATH`. Use a new, empty output folder for each run.

What the script does:

1. Applies the ACSIncome filter, draws 20,000 people (seed 42) and splits them
   12,000 / 4,000 / 4,000 into train, validation and test sets, stratified by
   sex and label.
2. Fits preprocessing on the training set only. Sex is not a model input; it is
   used only for the split and for evaluation.
3. Trains 12 logistic regressions and 90 decision trees (full grid in
   `results/candidates.csv`), all with a 0.5 threshold.
4. Picks model A (best validation balanced accuracy) and model B (smallest
   validation TPR gap among models within 1 percentage point of A), and saves
   both choices to `frozen_selection.json` before any test predictions are made.
5. Evaluates every model on the same test set and computes paired bootstrap
   intervals (1,000 resamples within sex-by-label groups, seed 43).

Two full runs on my machine gave byte-identical results. Other package versions
or platforms may change the saved model file or figure metadata, but the
selected models and the numbers should be the same.

Main output files in `results/`:

| File | Contents |
| --- | --- |
| `selected_models.csv` | A and B on validation and test |
| `sensitivity.csv`, `intervals.csv` | All nine tolerance/family settings with bootstrap intervals (`all_1pp` is the main one) |
| `changes_by_sex_label.csv` | Which predictions changed from A to B, by sex and true label |
| `all_model_metrics.csv` | Every model on validation and test |
| `validation_predictions.csv`, `test_predictions.csv` | One row per person, one column per model |
| `frozen_selection.json`, `split_membership.csv`, `dataset.json` | Selections, row assignments, data checksums and record counts |
| `figure.pdf` | Test balanced accuracy vs. TPR gap for the eligible models |

## Follow-up analyses

I added these after seeing the main results. All of them can be rerun from the
files in `results/` without downloading anything.

| Script | What it checks | Output |
| --- | --- | --- |
| `compare_class_weights.py` | A and B differ in both `C` and class weights; this crosses the two settings | `results/four_model_comparison.csv` |
| `selection_stability.py` | How often A and B get picked again on resampled validation data (seed 44) | `results/selection_stability/` |
| `gap_noise.py` | How noisy a TPR gap is at the validation, test and fresh-cohort sizes (seed 45) | `results/gap_noise/` |
| `deployment_audit.py` | A with a raised threshold, plus the audit simulation on 155,220 people from households outside the original sample | `results/deployment_audit/` |
| `pair_robustness.py` | The same 200-label audit for all 28 pairs of the eight eligible models | `results/pair_robustness/` |

```sh
python compare_class_weights.py --input results --out results/four_model_comparison.csv
python selection_stability.py --input results --out results/selection_stability
python selection_stability.py --input results --out results/selection_stability --score-saved-b
python gap_noise.py --input results --cohort results/deployment_audit --out rechecked-gap
python deployment_audit.py analyze --input results/deployment_audit --out rechecked-audit
python pair_robustness.py analyze --input results/pair_robustness --reference results/deployment_audit --out rechecked-pairs
```

Scoring the fresh cohort from scratch needs the Census file and the models from
a full run:

```sh
python deployment_audit.py freeze --input reproduced --out fresh-audit
python deployment_audit.py score --input reproduced --out fresh-audit
python deployment_audit.py analyze --input fresh-audit --out fresh-audit
python pair_robustness.py prepare --input reproduced --reference results/deployment_audit --out pair-check
python pair_robustness.py analyze --input pair-check --reference results/deployment_audit --out pair-check
```

The audit settings (threshold rule, sampling designs, label budgets of 100, 200
and 500, and seed) were saved in `results/deployment_audit/protocol.json`
before the cohort was scored.

## Main results

- Eight logistic regressions came within 1 point of the best validation balanced
  accuracy, and no tree did. A is M008 (`C = 1`, balanced class weights) and B
  is M005 (`C = 0.1`, equal weights).
- B had the smaller validation TPR gap (0.46 vs. 0.93 points), but each
  validation gap has a bootstrap SD of about 2 points. On test, B's gap was 0.08
  points larger (95% interval −1.96 to +2.63). On the 155,220-person cohort,
  A's gap was 0.12 points and B's was 0.64.
- B lowered both groups' TPR by about 6 points. Raising A's threshold to match
  B's positive rate gave a similar result with 944 fewer errors on the cohort.
- A and B disagreed on 273 of the 4,000 test people, and 513 people got
  different predictions from at least two of the eight eligible models.
- With 200 labels, checking only people on whom A and B disagree cut the error
  in each group's estimated change in missed high earners by about 80% compared
  with random checks. It ranked the two groups correctly in 495 of 500
  simulated audits, against 337 for random checks. Across all 28 eligible pairs
  it beat random checks every time (median 89.6% vs. 52.9% correct).

## Notes

- Columns named `accuracy` hold balanced accuracy. Rates and gaps are stored as
  fractions. Sex code 1 is male and 2 is female, as in the ACS.
- All results are unweighted and describe this benchmark sample, not the
  California population. Bootstrap intervals treat the fitted models as fixed.
- The ACS records sex as binary, and other inputs can carry information about it.
- `.gitattributes` stops Git from changing line endings, because several
  scripts check the SHA-256 of their CSV inputs.

## AI assistance

OpenAI Codex helped with the implementation, analysis, figures and drafts.
Claude (Anthropic) reviewed the report, wrote `gap_noise.py`, and helped revise
the report, this README and the presentation.
