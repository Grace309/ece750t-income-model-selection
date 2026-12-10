"""Post hoc precision check: how noisy are TPR gaps at the validation, test and cohort sizes?

The script reads saved predictions only. It resamples people with replacement within the four
recorded-sex-by-label strata, using the same draws for every model in a sample so that
differences between models stay paired. Rates and gaps are stored as fractions.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import GROUPS, PRIMARY, read_predictions, candidate_list, selection_inputs, write_json


REPS = 1000
SEED = 45


def signed_gaps(y, sex, pred):
    """Male-coded minus female-coded TPR for each prediction column."""
    tpr = [pred[(sex == g) & (y == 1)].mean(axis=0) for g in GROUPS]
    return tpr[0] - tpr[1]


def bootstrap_gaps(y, sex, pred, rng, reps=REPS):
    """Signed TPR gap draws, shape (reps, models). Only positive strata enter a TPR."""
    tprs = []
    for g in GROUPS:
        rows = pred[(sex == g) & (y == 1)]
        patterns, freq = np.unique(rows, axis=0, return_counts=True)
        n = len(rows)
        counts = rng.multinomial(n, freq / n, size=reps)
        tprs.append(counts.astype(float) @ patterns.astype(float) / n)
    return tprs[0] - tprs[1]


def summarize(sample, models, point, draws):
    rows = []
    for j, mid in enumerate(models):
        lo, hi = np.quantile(draws[:, j], [0.025, 0.975])
        rows.append(dict(sample=sample, model=mid, signed_gap=point[j], absolute_gap=abs(point[j]),
                         bootstrap_sd=draws[:, j].std(ddof=1), lo=lo, hi=hi))
    return rows


def compare(sample, first, second, models, point, draws):
    i, j = models.index(first), models.index(second)
    diff = np.abs(draws[:, j]) - np.abs(draws[:, i])
    lo, hi = np.quantile(diff, [0.025, 0.975])
    return dict(sample=sample, first=first, second=second,
                absolute_gap_change=abs(point[j]) - abs(point[i]),
                bootstrap_sd=diff.std(ddof=1), lo=lo, hi=hi,
                second_smaller_fraction=float(np.mean(diff < 0)))


def main(source, cohort_dir, out):
    selection = json.loads((source / "frozen_selection.json").read_text(encoding="utf-8"))
    if selection["selection_inputs_sha256"] != selection_inputs(source):
        raise ValueError("Validation inputs differ from the frozen selection.")
    primary = selection["settings"][PRIMARY]
    a, b, pool = primary["a"], primary["b"], sorted(primary["pool"])
    ids, _ = candidate_list(source)
    rng = np.random.default_rng(SEED)
    gap_rows, diff_rows, counts = [], [], {}
    for split in ("validation", "test"):
        _, y, sex, pred = read_predictions(source / f"{split}_predictions.csv", ids)
        cols = [ids.index(m) for m in pool]
        sub = pred[:, cols]
        point, draws = signed_gaps(y, sex, sub), bootstrap_gaps(y, sex, sub, rng)
        gap_rows += summarize(split, pool, point, draws)
        diff_rows.append(compare(split, a, b, pool, point, draws))
        counts[split] = {f"positives_sex{g}": int(((sex == g) & (y == 1)).sum()) for g in GROUPS}
    cohort = pd.read_csv(cohort_dir / "cohort.csv")
    roles = ["a", "adjusted_a", "b"]
    y, sex, sub = cohort.y.to_numpy(), cohort.sex.to_numpy(), cohort[roles].to_numpy()
    point, draws = signed_gaps(y, sex, sub), bootstrap_gaps(y, sex, sub, rng)
    gap_rows += summarize("cohort", roles, point, draws)
    diff_rows += [compare("cohort", "a", "b", roles, point, draws),
                  compare("cohort", "adjusted_a", "b", roles, point, draws)]
    counts["cohort"] = {f"positives_sex{g}": int(((sex == g) & (y == 1)).sum()) for g in GROUPS}
    pd.DataFrame(gap_rows).to_csv(out / "gaps.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(out / "differences.csv", index=False)
    write_json(out / "summary.json", {
        "status": "Post hoc precision check on saved predictions; no model is refitted or reselected.",
        "a": a, "b": b, "pool": pool, "reps": REPS, "seed": SEED,
        "resampling": "With replacement within recorded sex among true positives; same draws for all models in a sample.",
        "signed_gap": "Male-coded TPR minus female-coded TPR, as a fraction.",
        "draw_order": "validation, test, cohort from one generator",
        "positives": counts,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results"))
    parser.add_argument("--cohort", type=Path, default=Path("results/deployment_audit"))
    parser.add_argument("--out", type=Path, default=Path("results/gap_noise"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    main(args.input, args.cohort, args.out)
