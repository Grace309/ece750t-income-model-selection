"""Reselect ACSIncome configurations on paired, stratified validation bootstrap samples."""

import argparse
import json
from pathlib import Path

import numpy as np

from analysis import (PRIMARY, candidate_list, group_masks, read_predictions, read_rows, select,
                      selection_counts, selection_inputs, write_json, write_rows)


REPLICATES = 1000
SEED = 44
TOLERANCE = 0.01


def primary_selection(y, sex, predictions):
    return select(*selection_counts(y, sex, predictions), range(predictions.shape[1]), TOLERANCE)


def run(source, out):
    ids, families = candidate_list(source)
    _, y, sex, predictions = read_predictions(source / "validation_predictions.csv", ids)
    frozen = json.loads((source / "frozen_selection.json").read_text(encoding="utf-8"))
    if selection_inputs(source) != frozen["selection_inputs_sha256"]:
        raise ValueError("Candidate list or validation predictions differ from the frozen inputs.")

    original_a, original_b, original_pool = primary_selection(y, sex, predictions)
    baseline = {"a": ids[original_a], "b": ids[original_b], "pool": [ids[i] for i in original_pool]}
    expected = frozen["settings"][PRIMARY]
    if (baseline != {k: expected[k] for k in baseline}
            or (baseline["a"], baseline["b"], len(original_pool)) != ("M008", "M005", 8)):
        raise ValueError(f"Baseline mismatch: obtained {baseline}, frozen setting {expected}.")
    strata = {key: np.flatnonzero(mask) for key, mask in group_masks(y, sex).items()}
    counts = {key: len(rows) for key, rows in strata.items()}
    if predictions.shape != (4000, 102) or counts != {(1, 0): 1125, (1, 1): 984,
                                                      (2, 0): 1220, (2, 1): 671}:
        raise ValueError(f"Unexpected validation dimensions {predictions.shape} or strata {counts}.")

    rng = np.random.default_rng(SEED)
    in_pool, chose_a, chose_b = np.zeros((3, len(ids)), dtype=int)
    replicates = []
    for draw in range(1, REPLICATES + 1):
        # Each draw uses the same validation row indices for all 102 classifiers.
        sampled = np.concatenate([rng.choice(rows, size=len(rows), replace=True)
                                  for rows in strata.values()])
        a, b, pool = primary_selection(y[sampled], sex[sampled], predictions[sampled])
        if a not in pool or b not in pool:
            raise RuntimeError(f"Selected configuration outside replicate {draw}'s eligible set.")
        in_pool[pool] += 1
        chose_a[a] += 1
        chose_b[b] += 1
        replicates.append({"replicate": draw, "a": ids[a], "b": ids[b], "pool_size": len(pool),
                           "pool_ids": " ".join(ids[i] for i in pool)})

    if chose_a.sum() != REPLICATES or chose_b.sum() != REPLICATES:
        raise RuntimeError("Incorrect total number of selections.")
    frequencies = []
    for i, model_id in enumerate(ids):
        row = {"model_id": model_id, "family": families[i]}
        for label, values in (("eligible", in_pool), ("selected_a", chose_a), ("selected_b", chose_b)):
            row[label + "_n"] = int(values[i])
            row[label + "_rate"] = float(values[i] / REPLICATES)
        frequencies.append(row)

    original_b_eligible = int(in_pool[original_b])
    original_b_selected = int(chose_b[original_b])
    pair_n = sum(row["a"] == baseline["a"] and row["b"] == baseline["b"] for row in replicates)
    same_n = sum(row["a"] == row["b"] for row in replicates)
    q1, median, q3 = np.quantile([row["pool_size"] for row in replicates], [.25, .5, .75])
    original_b_outcomes = {"ineligible": REPLICATES - original_b_eligible,
                           "eligible_another_b_selected": original_b_eligible - original_b_selected,
                           "selected_b": original_b_selected}
    if min(original_b_outcomes.values()) < 0 or sum(original_b_outcomes.values()) != REPLICATES:
        raise RuntimeError("Original B outcome counts do not partition all replicates.")
    event_counts = {"original_a": int(chose_a[original_a]), "original_b": original_b_selected,
                    "original_pair": pair_n, "same_model_for_both_rules": same_n}
    summary = {
        "seed": SEED, "replicates": REPLICATES, "validation_ba_tolerance": TOLERANCE,
        "strata": [{"sex": g, "y": label, "n": n} for (g, label), n in counts.items()],
        "frozen_inputs_sha256": frozen["selection_inputs_sha256"], "baseline": baseline,
        "events": {event: {"n": n, "rate": n / REPLICATES} for event, n in event_counts.items()},
        "pool_size": {"q1": float(q1), "median": float(median), "q3": float(q3)},
        "original_b_outcomes": original_b_outcomes,
        "original_b_selection_given_eligibility": {
            "numerator": original_b_selected, "denominator": original_b_eligible,
            "rate": original_b_selected / original_b_eligible if original_b_eligible else None},
    }
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "replicates.csv", replicates)
    write_rows(out / "model_frequencies.csv", frequencies)
    write_json(out / "summary.json", summary)


def score_saved_b_choices(source, out):
    """Compare each saved B choice with the original B on identical test records."""
    ids, _ = candidate_list(source)
    selection = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    frozen = json.loads((source / "frozen_selection.json").read_text(encoding="utf-8"))
    baseline = frozen["settings"][PRIMARY]["b"]
    if (selection["baseline"]["b"] != baseline or
            selection["frozen_inputs_sha256"] != selection_inputs(source)):
        raise ValueError("Saved validation selections do not match the reference inputs.")
    draws = read_rows(out / "replicates.csv")
    if [int(row["replicate"]) for row in draws] != list(range(1, selection["replicates"] + 1)):
        raise ValueError("Expected one saved B choice per validation draw, in order.")

    test_ids, _, _, test_predictions = read_predictions(source / "test_predictions.csv", ids)
    original = test_predictions[:, ids.index(baseline)]
    changed_counts = np.count_nonzero(test_predictions != original[:, None], axis=0)
    changes_by_model = dict(zip(ids, changed_counts.tolist()))
    changes = [{"replicate": row["replicate"], "b": row["b"],
                "changed_predictions": changes_by_model[row["b"]]} for row in draws]
    counts = [row["changed_predictions"] for row in changes]
    q1, median, q3 = np.quantile(counts, [.25, .5, .75]).tolist()
    summary = {
        "reference_b": baseline, "test_records": len(test_ids), "validation_draws": len(draws),
        "zero_change_draws": counts.count(0),
        "changed_predictions": {"q1": q1, "median": median, "q3": q3},
        "median_changed_fraction": median / len(test_ids),
    }
    write_rows(out / "b_prediction_changes.csv", changes)
    write_json(out / "b_prediction_summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score-saved-b", action="store_true",
                        help="Score B choices already saved in --out against the original B on fixed test records.")
    args = parser.parse_args()
    if args.score_saved_b:
        score_saved_b_choices(args.input, args.out)
    else:
        run(args.input, args.out)
