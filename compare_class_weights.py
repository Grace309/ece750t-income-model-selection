"""Describe the four fitted logistic models spanning the two selected settings."""

import argparse
import json
from pathlib import Path

from analysis import PRIMARY, candidate_list, read_predictions, read_rows, write_rows


def compare(results):
    candidates = read_rows(results / "candidates.csv")
    ids, _ = candidate_list(results)
    selection = json.loads((results / "frozen_selection.json").read_text())["settings"][PRIMARY]
    _, y, sex, predictions = read_predictions(results / "test_predictions.csv", ids)
    groups = [(y == 1) & (sex == g) for g in (1, 2)]
    observed = []
    for i, candidate in enumerate(candidates):
        if candidate["family"] != "logistic":
            continue
        params = json.loads(candidate["parameters"])
        if params["C"] not in (0.1, 1) or params["class_weight"] not in (None, "balanced"):
            continue
        prediction = predictions[:, i]
        tpr = [float(prediction[mask].mean()) for mask in groups]
        role = next((r.upper() for r in ("a", "b") if selection[r] == ids[i]), "")
        observed.append({"model_id": ids[i], "primary_role": role, "C": params["C"],
                         "class_weight": params["class_weight"] or "equal",
                         "balanced_accuracy": float((prediction[y == 1].mean() +
                                                    (1 - prediction[y == 0]).mean()) / 2),
                         "tpr_sex1": tpr[0], "tpr_sex2": tpr[1], "absolute_tpr_gap": abs(tpr[0] - tpr[1])})
    cells = {(r["C"], r["class_weight"]) for r in observed}
    if len(observed) != 4 or len(cells) != 4 or {r["primary_role"] for r in observed} != {"", "A", "B"}:
        raise ValueError("Expected a complete two-by-two comparison containing both primary models.")
    return observed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_rows(args.out, compare(args.input))
