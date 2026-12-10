"""Checks with eight hand-labeled cases and exact selection-boundary counts."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from analysis import (
    PRIMARY, analyze, change_counts, freeze_selection, group_masks, make_observables,
    means_by_stratum, model_metrics, select, setting_metrics, write_rows,
)


class FairnessMetricsTest(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, 0, 1, 1] * 2)
        self.sex = np.repeat([1, 2], 4)
        self.pred = np.array([[0, 0, 1, 0, 0, 1, 1, 1], [0, 1, 1, 1, 0, 0, 1, 1]], dtype=np.uint8).T
        self.ids = ["M001", "M002"]

    def test_hand_counted_metrics_and_direction(self):
        masks = group_masks(self.y, self.sex)
        counts = {k: int(m.sum()) for k, m in masks.items()}
        metrics = model_metrics(means_by_stratum(self.pred, masks), counts)
        np.testing.assert_allclose(metrics["tpr_sex1"], [.5, 1])
        np.testing.assert_allclose(metrics["tpr_sex2"], [1, 1])
        np.testing.assert_allclose(metrics["fpr_sex1"], [0, .5])
        np.testing.assert_allclose(metrics["fpr_sex2"], [.5, 0])
        np.testing.assert_allclose(metrics["accuracy"], [.75, .875])
        settings = {PRIMARY: {"a": "M001", "b": "M002", "pool": self.ids}}
        matrix, ix = make_observables(self.pred, self.ids, settings)
        actual = setting_metrics(means_by_stratum(matrix, masks), counts, ix[PRIMARY])
        for key, expectation in {"disagreement": 3/8, "ambiguity": 3/8, "pool_width": .5,
                                 "disagreement_sex1": .5, "disagreement_sex2": .25,
                                 "delta_tpr_gap": -.5, "delta_accuracy": .125}.items():
            self.assertEqual(actual[key], expectation)
        changes = change_counts(self.y, self.sex, self.pred, ix[PRIMARY])
        total = next(row for row in changes if row["sex"] == row["label"] == "all")
        self.assertEqual((total["a0_b1"], total["a1_b0"]), (2, 1))

    def test_exact_boundary_and_ties_by_preassigned_order(self):
        scores = np.array([940, 940, 930, 930, 929])
        gap = np.array([12, 13, 4, 4, 0])
        a, b, pool = select(scores, 1000, gap, range(5), .01)
        self.assertEqual((a, b), (0, 2))
        self.assertEqual(pool.tolist(), [0, 1, 2, 3])

    def test_end_to_end_singletons_and_input_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_rows(out / "candidates.csv", [
                {"model_id": "M001", "family": "logistic"}, {"model_id": "M002", "family": "tree"},
            ])
            def rows(prefix):
                return [
                    {"row_id": f"{prefix}{i}", "y": y, "sex": g, "M001": p[0], "M002": p[1]}
                    for i, (y, g, p) in enumerate(zip(self.y, self.sex, self.pred))
                ]
            write_rows(out / "validation_predictions.csv", rows("v"))
            frozen = freeze_selection(out)
            self.assertEqual(len(frozen["settings"]), 9)
            self.assertEqual(frozen["settings"][PRIMARY]["pool"], ["M002"])
            # Freezing succeeds before a held-out predictions file even exists.
            write_rows(out / "test_predictions.csv", rows("t"))
            result = analyze(out)
            for key in ("pool_width", "ambiguity", "disagreement", "delta_accuracy", "delta_tpr_gap"):
                self.assertEqual(result["primary"]["metrics"][key], 0.0)
                self.assertEqual(result["primary"]["intervals"][key], [0.0, 0.0])
            write_rows(out / "test_predictions.csv", rows("v"))
            with self.assertRaisesRegex(ValueError, "overlap"):
                analyze(out)
            changed = rows("v")
            changed[0]["M001"] = 1
            write_rows(out / "validation_predictions.csv", changed)
            with self.assertRaisesRegex(ValueError, "changed"):
                analyze(out)


if __name__ == "__main__":
    unittest.main()
