import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import deployment_audit as audit


class DeploymentAuditTests(unittest.TestCase):
    def test_group_order_pairs_draw_ids_and_counts_ties(self):
        draws = pd.DataFrame([(2, 2, 5), (1, 1, 7), (3, 2, 2), (1, 2, 1),
                              (3, 1, 2 + 1e-12), (2, 1, 3)], columns=["draw", "sex", "estimate"])
        refs = pd.DataFrame({"sex": [1, 2], "truth": [2, 7]})
        row = audit.group_order_summary(draws.assign(budget=200, design="test"),
                                        refs.assign(budget=200, design="test")).iloc[0]
        self.assertEqual((row.reference, row.male_higher, row.female_higher, row.ties), ("female", 1, 1, 1))
        self.assertEqual((row.correct, row.draws), (1, 3))

    def test_threshold_respects_ties_and_all_negative_target(self):
        scores = np.array([0.2, 0.6, 0.6, 0.9])
        for target, expected_count in ((0, 0), (1, 1), (2, 3), (4, 4)):
            threshold, count = audit.matched_threshold(scores, target)
            self.assertEqual(count, expected_count)
            self.assertEqual((scores >= threshold).sum(), count)

    def test_disagreement_census_net_misses_uses_whole_group_denominator(self):
        frame = pd.DataFrame({"sex": [1]*4 + [2]*4, "a": [1, 0, 1, 0]*2,
                              "b": [0, 1, 1, 0]*2, "y": [1, 0, 0, 1, 0, 1, 0, 1]})
        with patch.object(audit, "BUDGETS", (4,)), patch.object(audit, "REPEATS", 3):
            _, summary = audit.simulate_audits(frame)
        targeted = summary[summary.design == "disagreement"]
        np.testing.assert_equal(targeted.truth.to_numpy(), [250, -250])
        np.testing.assert_equal(targeted.rmse.to_numpy(), [0, 0])
        np.testing.assert_equal(targeted.exact_sd.to_numpy(), [0, 0])

    def test_small_disagreement_cells_are_censused_and_filled_with_agreements(self):
        frame = pd.DataFrame({"sex": [1]*4 + [2]*4, "a": [1, 0, 1, 0]*2,
                              "b": [0, 1, 1, 0]*2, "y": [1, 0, 0, 1, 0, 1, 0, 1]})
        cells = audit.sampling_cells(frame.sex.to_numpy(), (frame.a - frame.b).to_numpy(), "disagreement", 6)
        self.assertEqual(sorted(n for _, n in cells), [1, 1, 1, 1, 1, 1])
        with patch.object(audit, "BUDGETS", (6,)), patch.object(audit, "REPEATS", 3):
            _, summary = audit.simulate_audits(frame)
        targeted = summary[summary.design == "disagreement"]
        np.testing.assert_equal(targeted.rmse.to_numpy(), [0, 0])


if __name__ == "__main__":
    unittest.main()
