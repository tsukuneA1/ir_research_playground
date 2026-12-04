"""対応のあるt検定・既知のブロックモデル・ブロック不変性による検証。"""

import unittest

import numpy as np
from scipy.stats import t, ttest_rel

from tukey import blocked_tukey


class BlockedTukeyTests(unittest.TestCase):
    def test_two_methods_match_paired_t_test_and_interval(self) -> None:
        baseline = np.array([0.1, 0.7, 0.3, 0.9, 0.5, 0.2])
        proposed = np.array([0.2, 0.65, 0.5, 0.9, 0.8, 0.4])
        scores = {"BM25": dict(enumerate(baseline)), "QE": dict(enumerate(proposed))}
        result = blocked_tukey(scores)
        pair = result.comparisons[0]
        reference = ttest_rel(proposed, baseline)
        self.assertAlmostEqual(pair.p_value, reference.pvalue, places=11)
        self.assertAlmostEqual(
            pair.q_statistic, abs(reference.statistic) * np.sqrt(2), places=11
        )
        delta = proposed - baseline
        width = t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta))
        self.assertAlmostEqual(pair.ci_low, delta.mean() - width, places=11)
        self.assertAlmostEqual(pair.ci_high, delta.mean() + width, places=11)

    def test_three_methods_have_known_block_error_and_family(self) -> None:
        # 行・列和0の残差。SSE=12*0.01^2、df=(6-1)*(3-1)=10。
        errors = (
            np.array(
                [[1, -1, 0], [-1, 1, 0], [0, 1, -1], [0, -1, 1], [1, 0, -1], [-1, 0, 1]]
            )
            * 0.01
        )
        matrix = np.arange(1, 7)[:, None] / 10 + np.array([0, 0.05, 0.1]) + errors
        scores = {str(j): dict(enumerate(matrix[:, j])) for j in range(3)}
        result = blocked_tukey(scores)
        self.assertEqual(result.residual_df, 10)
        self.assertAlmostEqual(result.mse, 0.00012, places=13)
        self.assertEqual(len(result.comparisons), 3)
        # studentized rangeの既知分位点 q(.95; 3, 10)。
        self.assertAlmostEqual(result.critical_q, 3.876776750013158, places=8)
        first = result.comparisons[0]
        self.assertAlmostEqual(first.difference, 0.05, places=13)
        width = 3.876776750013158 * np.sqrt(0.00012 / 6)
        self.assertAlmostEqual(first.ci_low, 0.05 - width, places=11)
        self.assertAlmostEqual(first.ci_high, 0.05 + width, places=11)

    def test_adding_query_effect_does_not_change_comparisons(self) -> None:
        first = {
            "a": {"q1": 0.1, "q2": 0.5, "q3": 0.8},
            "b": {"q1": 0.3, "q2": 0.4, "q3": 0.9},
            "c": {"q1": 0.2, "q2": 0.6, "q3": 0.7},
        }
        offsets = {"q1": 0.05, "q2": -0.3, "q3": 0.02}
        shifted = {
            method: {qid: score + offsets[qid] for qid, score in values.items()}
            for method, values in first.items()
        }
        a, b = blocked_tukey(first), blocked_tukey(shifted)
        self.assertAlmostEqual(a.mse, b.mse, places=13)
        for left, right in zip(a.comparisons, b.comparisons, strict=True):
            self.assertAlmostEqual(left.difference, right.difference, places=13)
            self.assertAlmostEqual(left.p_value, right.p_value, places=11)

    def test_invalid_inputs_and_identical_methods(self) -> None:
        for invalid in (
            {},
            {"a": {"q": 0}},
            {"a": {"q": 0}, "b": {"q": 1}},
            {"a": {"q": 0, "r": 1}, "b": {"q": 0, "s": 1}},
            {"a": {"q": 0, "r": 1}, "b": {"q": float("nan"), "r": 1}},
        ):
            with self.assertRaises(ValueError):
                blocked_tukey(invalid)
        scores = {"a": {"q": 0, "r": 1}, "b": {"q": 0, "r": 1}}
        pair = blocked_tukey(scores).comparisons[0]
        self.assertEqual(
            (pair.p_value, pair.ci_low, pair.ci_high, pair.reject), (1, 0, 0, False)
        )
        with self.assertRaises(ValueError):
            blocked_tukey(scores, alpha=0)


if __name__ == "__main__":
    unittest.main()
