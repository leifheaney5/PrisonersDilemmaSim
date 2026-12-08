import unittest

import numpy as np

from research.rank_stability import StabilityConfig, payoff_tensor
from research.sensitivity import drop_one, field_size_sweep, matched_split_baseline

POOL = (
    "TitForTat",
    "MrNiceGuy",
    "BadCop",
    "WinStayLoseShift",
    "SoftMajority",
    "TitForTwoTats",
    "Appeaser",
    "HardTitForTat",
)


def small_config(**kwargs):
    return StabilityConfig(
        pool=POOL,
        field_size=5,
        field_count=15,
        field_pairs=60,
        rounds_per_match=30,
        repetitions=4,
        bootstrap_resamples=20,
        seed=3,
        **kwargs,
    )


class SensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = small_config()
        cls.tensor = payoff_tensor(cls.config)

    def test_drop_one_returns_one_row_per_strategy(self):
        rows = drop_one(self.tensor, self.config)
        self.assertEqual([row["removed"] for row in rows], list(POOL))
        for row in rows:
            self.assertNotEqual(row["winner"], row["removed"])
            self.assertIn(row["winner"], POOL)

    def test_slicing_the_tensor_matches_removing_the_strategy(self):
        keep = [i for i in range(len(POOL)) if i != 2]
        sub = self.tensor[:, keep][:, :, keep]
        self.assertEqual(sub.shape, (4, len(POOL) - 1, len(POOL) - 1))
        self.assertTrue(np.array_equal(sub[0, 0, 1:], self.tensor[0, 0, [j for j in range(1, len(POOL)) if j != 2]], equal_nan=True))

    def test_field_size_sweep_skips_sizes_larger_than_the_pool(self):
        rows = field_size_sweep(self.tensor, self.config, sizes=(5, 6, 50))
        self.assertEqual([row["field_size"] for row in rows], [5, 6])

    def test_summary_fields_are_present(self):
        row = field_size_sweep(self.tensor, self.config, sizes=(5,))[0]
        for key in ("tau_between_fields_mean", "bootstrap_tau_mean", "winner", "top3", "pairs_evaluated"):
            self.assertIn(key, row)

    def test_matched_split_baseline_is_a_correlation_between_minus_one_and_one(self):
        result = matched_split_baseline(self.tensor, self.config)
        self.assertGreater(result["n"], 0)
        self.assertGreaterEqual(result["q05"], -1.0)
        self.assertLessEqual(result["q95"], 1.0)

    def test_matched_split_baseline_needs_enough_repetitions(self):
        with self.assertRaises(ValueError):
            matched_split_baseline(self.tensor[:3], self.config)


if __name__ == "__main__":
    unittest.main()
