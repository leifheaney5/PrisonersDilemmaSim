import unittest

import numpy as np

from research.extended_studies import (
    core_extras,
    leader_sensitivity,
    ranking_agreement,
)

try:
    import axelrod  # noqa: F401

    HAS_AXELROD = True
except ImportError:  # pragma: no cover
    HAS_AXELROD = False


def synthetic_tensor(n=24, reps=8, noise_scale=0.0, seed=0):
    """Payoff tensor whose strategies have fixed skill, so rankings are fully determined."""

    rng = np.random.default_rng(seed)
    skill = np.arange(n, dtype=float)
    base = skill[:, None] - 0.0 * skill[None, :]
    tensor = base[None, :, :] + noise_scale * rng.standard_normal((reps, n, n))
    for i in range(n):
        tensor[:, i, i] = np.nan
    return tensor


class SyntheticTests(unittest.TestCase):
    def test_core_extras_is_perfect_when_rankings_do_not_depend_on_the_field(self):
        rows = core_extras(synthetic_tensor(), core_size=5, extras=[2, 4], draws=50)
        for row in rows:
            self.assertAlmostEqual(row["between_fields"]["mean"], 1.0)
            self.assertAlmostEqual(row["split_half_same_field"]["mean"], 1.0)

    def test_core_extras_skips_extras_that_do_not_fit(self):
        rows = core_extras(synthetic_tensor(n=24), core_size=8, extras=[4, 20], draws=10)
        self.assertEqual([row["extras"] for row in rows], [4])

    def test_core_extras_drops_below_one_when_payoffs_are_field_dependent(self):
        rng = np.random.default_rng(1)
        tensor = rng.random((8, 24, 24))
        for i in range(24):
            tensor[:, i, i] = np.nan
        rows = core_extras(tensor, core_size=5, extras=[4], draws=100)
        self.assertLess(rows[0]["between_fields"]["mean"], 0.9)

    def test_leader_sensitivity_names_the_best_strategy(self):
        names = [f"s{i}" for i in range(24)]
        result = leader_sensitivity(synthetic_tensor(), names)
        self.assertEqual(result["leader"], "s23")
        self.assertEqual(result["without_leader"], "s22")
        self.assertEqual(result["other_removals_that_change_leader"], [])

    def test_ranking_agreement_of_a_tensor_with_itself_is_one(self):
        tensor = synthetic_tensor()
        self.assertAlmostEqual(ranking_agreement(tensor, tensor), 1.0)


@unittest.skipIf(not HAS_AXELROD, "axelrod is not installed")
class LibraryPoolTests(unittest.TestCase):
    def test_sample_pool_is_reproducible_and_filtered(self):
        from research.library_pool import sample_pool

        first = sample_pool(10, 3)
        self.assertEqual(first, sample_pool(10, 3))
        self.assertEqual(len(set(first)), 10)

    def test_library_tensor_shape_and_diagonal(self):
        from research.library_pool import library_tensor

        names = ["Cooperator", "Defector", "TitForTat", "Grudger"]
        tensor = library_tensor(names, rounds=20, repetitions=2, processes=1)
        self.assertEqual(tensor.shape, (2, 4, 4))
        self.assertTrue(np.isnan(tensor[0, 0, 0]))
        # Defector scores the temptation payoff against Cooperator: 5 per round.
        self.assertAlmostEqual(tensor[0, 1, 0], 5.0)
        self.assertAlmostEqual(tensor[0, 0, 1], 0.0)


if __name__ == "__main__":
    unittest.main()
