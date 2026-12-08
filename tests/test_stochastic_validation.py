import unittest

import numpy as np

from research.stochastic_validation import (
    class_runner,
    compare,
    dispatcher_runner,
    ks_two_sample,
    normal_two_sided_p,
    stochastic_strategy_names,
    two_proportion_z,
)

try:
    import axelrod  # noqa: F401
    from research.stochastic_validation import axelrod_references, axelrod_runner, known_differences
except ImportError:  # pragma: no cover
    axelrod_references = None

# Unit tests use a strict threshold and modest trial counts so they are fast and
# cannot fail by chance. They catch gross divergence only. The full-power run is
#   python -m research.stochastic_validation --trials 5000 --rounds 40
# and its results are recorded in docs/strategy-validation.md.
TRIALS = 600
ROUNDS = 16
ALPHA = 1e-6


class StatisticsTests(unittest.TestCase):
    def test_two_proportion_z(self):
        self.assertAlmostEqual(two_proportion_z(50, 100, 50, 100), 0.0)
        self.assertGreater(two_proportion_z(80, 100, 50, 100), 4.0)
        self.assertEqual(two_proportion_z(0, 100, 0, 100), 0.0)
        self.assertEqual(two_proportion_z(100, 100, 100, 100), 0.0)

    def test_normal_p(self):
        self.assertAlmostEqual(normal_two_sided_p(0.0), 1.0)
        self.assertAlmostEqual(normal_two_sided_p(1.959964), 0.05, places=4)

    def test_ks_identical_and_shifted(self):
        rng = np.random.default_rng(0)
        a = rng.binomial(30, 0.5, 2000)
        b = rng.binomial(30, 0.5, 2000)
        self.assertGreater(ks_two_sample(a, b)[1], 0.01)
        shifted = rng.binomial(30, 0.6, 2000)
        self.assertLess(ks_two_sample(a, shifted)[1], 1e-6)


class ImplementationConsistencyTests(unittest.TestCase):
    def test_class_and_dispatcher_agree_for_every_stochastic_strategy(self):
        names = stochastic_strategy_names()
        self.assertGreaterEqual(len(names), 20)
        for name in names:
            with self.subTest(strategy=name):
                result = compare(
                    dispatcher_runner(name, horizon_known=True),
                    class_runner(name, horizon_known=True),
                    "dispatcher",
                    "class",
                    trials=TRIALS,
                    rounds=ROUNDS,
                    alpha=ALPHA,
                )
                self.assertTrue(result.passed, f"{name}: adjusted p={result.min_adjusted_p:.2e}")

    def test_comparison_detects_a_real_difference(self):
        """A 50/50 player against an always-cooperate player must be flagged."""
        result = compare(
            class_runner("ImSoRandom"),
            class_runner("MrNiceGuy"),
            "random",
            "cooperator",
            trials=TRIALS,
            rounds=ROUNDS,
            alpha=ALPHA,
        )
        self.assertFalse(result.passed)


@unittest.skipIf(axelrod_references is None, "axelrod is not installed")
class AxelrodDistributionTests(unittest.TestCase):
    def test_matching_strategies_agree_with_axelrod(self):
        references = axelrod_references()
        self.assertGreaterEqual(len(references), 8)
        for name, candidates in references.items():
            for label, constructor in candidates:
                with self.subTest(strategy=name, reference=label):
                    result = compare(
                        class_runner(name),
                        axelrod_runner(constructor),
                        "class",
                        label,
                        trials=TRIALS,
                        rounds=ROUNDS,
                        alpha=ALPHA,
                    )
                    self.assertTrue(result.passed, f"{name} vs {label}: p={result.min_adjusted_p:.2e}")

    def test_zdgen2_is_a_different_strategy_from_zdgtft2(self):
        """The comparison must be able to tell ZDGTFT2 and ZDGen2 apart."""
        label, constructor = known_differences()["ZDGTFT2"]
        result = compare(
            class_runner("ZDGTFT2"),
            axelrod_runner(constructor),
            "class",
            label,
            trials=TRIALS,
            rounds=ROUNDS,
            alpha=ALPHA,
        )
        self.assertFalse(result.passed)


if __name__ == "__main__":
    unittest.main()
