import unittest

import pandas as pd

from pages.game_logic import (
    Appeaser,
    WinStayLoseShift,
    make_strategy_factories,
    simulate_tournament,
)
from research.noise_validation import compare_noise, tracks_own_move

try:
    import axelrod  # noqa: F401

    HAS_AXELROD = True
except ImportError:  # pragma: no cover
    HAS_AXELROD = False

# Strict threshold, modest trials: these tests catch gross differences and cannot
# fail by chance. The full-power run is
#   python -m research.noise_validation --noise 0.05,0.1 --trials 3000 --rounds 30
# and its results are recorded in docs/strategy-validation.md.
TRIALS = 2000
ROUNDS = 12
NOISE = 0.1
ALPHA = 1e-6


class OwnMoveMemoryTests(unittest.TestCase):
    def test_default_is_intended_and_unchanged(self):
        kwargs = dict(
            strategy_names=["WinStayLoseShift", "TitForTat"],
            rounds_per_match=20,
            repetitions=5,
            seed=4,
            execution_error_rate=0.2,
        )
        default = simulate_tournament(**kwargs)
        explicit = simulate_tournament(own_move_memory="intended", **kwargs)
        pd.testing.assert_frame_equal(default, explicit)

    def test_modes_agree_without_noise(self):
        kwargs = dict(
            strategy_names=["WinStayLoseShift", "Appeaser", "TitForTat"],
            rounds_per_match=20,
            repetitions=3,
            seed=2,
        )
        pd.testing.assert_frame_equal(
            simulate_tournament(own_move_memory="intended", **kwargs),
            simulate_tournament(own_move_memory="executed", **kwargs),
        )

    def test_modes_agree_for_strategies_that_ignore_their_own_move(self):
        kwargs = dict(
            strategy_names=["TitForTat", "BadCop", "TitForTwoTats"],
            rounds_per_match=25,
            repetitions=4,
            seed=9,
            execution_error_rate=0.2,
        )
        pd.testing.assert_frame_equal(
            simulate_tournament(own_move_memory="intended", **kwargs),
            simulate_tournament(own_move_memory="executed", **kwargs),
        )

    def test_modes_differ_for_a_strategy_that_tracks_its_own_move(self):
        kwargs = dict(
            strategy_names=["WinStayLoseShift", "TitForTat"],
            rounds_per_match=40,
            repetitions=30,
            seed=1,
            execution_error_rate=0.2,
        )
        intended = simulate_tournament(own_move_memory="intended", **kwargs)
        executed = simulate_tournament(own_move_memory="executed", **kwargs)
        self.assertFalse(intended["move_1"].equals(executed["move_1"]))

    def test_unsupported_strategies_are_refused_in_executed_mode(self):
        unsupported = [
            f().name for f in make_strategy_factories() if f().TRACKS_OWN_MOVE and not f().OBSERVES_EXECUTED
        ]
        self.assertGreaterEqual(len(unsupported), 4)
        for name in unsupported:
            with self.subTest(strategy=name):
                with self.assertRaises(ValueError):
                    simulate_tournament(
                        strategy_names=[name, "TitForTat"],
                        rounds_per_match=5,
                        repetitions=1,
                        own_move_memory="executed",
                    )

    def test_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            simulate_tournament(strategy_names=["TitForTat", "BadCop"], own_move_memory="aware")

    def test_observe_executed_replaces_remembered_move(self):
        """After an intended C that was played as D against a cooperator, WSLS wins and stays on D."""
        for cls in (WinStayLoseShift, Appeaser):
            with self.subTest(strategy=cls.__name__):
                strategy = cls(cls.__name__)
                strategy.play([])
                strategy.observe_executed("defect")
                self.assertEqual(strategy.last_move, "defect")

    def test_observe_executed_is_ignored_by_unsupported_strategies(self):
        strategy = {f().name: f() for f in make_strategy_factories()}["KeepingPeace"]
        before = strategy.__dict__.copy()
        strategy.observe_executed("defect")
        self.assertEqual(strategy.__dict__, before)

    def test_tracking_flags_are_consistent(self):
        for factory in make_strategy_factories():
            strategy = factory()
            if strategy.OBSERVES_EXECUTED:
                self.assertTrue(strategy.TRACKS_OWN_MOVE, strategy.name)
        self.assertTrue(tracks_own_move("WinStayLoseShift"))
        self.assertFalse(tracks_own_move("TitForTat"))


@unittest.skipIf(not HAS_AXELROD, "axelrod is not installed")
class AxelrodNoiseTests(unittest.TestCase):
    def test_executed_mode_matches_axelrod_under_noise(self):
        for name in ("WinStayLoseShift", "Appeaser", "ZDExtort2", "MemoryOnePlayer"):
            with self.subTest(strategy=name):
                result = compare_noise(
                    name,
                    "TitForTat",
                    NOISE,
                    trials=TRIALS,
                    rounds=ROUNDS,
                    alpha=ALPHA,
                    own_move_memory="executed",
                )
                self.assertTrue(result.passed, f"p={result.min_adjusted_p:.2e}")

    def test_intended_mode_differs_from_axelrod_under_noise(self):
        """The default model is not Axelrod's; the comparison must see that."""
        result = compare_noise(
            "WinStayLoseShift",
            "TitForTat",
            NOISE,
            trials=TRIALS * 2,
            rounds=ROUNDS,
            alpha=ALPHA,
            own_move_memory="intended",
        )
        self.assertFalse(result.passed)

    def test_strategies_that_ignore_their_own_move_match_in_both_modes(self):
        for mode in ("intended", "executed"):
            with self.subTest(mode=mode):
                result = compare_noise(
                    "TitForTat",
                    "BadCop",
                    NOISE,
                    trials=TRIALS,
                    rounds=ROUNDS,
                    alpha=ALPHA,
                    own_move_memory=mode,
                )
                self.assertTrue(result.passed)

    def test_badalternator_is_clock_based_so_it_differs_from_alternator_under_noise(self):
        """Axelrod's Alternator flips its own last executed move; BadAlternator follows the clock."""
        result = compare_noise(
            "BadAlternator",
            "TitForTat",
            NOISE,
            trials=TRIALS,
            rounds=ROUNDS,
            alpha=ALPHA,
            own_move_memory="executed",
        )
        self.assertFalse(result.passed)


if __name__ == "__main__":
    unittest.main()
