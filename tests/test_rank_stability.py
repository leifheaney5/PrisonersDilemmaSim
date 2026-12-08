import json
import math
import os
import tempfile
import unittest

import numpy as np

from pages.game_logic import simulate_tournament
from research.rank_stability import (
    NOISE_VALIDATED_STRATEGIES,
    VALIDATED_STOCHASTIC_STRATEGIES,
    VALIDATED_STRATEGIES,
    StabilityConfig,
    analyze,
    field_scores,
    kendall_tau_b,
    main,
    payoff_tensor,
    ranks_from_scores,
    run_study,
    sample_fields,
)

SMALL_POOL = ("TitForTat", "BadCop", "MrNiceGuy", "WinStayLoseShift", "TwoTitsForTat", "Prober")


def small_config(**overrides) -> StabilityConfig:
    base = dict(
        pool=SMALL_POOL,
        field_size=4,
        field_count=10,
        field_pairs=20,
        rounds_per_match=20,
        repetitions=3,
        bootstrap_resamples=10,
        seed=3,
    )
    base.update(overrides)
    return StabilityConfig(**base)


class MatrixShortcutTests(unittest.TestCase):
    def test_field_scores_match_direct_simulation(self):
        """Scoring a field from the pairwise tensor equals replaying that field."""
        config = small_config(repetitions=2)
        mean_matrix = np.nanmean(payoff_tensor(config), axis=0)
        members = (0, 2, 3, 4)
        names = [SMALL_POOL[i] for i in members]
        direct = simulate_tournament(
            strategy_names=names,
            rounds_per_match=config.rounds_per_match,
            repetitions=2,
            seed=1,
            horizon_known=False,
            include_self_play=False,
        )
        expected = {}
        for name in names:
            as_first = direct.loc[direct["strategy_1"] == name, "points_1"]
            as_second = direct.loc[direct["strategy_2"] == name, "points_2"]
            expected[name] = float(np.concatenate([as_first, as_second]).mean())
        got = dict(zip(names, field_scores(mean_matrix, members)))
        for name in names:
            self.assertAlmostEqual(got[name], expected[name], places=9, msg=name)


class HelperTests(unittest.TestCase):
    def test_kendall_tau_known_values(self):
        self.assertAlmostEqual(kendall_tau_b([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertTrue(math.isnan(kendall_tau_b([1, 1, 1], [1, 2, 3])))

    def test_kendall_tau_handles_ties(self):
        # concordant=5, discordant=0, one tie in x only: tau-b = 5 / sqrt(5*6)
        self.assertAlmostEqual(kendall_tau_b([1, 1, 2, 3], [1, 2, 3, 4]), 5 / math.sqrt(5 * 6) , places=9)

    def test_ranks_use_competition_ranking_for_ties(self):
        ranks = ranks_from_scores(np.array([3.0, 3.0, 2.0, 1.0]))
        self.assertEqual(ranks.tolist(), [1, 1, 3, 4])

    def test_sample_fields_are_distinct_and_sized(self):
        fields = sample_fields(8, 4, 30, np.random.default_rng(0))
        self.assertEqual(len(fields), len(set(fields)))
        self.assertTrue(all(len(f) == 4 and list(f) == sorted(f) for f in fields))

    def test_validated_pool_has_no_duplicates(self):
        self.assertEqual(len(VALIDATED_STRATEGIES), len(set(VALIDATED_STRATEGIES)))

    def test_default_pool_is_validated_without_and_with_noise(self):
        self.assertNotIn("BadAlternator", NOISE_VALIDATED_STRATEGIES)
        self.assertEqual(set(NOISE_VALIDATED_STRATEGIES) | {"BadAlternator"}, set(VALIDATED_STRATEGIES))
        self.assertEqual(StabilityConfig().pool, NOISE_VALIDATED_STRATEGIES)

    def test_stochastic_pool_constants_are_real_strategies(self):
        from pages.game_logic import list_strategy_names

        for name in VALIDATED_STOCHASTIC_STRATEGIES:
            self.assertIn(name, list_strategy_names())


class ValidationTests(unittest.TestCase):
    def test_rejects_bad_configs(self):
        for overrides in (
            {"field_size": 3},
            {"field_size": 7},
            {"field_count": 10_000},
            {"execution_error_rate": 1.5},
            {"own_move_memory": "aware"},
            {"repetitions": 0},
            {"pool": ("TitForTat", "BadCop", "MrNiceGuy")},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    small_config(**overrides).validate()


class OwnMoveMemoryTests(unittest.TestCase):
    def test_default_follows_axelrod_and_is_recorded(self):
        study = run_study(small_config(execution_error_rate=0.05))
        self.assertEqual(study["config"]["own_move_memory"], "executed")

    def test_memory_model_changes_noisy_results_for_a_tracking_pool(self):
        pool = ("TitForTat", "BadCop", "MrNiceGuy", "WinStayLoseShift", "Appeaser", "TwoTitsForTat")
        executed = payoff_tensor(small_config(pool=pool, execution_error_rate=0.2, own_move_memory="executed"))
        intended = payoff_tensor(small_config(pool=pool, execution_error_rate=0.2, own_move_memory="intended"))
        self.assertFalse(np.allclose(np.nan_to_num(executed), np.nan_to_num(intended)))


class ReproducibilityTests(unittest.TestCase):
    def test_same_seed_gives_identical_results(self):
        config = small_config(execution_error_rate=0.05)
        first = json.dumps(run_study(config), sort_keys=True)
        second = json.dumps(run_study(config), sort_keys=True)
        self.assertEqual(first, second)

    def test_different_seed_changes_noisy_results(self):
        a = run_study(small_config(execution_error_rate=0.1, seed=1))
        b = run_study(small_config(execution_error_rate=0.1, seed=2))
        self.assertNotEqual(
            json.dumps(a["results"], sort_keys=True), json.dumps(b["results"], sort_keys=True)
        )

    def test_no_noise_and_deterministic_pool_has_no_sampling_noise(self):
        config = small_config(
            pool=("TitForTat", "BadCop", "MrNiceGuy", "WinStayLoseShift", "TwoTitsForTat"),
            field_count=5,
        )
        results = analyze(payoff_tensor(config), config)
        self.assertAlmostEqual(results["sampling_noise"]["kendall_tau_vs_point_estimate"]["mean"], 1.0)


class CommandLineTests(unittest.TestCase):
    def test_cli_writes_versioned_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "result.json")
            code = main(
                [
                    "--noise", "0,0.05",
                    "--pool", ",".join(SMALL_POOL),
                    "--field-size", "4",
                    "--fields", "8",
                    "--field-pairs", "10",
                    "--rounds", "15",
                    "--reps", "2",
                    "--bootstrap", "5",
                    "--out", out,
                ]
            )
            self.assertEqual(code, 0)
            with open(out, encoding="utf-8") as handle:
                data = json.load(handle)
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(len(data["studies"]), 2)
        self.assertEqual(data["studies"][1]["config"]["execution_error_rate"], 0.05)


if __name__ == "__main__":
    unittest.main()
