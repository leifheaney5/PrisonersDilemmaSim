"""Validation of strategy implementations.

Three checks:
1. Legacy strategy names still resolve after the variant renames.
2. The class implementation and the incremental dispatcher in play_strategy
   produce identical moves for every deterministic strategy.
3. Strategies that share a definition with Axelrod-Python reproduce its moves
   exactly. Skipped when axelrod is not installed.
"""

import random
import unittest

from pages.game_logic import (
    _init_strategy_state,
    make_strategy_factories,
    play_strategy,
)
from pages.strategy_catalog import canonical_strategy_name, strategy_scorecard

ROUNDS = 120


def exhaustive_sequences(length: int = 10) -> dict[str, list[str]]:
    """Every possible opponent sequence of the given length.

    A fixed sample can miss the one pattern that distinguishes two strategies (a
    Prober bug that depended on the opponent's first three moves went unseen with
    nine sequences), so short matches are checked exhaustively.
    """

    sequences = {}
    for bits in range(2**length):
        moves = ["defect" if (bits >> i) & 1 else "cooperate" for i in range(length)]
        sequences["".join("D" if m == "defect" else "C" for m in moves)] = moves
    return sequences


def opponent_sequences() -> dict[str, list[str]]:
    sequences = {
        "all_cooperate": ["cooperate"] * ROUNDS,
        "all_defect": ["defect"] * ROUNDS,
        "alternating": ["cooperate", "defect"] * (ROUNDS // 2),
    }
    for seed in range(6):
        rng = random.Random(seed)
        sequences[f"random_{seed}"] = [rng.choice(["cooperate", "defect"]) for _ in range(ROUNDS)]
    return sequences


def dispatcher_moves(name: str, opponent: list[str]) -> list[str]:
    state = _init_strategy_state(name)
    rng_state = 12345
    moves = []
    for turn in range(len(opponent)):
        move, state, rng_state = play_strategy(name, opponent[:turn], state, rng_state)
        moves.append(move)
    return moves


def class_moves(name: str, opponent: list[str]) -> list[str]:
    factories = {factory().name: factory for factory in make_strategy_factories()}
    strategy = factories[name]()
    strategy.set_rng(random.Random(1))
    return [strategy.play(opponent[:turn]) for turn in range(len(opponent))]


class LegacyNameTests(unittest.TestCase):
    def test_renamed_strategies_keep_old_names_working(self):
        self.assertEqual(canonical_strategy_name("Gradual"), "ExtendingGradual")
        self.assertEqual(canonical_strategy_name("ForgetfulGrudger"), "RearmingGrudger")
        self.assertEqual(canonical_strategy_name("Handshake"), "HandshakeCDCC")

    def test_old_names_play_like_new_names(self):
        opponent = opponent_sequences()["random_0"]
        self.assertEqual(
            dispatcher_moves("Gradual", opponent),
            dispatcher_moves("ExtendingGradual", opponent),
        )

    def test_old_names_are_not_listed_as_strategies(self):
        listed = {factory().name for factory in make_strategy_factories()}
        for old in ("Gradual", "ForgetfulGrudger", "Handshake"):
            self.assertNotIn(old, listed)


class ImplementationEquivalenceTests(unittest.TestCase):
    """Both implementations of a deterministic strategy must agree."""

    def test_class_and_dispatcher_agree_for_deterministic_strategies(self):
        checked = 0
        for factory in make_strategy_factories():
            name = factory().name
            if not strategy_scorecard(name)["deterministic"]:
                continue
            if strategy_scorecard(name)["horizon_aware"]:
                continue
            for label, opponent in opponent_sequences().items():
                with self.subTest(strategy=name, opponent=label):
                    self.assertEqual(
                        dispatcher_moves(name, opponent),
                        class_moves(name, opponent),
                    )
            checked += 1
        self.assertGreaterEqual(checked, 15)

    def test_class_and_dispatcher_agree_on_every_short_sequence(self):
        sequences = exhaustive_sequences(8)
        for factory in make_strategy_factories():
            name = factory().name
            scorecard = strategy_scorecard(name)
            if not scorecard["deterministic"] or scorecard["horizon_aware"]:
                continue
            mismatches = [
                label
                for label, opponent in sequences.items()
                if dispatcher_moves(name, opponent) != class_moves(name, opponent)
            ]
            with self.subTest(strategy=name):
                self.assertEqual(mismatches, [], f"{name} differs on {len(mismatches)} sequences")


try:
    import axelrod as axl
except ImportError:  # pragma: no cover
    axl = None


# Strategies whose definition matches Axelrod-Python's. ExtendingGradual,
# RearmingGrudger and HandshakeCDCC are deliberately absent: they are project
# variants and differ from the library (see docs/strategy-validation.md).
AXELROD_EQUIVALENTS = {
    "MrNiceGuy": "Cooperator",
    "BadCop": "Defector",
    "TitForTat": "TitForTat",
    "SuspiciousTitForTat": "SuspiciousTitForTat",
    "TitForTwoTats": "TitFor2Tats",
    "TwoTitsForTat": "TwoTitsForTat",
    "HardTitForTat": "HardTitForTat",
    "WinStayLoseShift": "WinStayLoseShift",
    "SoftMajority": "GoByMajority",
    "HardMajority": "HardGoByMajority",
    "Prober": "Prober",
    "Appeaser": "Appeaser",
    "BadAlternator": "Alternator",
}


class ResearchPoolTests(unittest.TestCase):
    def test_research_pool_is_exactly_the_validated_strategies(self):
        from research.rank_stability import VALIDATED_STRATEGIES

        self.assertEqual(set(VALIDATED_STRATEGIES), set(AXELROD_EQUIVALENTS))


@unittest.skipIf(axl is None, "axelrod is not installed")
class AxelrodReferenceTests(unittest.TestCase):
    def test_shared_strategies_match_axelrod_on_every_short_sequence(self):
        cooperate, defect = axl.Action.C, axl.Action.D
        to_action = {"cooperate": cooperate, "defect": defect}
        sequences = exhaustive_sequences(10)
        for ours, theirs in AXELROD_EQUIVALENTS.items():
            mismatches = []
            for label, opponent in sequences.items():
                player = getattr(axl, theirs)()
                mock = axl.MockPlayer(actions=[to_action[m] for m in opponent])
                axl.Match((player, mock), turns=len(opponent)).play()
                reference = ["cooperate" if a == cooperate else "defect" for a in player.history]
                if dispatcher_moves(ours, opponent) != reference:
                    mismatches.append(label)
            with self.subTest(strategy=ours):
                self.assertEqual(mismatches, [], f"{ours} differs on {len(mismatches)} sequences, e.g. {mismatches[:3]}")

    def test_shared_strategies_reproduce_axelrod_moves(self):
        cooperate, defect = axl.Action.C, axl.Action.D
        to_action = {"cooperate": cooperate, "defect": defect}
        for ours, theirs in AXELROD_EQUIVALENTS.items():
            for label, opponent in opponent_sequences().items():
                with self.subTest(strategy=ours, opponent=label):
                    player = getattr(axl, theirs)()
                    mock = axl.MockPlayer(actions=[to_action[m] for m in opponent])
                    axl.Match((player, mock), turns=len(opponent)).play()
                    reference = ["cooperate" if a == cooperate else "defect" for a in player.history]
                    self.assertEqual(dispatcher_moves(ours, opponent), reference)


if __name__ == "__main__":
    unittest.main()
