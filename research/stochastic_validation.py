"""Distribution tests for stochastic strategies.

Deterministic strategies are checked move for move (tests/test_strategy_validation.py).
A stochastic strategy cannot be, so this module compares distributions instead.

Each strategy plays many independent trials against a fixed opponent sequence.
Two implementations are compared on:

* the probability of cooperating in every round (two-proportion z-test), and
* the distribution of total cooperation over the match (two-sample
  Kolmogorov-Smirnov test).

Fixed opponent sequences keep every trial independent, so the tests are valid.
p-values are Bonferroni-adjusted over the rounds, sequences and tests in one
comparison. A comparison passes when no adjusted p-value falls below ALPHA.

Limits: these are necessary conditions, not proof of equal distributions. They
detect a gap in cooperation probability or in total cooperation, not every
possible difference in the joint distribution of moves. Power depends on the
trial count, which is reported with every result.

Run:  python -m research.stochastic_validation --help
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

try:
    from pages.game_logic import (
        _init_strategy_state,
        make_strategy_factories,
        play_strategy,
    )
    from pages.strategy_catalog import strategy_scorecard
except ImportError:  # pragma: no cover
    from game_logic import _init_strategy_state, make_strategy_factories, play_strategy  # type: ignore
    from strategy_catalog import strategy_scorecard  # type: ignore

ALPHA = 0.001
SCHEMA_VERSION = 1

TrialRunner = Callable[[Sequence[str], int, int], np.ndarray]


def opponent_sequences(rounds: int) -> dict[str, list[str]]:
    """Opponent behaviour to play against: constant, alternating and random."""

    sequences = {
        "all_cooperate": ["cooperate"] * rounds,
        "all_defect": ["defect"] * rounds,
        "alternating": (["cooperate", "defect"] * rounds)[:rounds],
    }
    for seed in range(2):
        rng = random.Random(100 + seed)
        sequences[f"random_{seed}"] = [rng.choice(["cooperate", "defect"]) for _ in range(rounds)]
    return sequences


# --- trial runners: each returns an array (trials, rounds) of 1 = cooperate ---


def dispatcher_runner(name: str, horizon_known: bool = False) -> TrialRunner:
    """The incremental runner used by the web app.

    The app carries one LCG state through a whole tournament, so the state is
    carried across trials here instead of being reseeded.
    """

    def run(opponent: Sequence[str], trials: int, seed: int) -> np.ndarray:
        out = np.zeros((trials, len(opponent)), dtype=np.int8)
        rng_state = seed & 0xFFFFFFFF
        for trial in range(trials):
            state = _init_strategy_state(name)
            if horizon_known and "match_total_rounds" in state:
                state["match_total_rounds"] = len(opponent)
            for turn in range(len(opponent)):
                move, state, rng_state = play_strategy(name, list(opponent[:turn]), state, rng_state)
                out[trial, turn] = move == "cooperate"
        return out

    return run


def class_runner(name: str, horizon_known: bool = False) -> TrialRunner:
    """The Strategy classes used by the batch simulator."""

    def run(opponent: Sequence[str], trials: int, seed: int) -> np.ndarray:
        factory = {f().name: f for f in make_strategy_factories()}[name]
        rng = random.Random(seed)
        out = np.zeros((trials, len(opponent)), dtype=np.int8)
        for trial in range(trials):
            strategy = factory()
            strategy.set_rng(rng)
            setter = getattr(strategy, "set_total_rounds", None)
            if horizon_known and callable(setter):
                setter(len(opponent))
            for turn in range(len(opponent)):
                out[trial, turn] = strategy.play(list(opponent[:turn])) == "cooperate"
        return out

    return run


def axelrod_runner(constructor: Callable[[], object]) -> TrialRunner:
    """An Axelrod-Python player, built fresh for every trial."""

    def run(opponent: Sequence[str], trials: int, seed: int) -> np.ndarray:
        import axelrod as axl

        seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, size=trials)
        actions = [axl.Action.C if m == "cooperate" else axl.Action.D for m in opponent]
        out = np.zeros((trials, len(opponent)), dtype=np.int8)
        for trial in range(trials):
            player = constructor()
            axl.Match(
                (player, axl.MockPlayer(actions=actions)), turns=len(actions), seed=int(seeds[trial])
            ).play()
            out[trial] = [a == axl.Action.C for a in player.history]
        return out

    return run


# --- statistics -------------------------------------------------------------


def two_proportion_z(c1: int, n1: int, c2: int, n2: int) -> float:
    pooled = (c1 + c2) / (n1 + n2)
    variance = pooled * (1 - pooled) * (1 / n1 + 1 / n2)
    if variance <= 0:
        return 0.0
    return (c1 / n1 - c2 / n2) / math.sqrt(variance)


def normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def ks_two_sample(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and asymptotic p-value."""

    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    effective_n = len(a) * len(b) / (len(a) + len(b))
    lam = (math.sqrt(effective_n) + 0.12 + 0.11 / math.sqrt(effective_n)) * d
    if lam < 1e-9:
        return d, 1.0
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return d, min(1.0, max(0.0, p))


@dataclass
class Comparison:
    label_a: str
    label_b: str
    trials: int
    rounds: int
    sequences: int
    tests: int
    min_adjusted_p: float
    worst_sequence: str
    worst_round: int | None
    worst_test: str
    max_abs_gap: float
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in self.__dict__.items()}


def compare(
    runner_a: TrialRunner,
    runner_b: TrialRunner,
    label_a: str,
    label_b: str,
    *,
    trials: int,
    rounds: int,
    seed: int = 0,
    alpha: float = ALPHA,
) -> Comparison:
    sequences = opponent_sequences(rounds)
    tests = len(sequences) * (rounds + 1)
    best = (1.0, "", None, "")  # p, sequence, round, test
    max_gap = 0.0
    for index, (seq_name, opponent) in enumerate(sequences.items()):
        a = runner_a(opponent, trials, seed + 2 * index)
        b = runner_b(opponent, trials, seed + 2 * index + 1)
        coop_a, coop_b = a.sum(axis=0), b.sum(axis=0)
        for turn in range(rounds):
            z = two_proportion_z(int(coop_a[turn]), trials, int(coop_b[turn]), trials)
            p = normal_two_sided_p(z)
            max_gap = max(max_gap, abs(coop_a[turn] - coop_b[turn]) / trials)
            if p < best[0]:
                best = (p, seq_name, turn, "per-round cooperation rate")
        _, ks_p = ks_two_sample(a.sum(axis=1), b.sum(axis=1))
        if ks_p < best[0]:
            best = (ks_p, seq_name, None, "total cooperation (KS)")
    adjusted = min(1.0, best[0] * tests)
    return Comparison(
        label_a=label_a,
        label_b=label_b,
        trials=trials,
        rounds=rounds,
        sequences=len(sequences),
        tests=tests,
        min_adjusted_p=adjusted,
        worst_sequence=best[1],
        worst_round=best[2],
        worst_test=best[3],
        max_abs_gap=max_gap,
        passed=adjusted >= alpha,
    )


# --- what to compare --------------------------------------------------------


def axelrod_references() -> dict[str, list[tuple[str, Callable[[], object]]]]:
    """Candidate Axelrod-Python counterparts for each stochastic strategy.

    Parameters are matched to this project's defaults, not to the library's.
    Every entry here is expected to pass. Differences that were measured and are
    documented live in known_differences().
    """

    import axelrod as axl

    return {
        "ImSoRandom": [("Random(p=0.5)", lambda: axl.Random(p=0.5))],
        "GenerousTitForTat": [("GTFT(p=0.1)", lambda: axl.GTFT(p=0.1))],
        "Joss": [("FirstByJoss(p=0.9)", lambda: axl.FirstByJoss(p=0.9))],
        "MemoryOnePlayer": [
            (
                "MemoryOnePlayer((0.9,0.2,0.8,0.1), C)",
                lambda: axl.MemoryOnePlayer(four_vector=(0.9, 0.2, 0.8, 0.1), initial=axl.Action.C),
            )
        ],
        "ReactivePlayer": [("ReactivePlayer((0.9,0.2))", lambda: axl.ReactivePlayer(probabilities=(0.9, 0.2)))],
        "ZDExtort2": [("ZDExtort2", lambda: axl.ZDExtort2())],
        "ZDGTFT2": [("ZDGTFT2", lambda: axl.ZDGTFT2())],
        "ZDEqualizer": [("ZDSet2", lambda: axl.ZDSet2())],
    }


def known_differences() -> dict[str, tuple[str, Callable[[], object]]]:
    """Library strategies that look like ours but were measured to differ.

    FlippingPavlov flips its opening move; Axelrod's StochasticWSLS does not
    (5 point gap in round 1). ZDGen2 is not ZDGTFT-2 (gaps up to 45 points).
    """

    import axelrod as axl

    return {
        "FlippingPavlov": ("StochasticWSLS(ep=0.05)", lambda: axl.StochasticWSLS(ep=0.05)),
        "ZDGTFT2": ("ZDGen2", lambda: axl.ZDGen2()),
    }


def stochastic_strategy_names() -> list[str]:
    return [f().name for f in make_strategy_factories() if strategy_scorecard(f().name)["stochastic"]]


def run_validation(*, trials: int, rounds: int, seed: int = 0, include_reference: bool = True) -> dict[str, object]:
    results: dict[str, list[dict[str, object]]] = {
        "implementation_consistency": [],
        "axelrod_reference": [],
        "known_differences": [],
    }
    for name in stochastic_strategy_names():
        c = compare(
            dispatcher_runner(name, horizon_known=True),
            class_runner(name, horizon_known=True),
            "dispatcher",
            "class",
            trials=trials,
            rounds=rounds,
            seed=seed,
        )
        results["implementation_consistency"].append({"strategy": name, **c.to_dict()})
    if include_reference:
        for name, candidates in axelrod_references().items():
            for label, constructor in candidates:
                c = compare(
                    class_runner(name),
                    axelrod_runner(constructor),
                    "class",
                    f"axelrod:{label}",
                    trials=trials,
                    rounds=rounds,
                    seed=seed,
                )
                results["axelrod_reference"].append({"strategy": name, **c.to_dict()})
        for name, (label, constructor) in known_differences().items():
            c = compare(
                class_runner(name),
                axelrod_runner(constructor),
                "class",
                f"axelrod:{label}",
                trials=trials,
                rounds=rounds,
                seed=seed,
            )
            results["known_differences"].append({"strategy": name, **c.to_dict()})
    return {"schema_version": SCHEMA_VERSION, "alpha": ALPHA, "trials": trials, "rounds": rounds, "results": results}


def _print(report: dict[str, object]) -> None:
    for section, rows in report["results"].items():
        print(f"\n[{section}]  trials={report['trials']} rounds={report['rounds']} alpha={report['alpha']}")
        for row in rows:
            mark = "PASS" if row["passed"] else "DIFF"
            if section == "known_differences":
                mark = "UNEXPECTED PASS" if row["passed"] else "differs (expected)"
            where = (
                f"{row['worst_test']}, {row['worst_sequence']}"
                + (f", round {row['worst_round'] + 1}" if row["worst_round"] is not None else "")
            )
            print(
                f"  {mark:18s} {row['strategy']:20s} vs {row['label_b']:36s} "
                f"adj p={row['min_adjusted_p']:.2e}  max gap={row['max_abs_gap']:.3f}  worst: {where}"
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-reference", action="store_true", help="skip Axelrod-Python comparisons")
    parser.add_argument("--out", help="write JSON results to this path")
    args = parser.parse_args(argv)
    report = run_validation(
        trials=args.trials, rounds=args.rounds, seed=args.seed, include_reference=not args.no_reference
    )
    _print(report)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"\nwrote {args.out}")
    results = report["results"]
    failed = [
        r
        for section, rows in results.items()
        for r in rows
        if (r["passed"] if section == "known_differences" else not r["passed"])
    ]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
