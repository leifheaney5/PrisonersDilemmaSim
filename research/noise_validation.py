"""Compare this project's execution-noise model with Axelrod-Python's.

Axelrod-Python flips the action a player actually plays and records the flipped
action in both players' histories, so every strategy remembers what it did.
Here, a strategy receives only the opponent's executed history. A strategy that
remembers its own previous move therefore remembers what it *intended*, not what
was played. The two models differ for strategies that condition on their own
last move.

This module measures the difference. Two players, both noisy, play many
independent matches in each engine. For each player the per-round cooperation
rate (two-proportion z-test) and the total cooperation (Kolmogorov-Smirnov) are
compared, with Bonferroni adjustment, as in research/stochastic_validation.py.

Run:  python -m research.noise_validation --help
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

try:
    from pages.game_logic import make_strategy_factories, simulate_tournament
    from research.stochastic_validation import (
        ALPHA,
        ks_two_sample,
        normal_two_sided_p,
        two_proportion_z,
    )
except ImportError:  # pragma: no cover
    raise

SCHEMA_VERSION = 1


def axelrod_constructors() -> dict[str, Callable[[], object]]:
    """Strategies with an Axelrod-Python counterpart that matches in distribution."""

    import axelrod as axl

    return {
        "MrNiceGuy": axl.Cooperator,
        "BadCop": axl.Defector,
        "TitForTat": axl.TitForTat,
        "SuspiciousTitForTat": axl.SuspiciousTitForTat,
        "TitForTwoTats": axl.TitFor2Tats,
        "TwoTitsForTat": axl.TwoTitsForTat,
        "HardTitForTat": axl.HardTitForTat,
        "WinStayLoseShift": axl.WinStayLoseShift,
        "SoftMajority": axl.GoByMajority,
        "HardMajority": axl.HardGoByMajority,
        "Prober": axl.Prober,
        "Appeaser": axl.Appeaser,
        "BadAlternator": axl.Alternator,
        "ImSoRandom": lambda: axl.Random(p=0.5),
        "GenerousTitForTat": lambda: axl.GTFT(p=0.1),
        "Joss": lambda: axl.FirstByJoss(p=0.9),
        "MemoryOnePlayer": lambda: axl.MemoryOnePlayer(four_vector=(0.9, 0.2, 0.8, 0.1), initial=axl.Action.C),
        "ReactivePlayer": lambda: axl.ReactivePlayer(probabilities=(0.9, 0.2)),
        "ZDExtort2": axl.ZDExtort2,
        "ZDGTFT2": axl.ZDGTFT2,
        "ZDEqualizer": axl.ZDSet2,
    }


def tracks_own_move(name: str) -> bool:
    """True if the strategy remembers its own previous move (see Strategy.TRACKS_OWN_MOVE)."""

    return {f().name: f().TRACKS_OWN_MOVE for f in make_strategy_factories()}[name]


def project_match(
    a: str, b: str, noise: float, trials: int, rounds: int, seed: int, own_move_memory: str = "intended"
) -> tuple[np.ndarray, np.ndarray]:
    """Cooperation indicators (trials, rounds) for players a and b in this project."""

    df = simulate_tournament(
        strategy_names=[a, b],
        rounds_per_match=rounds,
        repetitions=trials,
        seed=seed,
        horizon_known=False,
        include_self_play=False,
        execution_error_rate=noise,
        own_move_memory=own_move_memory,
    )
    df = df.sort_values(["repetition", "round"])
    first = (df["move_1"] == "cooperate").to_numpy().reshape(trials, rounds).astype(np.int8)
    second = (df["move_2"] == "cooperate").to_numpy().reshape(trials, rounds).astype(np.int8)
    return first, second


def axelrod_match(
    ctor_a: Callable[[], object],
    ctor_b: Callable[[], object],
    noise: float,
    trials: int,
    rounds: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    import axelrod as axl

    seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, size=trials)
    first = np.zeros((trials, rounds), dtype=np.int8)
    second = np.zeros((trials, rounds), dtype=np.int8)
    for trial in range(trials):
        p, q = ctor_a(), ctor_b()
        axl.Match((p, q), turns=rounds, noise=noise, seed=int(seeds[trial])).play()
        first[trial] = [x == axl.Action.C for x in p.history]
        second[trial] = [x == axl.Action.C for x in q.history]
    return first, second


@dataclass
class NoiseComparison:
    a: str
    b: str
    noise: float
    trials: int
    rounds: int
    tests: int
    min_adjusted_p: float
    worst_player: str
    worst_round: int | None
    worst_test: str
    max_abs_gap: float
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return dict(self.__dict__)


def _compare_arrays(
    ours: tuple[np.ndarray, np.ndarray], theirs: tuple[np.ndarray, np.ndarray], names: tuple[str, str], alpha: float
) -> tuple[float, str, int | None, str, float]:
    best = (1.0, "", None, "")
    gap = 0.0
    trials, rounds = ours[0].shape
    for who, x, y in ((names[0], ours[0], theirs[0]), (names[1], ours[1], theirs[1])):
        cx, cy = x.sum(axis=0), y.sum(axis=0)
        for turn in range(rounds):
            p = normal_two_sided_p(two_proportion_z(int(cx[turn]), trials, int(cy[turn]), trials))
            gap = max(gap, abs(cx[turn] - cy[turn]) / trials)
            if p < best[0]:
                best = (p, who, turn, "per-round cooperation rate")
        ks_p = ks_two_sample(x.sum(axis=1), y.sum(axis=1))[1]
        if ks_p < best[0]:
            best = (ks_p, who, None, "total cooperation (KS)")
    return best[0], best[1], best[2], best[3], gap


def compare_noise(
    a: str,
    b: str,
    noise: float,
    *,
    trials: int,
    rounds: int,
    seed: int = 0,
    alpha: float = ALPHA,
    own_move_memory: str = "intended",
) -> NoiseComparison:
    ctors = axelrod_constructors()
    ours = project_match(a, b, noise, trials, rounds, seed, own_move_memory)
    theirs = axelrod_match(ctors[a], ctors[b], noise, trials, rounds, seed + 1)
    tests = 2 * (rounds + 1)
    p, who, turn, test, gap = _compare_arrays(ours, theirs, (a, b), alpha)
    adjusted = min(1.0, p * tests)
    return NoiseComparison(
        a=a,
        b=b,
        noise=noise,
        trials=trials,
        rounds=rounds,
        tests=tests,
        min_adjusted_p=adjusted,
        worst_player=who,
        worst_round=turn,
        worst_test=test,
        max_abs_gap=gap,
        passed=adjusted >= alpha,
    )


# Differences that were measured, explained and documented. They do not fail the run.
KNOWN_NOISE_DIFFERENCES = frozenset({"BadAlternator"})

DEFAULT_OPPONENTS = ("TitForTat", "TitForTwoTats", "BadCop", "MrNiceGuy")


def run(
    *,
    noise: float,
    trials: int,
    rounds: int,
    opponents: Sequence[str] = DEFAULT_OPPONENTS,
    seed: int = 0,
    own_move_memory: str = "intended",
) -> dict[str, object]:
    """Compare every mapped strategy against reference opponents that ignore their own history."""

    rows = []
    for name in axelrod_constructors():
        for opponent in opponents:
            if opponent == name:
                continue
            try:
                c = compare_noise(
                    name, opponent, noise, trials=trials, rounds=rounds, seed=seed, own_move_memory=own_move_memory
                )
            except ValueError:  # strategy does not support own_move_memory="executed"
                continue
            rows.append({**c.to_dict(), "tracks_own_move": tracks_own_move(name)})
    return {
        "schema_version": SCHEMA_VERSION,
        "alpha": ALPHA,
        "noise": noise,
        "own_move_memory": own_move_memory,
        "trials": trials,
        "rounds": rounds,
        "rows": rows,
    }


def _summarize(report: dict[str, object]) -> str:
    rows = report["rows"]
    lines = [
        f"noise={report['noise']}  own_move_memory={report['own_move_memory']}  "
        f"trials={report['trials']}  rounds={report['rounds']}  alpha={report['alpha']}"
    ]
    by_strategy: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_strategy.setdefault(row["a"], []).append(row)
    for name, group in by_strategy.items():
        diffs = [r for r in group if not r["passed"]]
        worst = max(group, key=lambda r: r["max_abs_gap"])
        tag = "tracks own move" if group[0]["tracks_own_move"] else "opponent history only"
        lines.append(
            f"  {'DIFF' if diffs else 'PASS'}  {name:20s} {len(diffs)}/{len(group)} opponents differ  "
            f"max gap={worst['max_abs_gap']:.3f} (vs {worst['b']})  [{tag}]"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--noise", default="0.05", help="comma-separated execution error rates")
    parser.add_argument("--trials", type=int, default=3000)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory", default="intended,executed", help="own_move_memory modes to run")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    reports = []
    for level in (float(x) for x in args.noise.split(",")):
        for mode in args.memory.split(","):
            report = run(noise=level, trials=args.trials, rounds=args.rounds, seed=args.seed, own_move_memory=mode)
            reports.append(report)
            print(_summarize(report))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"schema_version": SCHEMA_VERSION, "reports": reports}, handle, indent=2)
        print(f"wrote {args.out}")
    # Only the executed model is expected to match Axelrod-Python.
    unexpected = [
        row
        for report in reports
        if report["own_move_memory"] == "executed"
        for row in report["rows"]
        if not row["passed"] and row["a"] not in KNOWN_NOISE_DIFFERENCES
    ]
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
