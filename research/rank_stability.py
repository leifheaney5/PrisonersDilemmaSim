"""How stable are Iterated Prisoner's Dilemma tournament rankings?

Method
------
1. Play every ordered pair of strategies in a pool once, with many repetitions,
   and store the mean payoff per round for each repetition. This gives a
   tensor R[repetition, i, j] = payoff of strategy i against strategy j.
2. A round-robin over any subset (a "field") ranks its members by mean payoff
   against the other members. That is an average of R over the field, so any
   number of fields can be evaluated from the one tensor without replaying
   matches. tests/test_rank_stability.py checks this against the simulator.
3. Sample many random fields of a fixed size and measure how much the ranking
   of shared strategies changes between fields (composition effect).
4. Resample repetitions with replacement to measure how much the full-pool
   ranking changes from sampling noise alone (noise baseline).

Self-play is excluded, as in a standard round robin of distinct players.

Run:  python -m research.rank_stability --help
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Sequence

import numpy as np

try:
    from pages.game_logic import simulate_tournament
    from pages.version import APP_VERSION
except ImportError:  # pragma: no cover
    from game_logic import simulate_tournament  # type: ignore
    from version import APP_VERSION  # type: ignore

RESULT_SCHEMA_VERSION = 1

# Strategies verified move for move against Axelrod-Python 4.14.0
# (docs/strategy-validation.md). tests/test_rank_stability.py keeps this list
# identical to the validation test's table.
VALIDATED_STRATEGIES: tuple[str, ...] = (
    "MrNiceGuy",
    "BadCop",
    "TitForTat",
    "SuspiciousTitForTat",
    "TitForTwoTats",
    "TwoTitsForTat",
    "HardTitForTat",
    "WinStayLoseShift",
    "SoftMajority",
    "HardMajority",
    "Prober",
    "Appeaser",
    "BadAlternator",
)

# BadAlternator follows the clock, while Axelrod-Python's Alternator flips its own
# last executed move. They agree without noise and differ under it
# (docs/strategy-validation.md), so it is left out of the default pool.
NOISE_VALIDATED_STRATEGIES: tuple[str, ...] = tuple(s for s in VALIDATED_STRATEGIES if s != "BadAlternator")

# Stochastic strategies verified in distribution against Axelrod-Python, without and
# with noise. Add them to the pool with --pool for studies with sampling noise.
VALIDATED_STOCHASTIC_STRATEGIES: tuple[str, ...] = (
    "ImSoRandom",
    "GenerousTitForTat",
    "Joss",
    "MemoryOnePlayer",
    "ReactivePlayer",
    "ZDExtort2",
    "ZDGTFT2",
    "ZDEqualizer",
)

TIE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class StabilityConfig:
    pool: tuple[str, ...] = NOISE_VALIDATED_STRATEGIES
    field_size: int = 8
    field_count: int = 200
    field_pairs: int = 500
    rounds_per_match: int = 100
    repetitions: int = 20
    execution_error_rate: float = 0.0
    own_move_memory: str = "executed"
    bootstrap_resamples: int = 200
    seed: int = 0

    def validate(self) -> None:
        n = len(self.pool)
        if n < 4 or len(set(self.pool)) != n:
            raise ValueError("pool needs at least 4 distinct strategies")
        if not 4 <= self.field_size <= n:
            raise ValueError("field_size must be between 4 and the pool size")
        if not 1 <= self.field_count <= math.comb(n, self.field_size):
            raise ValueError("field_count must not exceed the number of distinct fields")
        if self.field_pairs < 1 or self.repetitions < 1 or self.rounds_per_match < 1:
            raise ValueError("field_pairs, repetitions and rounds_per_match must be positive")
        if self.bootstrap_resamples < 1:
            raise ValueError("bootstrap_resamples must be positive")
        if not 0.0 <= self.execution_error_rate <= 1.0:
            raise ValueError("execution_error_rate must be between 0 and 1")
        if self.own_move_memory not in ("intended", "executed"):
            raise ValueError("own_move_memory must be 'intended' or 'executed'")


def payoff_tensor(config: StabilityConfig) -> np.ndarray:
    """Return R with shape (repetitions, n, n); R[r, i, j] is i's payoff per round vs j.

    The diagonal is NaN because self-play is excluded.
    """

    n = len(config.pool)
    df = simulate_tournament(
        strategy_names=list(config.pool),
        rounds_per_match=config.rounds_per_match,
        repetitions=config.repetitions,
        seed=config.seed,
        horizon_known=False,
        include_self_play=False,
        execution_error_rate=config.execution_error_rate,
        own_move_memory=config.own_move_memory,
    )
    index = {name: i for i, name in enumerate(config.pool)}
    grouped = df.groupby(["repetition", "strategy_1", "strategy_2"], as_index=False).agg(
        p1=("points_1", "mean"), p2=("points_2", "mean")
    )
    tensor = np.full((config.repetitions, n, n), np.nan)
    for row in grouped.itertuples(index=False):
        i, j = index[str(row.strategy_1)], index[str(row.strategy_2)]
        tensor[int(row.repetition), i, j] = row.p1
        tensor[int(row.repetition), j, i] = row.p2
    return tensor


def field_scores(mean_matrix: np.ndarray, members: Sequence[int]) -> np.ndarray:
    """Mean payoff of each member against the other members of the field."""

    idx = np.asarray(members)
    sub = mean_matrix[np.ix_(idx, idx)]
    return np.nanmean(sub, axis=1)


def ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """Competition ranks, 1 is best. Scores within TIE_TOLERANCE share a rank."""

    return np.array([1 + int(np.sum(scores > s + TIE_TOLERANCE)) for s in scores])


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall's tau-b. Returns NaN if either input is constant."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    concordant = discordant = ties_x = ties_y = 0
    for i in range(n - 1):
        dx = np.sign(x[i + 1 :] - x[i])
        dy = np.sign(y[i + 1 :] - y[i])
        concordant += int(np.sum((dx * dy) > 0))
        discordant += int(np.sum((dx * dy) < 0))
        ties_x += int(np.sum((dx == 0) & (dy != 0)))
        ties_y += int(np.sum((dy == 0) & (dx != 0)))
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return float("nan") if denom == 0 else (concordant - discordant) / denom


def _tolerant_sign(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = a - b
    return np.where(np.abs(diff) <= TIE_TOLERANCE, 0, np.sign(diff))


def sample_fields(n: int, k: int, count: int, rng: np.random.Generator) -> list[tuple[int, ...]]:
    """Distinct random k-subsets of range(n), in sampling order."""

    seen: set[tuple[int, ...]] = set()
    fields: list[tuple[int, ...]] = []
    while len(fields) < count:
        candidate = tuple(sorted(int(i) for i in rng.choice(n, size=k, replace=False)))
        if candidate not in seen:
            seen.add(candidate)
            fields.append(candidate)
    return fields


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray([v for v in values if not math.isnan(v)], dtype=float)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "q05": float(np.quantile(arr, 0.05)),
        "q50": float(np.quantile(arr, 0.50)),
        "q95": float(np.quantile(arr, 0.95)),
    }


def analyze(tensor: np.ndarray, config: StabilityConfig) -> dict[str, object]:
    """Composition effect and sampling-noise baseline from a payoff tensor."""

    config.validate()
    n = len(config.pool)
    rng = np.random.default_rng(config.seed)
    mean_matrix = np.nanmean(tensor, axis=0)

    fields = sample_fields(n, config.field_size, config.field_count, rng)
    k = config.field_size
    score_by_field = [dict(zip(f, field_scores(mean_matrix, f))) for f in fields]

    # Per-strategy rank percentile across the fields containing it.
    per_strategy = []
    for i, name in enumerate(config.pool):
        percentiles, wins = [], 0
        for f, scores in zip(fields, score_by_field):
            if i not in scores:
                continue
            vals = np.array([scores[m] for m in f])
            rank = ranks_from_scores(vals)[f.index(i)]
            percentiles.append((rank - 1) / (k - 1))
            wins += int(rank == 1)
        per_strategy.append(
            {
                "strategy": name,
                "fields": len(percentiles),
                "mean_rank_percentile": float(np.mean(percentiles)) if percentiles else None,
                "std_rank_percentile": float(np.std(percentiles)) if percentiles else None,
                "min_rank_percentile": float(np.min(percentiles)) if percentiles else None,
                "max_rank_percentile": float(np.max(percentiles)) if percentiles else None,
                "win_rate": wins / len(percentiles) if percentiles else None,
            }
        )

    # Pairwise order consistency: how often does the same member outrank the other?
    consistencies, flips = [], 0
    for a, b in combinations(range(n), 2):
        outcomes = []
        for scores in score_by_field:
            if a in scores and b in scores:
                s = _tolerant_sign(np.array([scores[a]]), np.array([scores[b]]))[0]
                if s != 0:
                    outcomes.append(s)
        if len(outcomes) < 5:
            continue
        share = float(np.mean(np.array(outcomes) > 0))
        consistencies.append(max(share, 1 - share))
        flips += int(max(share, 1 - share) < 0.9)

    # Kendall tau between rankings from two different random fields, shared members only.
    taus = []
    attempts = 0
    while len(taus) < config.field_pairs and attempts < config.field_pairs * 20:
        attempts += 1
        i, j = rng.choice(len(fields), size=2, replace=False)
        shared = sorted(set(fields[i]) & set(fields[j]))
        if len(shared) < 4:
            continue
        taus.append(
            kendall_tau_b(
                [score_by_field[i][m] for m in shared],
                [score_by_field[j][m] for m in shared],
            )
        )

    # Sampling-noise baseline: bootstrap repetitions, rank the whole pool.
    reps = tensor.shape[0]
    point = field_scores(mean_matrix, range(n))
    boot_taus = []
    for _ in range(config.bootstrap_resamples):
        pick = rng.integers(0, reps, size=reps)
        boot = field_scores(np.nanmean(tensor[pick], axis=0), range(n))
        boot_taus.append(kendall_tau_b(point, boot))

    return {
        "composition": {
            "fields": len(fields),
            "field_size": k,
            "kendall_tau_between_fields": _quantiles(taus),
            "pairwise_order_consistency": _quantiles(consistencies),
            "pairs_with_consistency_below_0.9": flips,
            "pairs_evaluated": len(consistencies),
        },
        "sampling_noise": {
            "bootstrap_resamples": config.bootstrap_resamples,
            "kendall_tau_vs_point_estimate": _quantiles(boot_taus),
        },
        "per_strategy": per_strategy,
        "full_pool_ranking": [
            {"strategy": config.pool[i], "mean_payoff": float(point[i])}
            for i in np.argsort(-point, kind="stable")
        ],
    }


def run_study(config: StabilityConfig) -> dict[str, object]:
    config.validate()
    tensor = payoff_tensor(config)
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "app_version": APP_VERSION,
        "config": {**asdict(config), "pool": list(config.pool)},
        "results": analyze(tensor, config),
    }


def _format_summary(study: dict[str, object]) -> str:
    cfg = study["config"]
    res = study["results"]
    tau = res["composition"]["kendall_tau_between_fields"]
    base = res["sampling_noise"]["kendall_tau_vs_point_estimate"]
    cons = res["composition"]["pairwise_order_consistency"]
    lines = [
        f"noise={cfg['execution_error_rate']:<5} field_size={cfg['field_size']} fields={res['composition']['fields']}",
        f"  tau between fields   mean={tau.get('mean', float('nan')):.3f}  "
        f"5%={tau.get('q05', float('nan')):.3f}  95%={tau.get('q95', float('nan')):.3f}",
        f"  tau sampling noise   mean={base.get('mean', float('nan')):.3f}  "
        f"5%={base.get('q05', float('nan')):.3f}",
        f"  pairs whose order depends on the field (<90% consistent): "
        f"{res['composition']['pairs_with_consistency_below_0.9']} of {res['composition']['pairs_evaluated']}",
        f"  pairwise consistency mean={cons.get('mean', float('nan')):.3f}",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--noise", default="0,0.01,0.05,0.1", help="comma-separated execution error rates")
    parser.add_argument("--field-size", type=int, default=8)
    parser.add_argument("--fields", type=int, default=200)
    parser.add_argument("--field-pairs", type=int, default=500)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pool", default=",".join(NOISE_VALIDATED_STRATEGIES), help="comma-separated strategy names, or project20 for the 20-strategy pool of the paper")
    parser.add_argument(
        "--own-move-memory",
        choices=("executed", "intended"),
        default="executed",
        help="what a strategy that remembers its own move recalls under noise (default matches Axelrod-Python)",
    )
    parser.add_argument("--out", help="write full JSON results to this path")
    args = parser.parse_args(argv)
    if args.pool == "project20":
        pool = NOISE_VALIDATED_STRATEGIES + VALIDATED_STOCHASTIC_STRATEGIES
    else:
        pool = tuple(s.strip() for s in args.pool.split(",") if s.strip())

    studies = []
    for noise in (float(x) for x in args.noise.split(",")):
        config = StabilityConfig(
            pool=pool,
            field_size=args.field_size,
            field_count=args.fields,
            field_pairs=args.field_pairs,
            rounds_per_match=args.rounds,
            repetitions=args.reps,
            execution_error_rate=noise,
            own_move_memory=args.own_move_memory,
            bootstrap_resamples=args.bootstrap,
            seed=args.seed,
        )
        study = run_study(config)
        studies.append(study)
        print(_format_summary(study))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"schema_version": RESULT_SCHEMA_VERSION, "studies": studies}, handle, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
