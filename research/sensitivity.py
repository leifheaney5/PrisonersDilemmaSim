"""Sensitivity checks for the rank stability study.

Two questions the main study cannot answer by itself:

1. Does the instability depend on the size of the opponent field? The study is run
   with several field sizes on one payoff tensor.
2. Does the full-pool ranking depend on any single strategy being in the pool? Each
   strategy is removed in turn and the pool is re-ranked.

Both reuse one simulated payoff tensor per noise level. Removing a strategy slices its
row and column out of the tensor, which is exact because a match payoff does not
depend on which other strategies are in the pool.

    python -m research.sensitivity --noise 0,0.05 --out sensitivity.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from research.rank_stability import (
    NOISE_VALIDATED_STRATEGIES,
    VALIDATED_STOCHASTIC_STRATEGIES,
    StabilityConfig,
    analyze,
    field_scores,
    kendall_tau_b,
    payoff_tensor,
    sample_fields,
)

DEFAULT_POOL = NOISE_VALIDATED_STRATEGIES + VALIDATED_STOCHASTIC_STRATEGIES
DEFAULT_FIELD_SIZES = (6, 8, 12, 16)


def _summary(tensor: np.ndarray, config: StabilityConfig) -> dict[str, object]:
    result = analyze(tensor, config)
    ranking = result["full_pool_ranking"]
    return {
        "tau_between_fields_mean": result["composition"]["kendall_tau_between_fields"].get("mean"),
        "bootstrap_tau_mean": result["sampling_noise"]["kendall_tau_vs_point_estimate"].get("mean"),
        "pairs_order_depends_on_field": result["composition"]["pairs_with_consistency_below_0.9"],
        "pairs_evaluated": result["composition"]["pairs_evaluated"],
        "winner": ranking[0]["strategy"],
        "top3": [row["strategy"] for row in ranking[:3]],
    }


def field_size_sweep(
    tensor: np.ndarray, config: StabilityConfig, sizes: Sequence[int] = DEFAULT_FIELD_SIZES
) -> list[dict[str, object]]:
    rows = []
    for size in sizes:
        if size > len(config.pool):
            continue
        rows.append({"field_size": size, **_summary(tensor, replace(config, field_size=size))})
    return rows


def drop_one(tensor: np.ndarray, config: StabilityConfig) -> list[dict[str, object]]:
    rows = []
    for i, name in enumerate(config.pool):
        keep = [j for j in range(len(config.pool)) if j != i]
        sub_pool = tuple(config.pool[j] for j in keep)
        sub_config = replace(config, pool=sub_pool, field_size=min(config.field_size, len(sub_pool)))
        sub_tensor = tensor[:, keep][:, :, keep]
        rows.append({"removed": name, **_summary(sub_tensor, sub_config)})
    return rows


def matched_split_baseline(tensor: np.ndarray, config: StabilityConfig) -> dict[str, float]:
    """Sampling noise for a ranking of one field, comparable to the between-field tau.

    The between-field tau compares two rankings of different fields built from all
    repetitions. The bootstrap baseline in rank_stability ranks the whole pool, so it
    is not like for like. Here one field is ranked twice, from two disjoint random
    halves of the repetitions. Each half has half the data, so this overstates the
    sampling noise of the full-data rankings used elsewhere; it is a conservative
    reference.
    """

    reps = tensor.shape[0]
    if reps < 4:
        raise ValueError("need at least 4 repetitions to split in halves")
    rng = np.random.default_rng(config.seed + 1)
    n = len(config.pool)
    count = min(config.field_pairs, math.comb(n, config.field_size))
    fields = sample_fields(n, config.field_size, count, rng)
    taus = []
    for members in fields:
        order = rng.permutation(reps)
        half = reps // 2
        a = np.nanmean(tensor[order[:half]], axis=0)
        b = np.nanmean(tensor[order[half : 2 * half]], axis=0)
        tau = kendall_tau_b(field_scores(a, members), field_scores(b, members))
        if not np.isnan(tau):
            taus.append(tau)
    arr = np.asarray(taus)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "q05": float(np.quantile(arr, 0.05)),
        "q95": float(np.quantile(arr, 0.95)),
    }


def run(noise_levels: Sequence[float], config: StabilityConfig, sizes: Sequence[int]) -> dict[str, object]:
    studies = []
    for noise in noise_levels:
        noisy = replace(config, execution_error_rate=noise)
        noisy.validate()
        tensor = payoff_tensor(noisy)
        studies.append(
            {
                "execution_error_rate": noise,
                "baseline": _summary(tensor, noisy),
                "matched_split_baseline": matched_split_baseline(tensor, noisy),
                "field_size_sweep": field_size_sweep(tensor, noisy, sizes),
                "drop_one": drop_one(tensor, noisy),
            }
        )
    return {"config": {**config.__dict__, "pool": list(config.pool)}, "studies": studies}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--noise", default="0,0.05")
    parser.add_argument("--sizes", default=",".join(str(s) for s in DEFAULT_FIELD_SIZES))
    parser.add_argument("--pool", default=",".join(DEFAULT_POOL))
    parser.add_argument("--fields", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out")
    args = parser.parse_args(argv)

    config = StabilityConfig(
        pool=tuple(s.strip() for s in args.pool.split(",") if s.strip()),
        field_count=args.fields,
        rounds_per_match=args.rounds,
        repetitions=args.reps,
        seed=args.seed,
    )
    result = run(
        [float(x) for x in args.noise.split(",")],
        config,
        [int(x) for x in args.sizes.split(",")],
    )
    for study in result["studies"]:
        print(f"noise={study['execution_error_rate']}")
        for row in study["field_size_sweep"]:
            tau = row["tau_between_fields_mean"]
            tau_text = "n/a" if tau is None else f"{tau:.3f}"
            print(
                f"  field_size={row['field_size']:<3} tau_fields={tau_text} "
                f"bootstrap={row['bootstrap_tau_mean'] if row['bootstrap_tau_mean'] is None else round(row['bootstrap_tau_mean'], 3)} winner={row['winner']}"
            )
        split = study["matched_split_baseline"]
        print(f"  same-field split-half tau mean={split['mean']:.3f} 5%={split['q05']:.3f}")
        winners = sorted({row["winner"] for row in study["drop_one"]})
        print(f"  winners across drop-one pools: {winners}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
