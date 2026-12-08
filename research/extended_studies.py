"""Additional rank stability studies on library pools.

1. replicate: the main study (agreement between fields, the same-field split-half
   baseline, sensitivity of the leader to removing a strategy) on a random sample
   of Axelrod-Python strategies, for several noise levels and seeds.
2. core-extras: a field-size design without the overlap confound of
   research.sensitivity.field_size_sweep. A fixed number m of "core" strategies is
   ranked in two fields, each the core plus a different, disjoint set of e extra
   opponents. Only the extras differ, so agreement measures how much the ranking
   of the core depends on e opponents.
3. design: how the full-pool ranking changes with the match length and the payoff
   matrix, as Kendall tau between the full-pool rankings of two designs.

    python -m research.extended_studies replicate --n 50 --pool-seed 0 --out out.json
    python -m research.extended_studies design --n 50 --pool-seed 0 --out design.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Sequence

import numpy as np

from research.library_pool import GAMES, compatible_with_games, library_tensor, sample_pool
from research.rank_stability import (
    StabilityConfig,
    analyze,
    field_scores,
    kendall_tau_b,
)
from research.sensitivity import matched_split_baseline


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray([v for v in values if not np.isnan(v)])
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "q05": float(np.quantile(arr, 0.05)),
        "q95": float(np.quantile(arr, 0.95)),
    }


def full_pool_scores(tensor: np.ndarray) -> np.ndarray:
    mean_matrix = np.nanmean(tensor, axis=0)
    return field_scores(mean_matrix, range(tensor.shape[1]))


def leader_sensitivity(tensor: np.ndarray, names: Sequence[str]) -> dict[str, object]:
    """Who leads the full pool, by how much, and how often removing one strategy changes that."""

    mean_matrix = np.nanmean(tensor, axis=0)
    n = len(names)
    scores = field_scores(mean_matrix, range(n))
    order = np.argsort(-scores)
    leader = int(order[0])
    changed, replacements = [], {}
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        sub = field_scores(mean_matrix, keep)
        new = keep[int(np.argmax(sub))]
        if i != leader and new != leader:
            changed.append(names[i])
        if i == leader:
            replacements["without_leader"] = names[new]
    return {
        "leader": names[leader],
        "top3": [names[int(i)] for i in order[:3]],
        "margin_over_second": float(scores[order[0]] - scores[order[1]]),
        "other_removals_that_change_leader": changed,
        "share_of_other_removals_that_change_leader": len(changed) / (n - 1),
        **replacements,
    }


def core_extras(
    tensor: np.ndarray,
    core_size: int,
    extras: Sequence[int],
    draws: int = 500,
    seed: int = 0,
) -> list[dict[str, object]]:
    """Agreement of the core's ranking between two fields that differ only in e extra opponents.

    The baseline ranks the same field (core plus one extras set) twice from
    disjoint halves of the repetitions, restricted to the core, so it is on the
    same footing as the between-field value (it uses half the data and so
    overstates sampling noise).
    """

    reps, n, _ = tensor.shape
    if reps < 4:
        raise ValueError("need at least 4 repetitions")
    rng = np.random.default_rng(seed)
    mean_matrix = np.nanmean(tensor, axis=0)
    rows = []
    for e in extras:
        if core_size + 2 * e > n:
            continue
        between, split = [], []
        for _ in range(draws):
            perm = rng.permutation(n)
            core = [int(i) for i in perm[:core_size]]
            first = [int(i) for i in perm[core_size : core_size + e]]
            second = [int(i) for i in perm[core_size + e : core_size + 2 * e]]
            field_a = core + first
            field_b = core + second
            score_a = field_scores(mean_matrix, field_a)[:core_size]
            score_b = field_scores(mean_matrix, field_b)[:core_size]
            between.append(kendall_tau_b(score_a, score_b))
            order = rng.permutation(reps)
            half = reps // 2
            m1 = np.nanmean(tensor[order[:half]], axis=0)
            m2 = np.nanmean(tensor[order[half : 2 * half]], axis=0)
            split.append(
                kendall_tau_b(
                    field_scores(m1, field_a)[:core_size],
                    field_scores(m2, field_a)[:core_size],
                )
            )
        rows.append(
            {
                "extras": e,
                "core_size": core_size,
                "between_fields": _quantiles(between),
                "split_half_same_field": _quantiles(split),
            }
        )
    return rows


def pool_summary(
    tensor: np.ndarray,
    names: Sequence[str],
    field_size: int = 8,
    seed: int = 0,
    core_size: int = 8,
    extras: Sequence[int] = (2, 4, 8, 12, 20),
) -> dict[str, object]:
    config = StabilityConfig(
        pool=tuple(names),
        field_size=field_size,
        repetitions=tensor.shape[0],
        seed=seed,
    )
    result = analyze(tensor, config)
    comp = result["composition"]
    return {
        "between_fields": comp["kendall_tau_between_fields"],
        "pairs_order_depends_on_field": comp["pairs_with_consistency_below_0.9"],
        "pairs_evaluated": comp["pairs_evaluated"],
        "whole_pool_bootstrap": result["sampling_noise"]["kendall_tau_vs_point_estimate"],
        "same_field_split_half": matched_split_baseline(tensor, config),
        "leader": leader_sensitivity(tensor, names),
        "core_extras": core_extras(tensor, core_size, extras, seed=seed),
    }


def ranking_agreement(tensor_a: np.ndarray, tensor_b: np.ndarray) -> float:
    """Kendall tau between the full-pool rankings from two designs."""

    return kendall_tau_b(full_pool_scores(tensor_a), full_pool_scores(tensor_b))


def _pool_tag(names: Sequence[str]) -> str:
    return hashlib.md5(",".join(names).encode()).hexdigest()[:8]


def _cached_tensor(cache: str | None, key: str, **kwargs) -> np.ndarray:
    path = os.path.join(cache, key + ".npy") if cache else None
    if path and os.path.exists(path):
        return np.load(path)
    tensor = library_tensor(**kwargs)
    if path:
        os.makedirs(cache, exist_ok=True)
        np.save(path, tensor)
    return tensor


def replicate(
    names: Sequence[str],
    noise_levels: Sequence[float],
    seeds: Sequence[int],
    rounds: int = 100,
    repetitions: int = 20,
    cache: str | None = None,
) -> list[dict[str, object]]:
    runs = []
    for seed in seeds:
        for noise in noise_levels:
            tensor = _cached_tensor(
                cache,
                f"pool{len(names)}_{_pool_tag(names)}_r{rounds}_n{noise}_s{seed}",
                names=names,
                rounds=rounds,
                repetitions=repetitions,
                noise=noise,
                seed=seed,
            )
            runs.append({"noise": noise, "seed": seed, **pool_summary(tensor, names, seed=seed)})
            print(f"done noise={noise} seed={seed}", flush=True)
    return runs


def design(
    names: Sequence[str],
    noise_levels: Sequence[float],
    seed: int = 0,
    repetitions: int = 20,
    cache: str | None = None,
) -> list[dict[str, object]]:
    names = compatible_with_games(names, list(GAMES.values()))
    designs = [("base", 100, "standard")]
    designs += [(f"rounds{r}", r, "standard") for r in (10, 50, 200)]
    designs += [(f"game-{g}", 100, g) for g in ("mild", "weak-temptation")]
    runs = []
    for noise in noise_levels:
        tensors = {}
        for label, rounds, game in designs:
            tensors[label] = _cached_tensor(
                cache,
                f"design_{_pool_tag(names)}_{label}_n{noise}_s{seed}",
                names=names,
                rounds=rounds,
                repetitions=repetitions,
                noise=noise,
                seed=seed,
                game=GAMES[game],
            )
        for label, rounds, game in designs:
            summary = pool_summary(tensors[label], names, seed=seed)
            runs.append(
                {
                    "noise": noise,
                    "design": label,
                    "rounds": rounds,
                    "game": game,
                    "full_pool_ranking_tau_vs_base": ranking_agreement(tensors["base"], tensors[label]),
                    **summary,
                }
            )
            print(f"done noise={noise} design={label}", flush=True)
    return runs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("replicate", "design"):
        p = sub.add_parser(name)
        p.add_argument("--n", type=int, default=50, help="pool size")
        p.add_argument("--pool-seed", type=int, default=0)
        p.add_argument("--noise", default="0,0.01,0.05,0.1" if name == "replicate" else "0,0.05")
        p.add_argument("--seeds", default="0,1,2" if name == "replicate" else "0")
        p.add_argument("--reps", type=int, default=20)
        p.add_argument("--cache", help="directory for cached payoff tensors")
        p.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    names = sample_pool(args.n, args.pool_seed)
    noise_levels = [float(x) for x in args.noise.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    if args.command == "replicate":
        runs = replicate(names, noise_levels, seeds, repetitions=args.reps, cache=args.cache)
    else:
        runs = design(names, noise_levels, seeds[0], repetitions=args.reps, cache=args.cache)
    if args.command == "design":
        names = compatible_with_games(names, list(GAMES.values()))
    payload = {"command": args.command, "pool_seed": args.pool_seed, "pool": names, "runs": runs}
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

