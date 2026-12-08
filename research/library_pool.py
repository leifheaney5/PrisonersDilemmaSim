"""Payoff tensors from Axelrod-Python for pools larger than the project's validated pool.

The project's own simulator has 20 strategies that were validated against the
library. A pool of that size cannot support some questions (for example about the
size of the opponent field), so this module builds a payoff tensor with the same
shape and meaning as research.rank_stability.payoff_tensor, R[r, i, j] being the
mean per-round payoff of i against j in repetition r with the diagonal NaN, from a
random sample of library strategies. Every analysis in research.rank_stability and
research.sensitivity then applies unchanged.

Strategies that inspect or manipulate source or state, that use the game payoffs,
that use the match length, or that are slow are excluded, so that the same
strategies play under every payoff matrix and match length.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np

try:
    import axelrod as axl
except ImportError:  # pragma: no cover
    axl = None

FILTER = {
    "inspects_source": False,
    "manipulates_source": False,
    "manipulates_state": False,
    "long_run_time": False,
    "makes_use_of_game": False,
    "makes_use_of_length": False,
}

# (R, S, T, P)
GAMES = {
    "standard": (3, 0, 5, 1),
    "mild": (4, 0, 5, 1),
    "weak-temptation": (3, 0, 4, 1),
}


def _require_axelrod() -> None:
    if axl is None:
        raise RuntimeError("axelrod is not installed; pip install axelrod==4.14.0")


def eligible_strategies() -> list[type]:
    _require_axelrod()
    return sorted(axl.filtered_strategies(FILTER), key=lambda cls: cls.__name__)


def sample_pool(n: int, pool_seed: int) -> list[str]:
    """Names of n eligible library strategies, drawn without replacement."""

    eligible = eligible_strategies()
    if n > len(eligible):
        raise ValueError(f"only {len(eligible)} eligible strategies")
    chosen = random.Random(pool_seed).sample(eligible, n)
    return sorted(cls.__name__ for cls in chosen)


def compatible_with_games(names: Sequence[str], games: Sequence[tuple[int, int, int, int]]) -> list[str]:
    """Names of strategies that can play under every given payoff matrix.

    Some library strategies (certain zero-determinant policies) derive their
    probabilities from the payoffs and raise for matrices they were not built for.
    """

    _require_axelrod()
    by_name = {cls.__name__: cls for cls in axl.strategies}
    keep = []
    for name in names:
        try:
            for r, s_, t, p in games:
                game = axl.Game(r=r, s=s_, t=t, p=p)
                axl.Match((by_name[name](), axl.TitForTat()), turns=10, game=game).play()
            keep.append(name)
        except Exception:  # noqa: BLE001 - any failure means the strategy cannot play this game
            continue
    return keep


def library_tensor(
    names: Sequence[str],
    rounds: int = 100,
    repetitions: int = 20,
    noise: float = 0.0,
    seed: int = 0,
    game: tuple[int, int, int, int] = GAMES["standard"],
    processes: int = 2,
) -> np.ndarray:
    """R[r, i, j]: mean per-round payoff of names[i] against names[j] in repetition r."""

    _require_axelrod()
    by_name = {cls.__name__: cls for cls in axl.strategies}
    players = [by_name[name]() for name in names]
    r, s, t, p = game
    tournament = axl.Tournament(
        players,
        game=axl.Game(r=r, s=s, t=t, p=p),
        turns=rounds,
        repetitions=repetitions,
        noise=noise,
        seed=seed,
    )
    results = tournament.play(progress_bar=False, processes=processes)
    n = len(names)
    tensor = np.full((repetitions, n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i != j:
                tensor[:, i, j] = results.payoffs[i][j]
    return tensor
