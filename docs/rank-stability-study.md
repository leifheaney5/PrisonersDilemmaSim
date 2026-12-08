# Rank stability study: results and limits

Reproduce with:

    python -m research.rank_stability --pool <20 names> --noise 0,0.01,0.05,0.1 --seed N
    python -m research.sensitivity --noise 0,0.05 --seed N

Raw output is in `research/results/` (`rank_stability_seed0-4.json`, `sensitivity_seed0-2.json`).
Everything below is for one pool: the 12 noise-validated deterministic strategies plus the 8
validated stochastic ones (20 strategies), `own_move_memory="executed"`, 100 rounds per match, 20
repetitions, 200 sampled fields of 8 opponents. These are results about this pool, not about the
space of strategies.

## Main result (5 seeds)

| Noise | Tau between fields | Bootstrap tau (sampling noise) |
|---|---|---|
| 0% | 0.48 to 0.57 | about 0.97 |
| 1% | 0.44 to 0.51 | about 0.95 |
| 5% | 0.30 to 0.38 | about 0.91 |
| 10% | 0.18 to 0.26 | about 0.85 |

Tau between fields is Kendall tau-b between the rankings two random fields produce, computed on the
members they share (at least 4). The bootstrap tau compares the full-pool ranking to rankings from
resampled repetitions. The opponent field moves the ranking much more than sampling noise does, and
noise widens the gap. The seed changes tau by 0.07 to 0.09 at each noise level.

## Field size (seed 0, 20-strategy pool)

| Noise | Size 6 | Size 8 | Size 12 | Size 16 |
|---|---|---|---|---|
| 0% | 0.609 | 0.565 | 0.702 | 0.829 |
| 5% | 0.393 | 0.334 | 0.475 | 0.715 |

Do not read this as "bigger fields are more stable". Tau is taken on shared members, and two fields
of 16 drawn from 20 necessarily share at least 12 strategies, so overlap raises tau by construction.
Size 6 above size 8 is also an overlap effect. A fair comparison needs a pool much larger than the
largest field. Field size 4 produced no usable pairs (fewer than 4 shared members) in this pool.

## Drop-one

SoftMajority is first in the full-pool ranking at every noise level in all five seeds. Removing any
other single strategy leaves SoftMajority first. Removing SoftMajority makes ZDGTFT2 first in all
three sensitivity seeds at 0% and 5% noise. So the identity of the winner depends on SoftMajority
being in the pool; the broader instability results do not (tau between fields without it was
0.23 to 0.52 versus 0.33 to 0.57 with it, same seeds).

## Limits

- 20 hand-picked strategies. A sample from a large library would support wider claims.
- One match length, one payoff matrix, one field size for the headline numbers.
- Only the full-pool winner and top 3 are examined here, not per-strategy rank spreads (those are in
  the JSON under `per_strategy`).
- Not compared to any other published method. Axelrod (1980) reports a robustness analysis of
  hypothetical alternative tournaments; its method was not read, so novelty relative to it is
  unconfirmed.
