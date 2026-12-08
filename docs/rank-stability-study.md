# Rank stability study: results and limits

Reproduce with:

    python -m research.rank_stability --pool <20 names> --noise 0,0.01,0.05,0.1 --seed N
    python -m research.sensitivity --noise 0,0.05 --seed N

Raw output is in `research/results/` (`rank_stability_seed0-4.json`, `sensitivity_seed0-4.json`).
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
resampled repetitions; it ranks all 20 strategies, so it is not like for like with the between-field
statistic. The like-for-like baseline is the same-field split-half tau: one field of 8 ranked twice
from disjoint halves of the repetitions (10 of 20 each, so it overstates sampling noise):

| Noise | Same field, split halves |
|---|---|
| 0% | 0.87 to 0.89 |
| 1% | 0.79 to 0.81 |
| 5% | 0.68 to 0.73 |
| 10% | 0.60 to 0.63 |

Between-field agreement is below the matched baseline at every noise level, by about 0.33 to 0.39.
The field changes the ranking beyond sampling noise, but by less than the whole-pool bootstrap alone
suggests. Noise lowers agreement within a field too. The seed changes tau by 0.07 to 0.09 at each
noise level.

## Field size (5-seed means, 20-strategy pool)

| Noise | Size 6 | Size 8 | Size 12 | Size 16 |
|---|---|---|---|---|
| 0% | 0.516 | 0.529 | 0.698 | 0.825 |
| 5% | 0.383 | 0.335 | 0.518 | 0.741 |

Do not read this as "bigger fields are more stable". Tau is taken on shared members, and two fields
of 16 drawn from 20 necessarily share at least 12 strategies, so overlap raises tau by construction.
A fair comparison needs a pool much larger than the largest field. Field size 4 produced no usable
pairs (fewer than 4 shared members) in this pool.

## Drop-one (5 seeds)

SoftMajority is first in the full-pool ranking at every noise level in all five seeds. Removing it
makes ZDGTFT2 first in 17 of the 20 seed and noise cells (GenerousTitForTat once at 1%,
TitForTwoTats and ReactivePlayer once each at 10%). Removing some other strategy also changed the
first-ranked strategy in a few cells: at 0% noise, Joss (to GenerousTitForTat) and Prober (to
TitForTwoTats) in one seed each; at 10%, TwoTitsForTat (two seeds) and HardTitForTat (one seed), in
each case to ZDGTFT2; none at 1% or 5%. So the leader's margin is narrow in some seeds and the
identity of the winner depends on who else is in the pool. This corrects an earlier three-seed note
that said no other removal changed the winner. Removing SoftMajority does not remove the field effect
(tau between fields 0.47 to 0.52 at 0% and 0.11 to 0.20 at 10%, versus 0.48 to 0.57 and 0.18 to 0.26
with it).

## Limits

- 20 hand-picked strategies. A sample from a large library would support wider claims.
- One match length, one payoff matrix, one field size for the headline numbers.
- Only the full-pool winner and top 3 are examined here, not per-strategy rank spreads (those are in
  the JSON under `per_strategy`).
- Not compared to any other published method. Axelrod (1980) reports a robustness analysis of
  hypothetical alternative tournaments; its method was not read, so novelty relative to it is
  unconfirmed.
