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
| 0% | 0.48 to 0.56 | about 0.97 |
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

Between-field agreement is below the matched baseline at every noise level, by 0.29 to 0.42 across seeds and noise levels.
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
(tau between fields 0.47 to 0.52 at 0% and 0.11 to 0.20 at 10%, versus 0.48 to 0.56 and 0.18 to 0.26
with it).

## Additional studies on Axelrod-Python pools

Run with `python -m research.extended_studies replicate|design` (results in
`research/results/library_*.json`). Pools are random samples of 50 strategies from the 224 library
strategies that do not inspect source or state, use the game payoffs, use the match length, or run
slowly (two independent draws, each with seeds 0 to 2). Matches use the
library's own engine and noise model, 100 rounds, 20 repetitions, fields of 8.

### Replication of the main result

| Noise | Between fields, pool 0 | Same-field split halves, pool 0 | Between fields, pool 1 | Split halves, pool 1 |
|---|---|---|---|---|
| 0% | 0.48 to 0.50 | 0.94 | 0.56 to 0.60 | 0.87 |
| 1% | 0.47 to 0.54 | 0.84 to 0.86 | 0.46 to 0.53 | 0.81 |
| 5% | 0.48 to 0.53 | 0.84 to 0.85 | 0.37 to 0.46 | 0.79 |
| 10% | 0.54 to 0.62 | 0.83 to 0.84 | 0.30 to 0.42 | 0.75 to 0.77 |

The field effect replicates: between-field agreement is below the matched baseline at every noise
level in both pools. The noise trend does not replicate: in the 20-strategy pool agreement fell with
noise, in library pool 0 it is flat or rises slightly, and in library pool 1 it falls. Whether noise
reduces agreement between fields depends on the pool. The gap to the baseline is 0.44 to 0.46 at 0%
and 0.23 to 0.28 at 10% in pool 0, and 0.27 to 0.46 overall in pool 1.

The leader differs by pool, seed and noise level (OmegaTFT in 8 of 12 pool-0 runs, SecondByBorufsen
in 2, EvolvedFSM16Noise05 in 2; EvolvedFSM4 without noise, SecondByMikkelson otherwise, in pool 1). Margins over second
place are 0.001 to 0.051 points per round, and removing one other strategy changed the leader in
0 to 27% of cases.

### Field size without the overlap confound (core plus disjoint extras)

A fixed core of 8 strategies is ranked in two fields that share the core and otherwise have
disjoint sets of e extra opponents. Mean tau on the core, pool 0 (3 seeds); split-half baseline for
the same field in brackets.

| Noise | e=2 | e=4 | e=8 | e=12 | e=20 |
|---|---|---|---|---|---|
| 0% | 0.73 (0.94) | 0.68 (0.94) | 0.66 (0.96) | 0.67 (0.96) | 0.70 (0.96) |
| 5% | 0.73 (0.85) | 0.66 (0.86) | 0.62 (0.87) | 0.62 (0.87) | 0.64 (0.89) |
| 10% | 0.76 (0.84) | 0.71 (0.85) | 0.65 (0.86) | 0.65 (0.87) | 0.65 (0.88) |

Changing even two of the opponents lowers agreement to about 0.73. It falls to about 0.65 by eight
and does not recover with more different opponents. In pool 1 (3 seeds) the same pattern holds and
noise lowers agreement more (0.67 to 0.76 at 0% against 0.41 to 0.64 at 10%).

### Match length and payoff matrix (pool of 49, 3 seeds)

Kendall tau between the full-pool ranking and the ranking of the base design (100 rounds, R=3, S=0,
T=5, P=1). Mean of three seeds, range in brackets. The whole-pool bootstrap for the base design is 0.99 at 0% noise and 0.96 at 5%.

| Design | 0% noise | 5% noise |
|---|---|---|
| 10 rounds | 0.41 (0.40 to 0.41) | 0.42 (0.40 to 0.43) |
| 50 rounds | 0.91 (0.90 to 0.91) | 0.88 (0.86 to 0.90) |
| 200 rounds | 0.94 (0.93 to 0.95) | 0.86 (0.85 to 0.87) |
| R=4 (milder dilemma) | 0.84 (0.84 to 0.85) | 0.53 (0.52 to 0.55) |
| T=4 (weaker temptation) | 0.91 (0.91 to 0.92) | 0.69 (0.68 to 0.70) |

ZDGTFT2 was excluded because it raises an error under the other payoff matrices. Rankings from
10-round matches share little with those from 100 rounds; 50 rounds or more are close. Changing
the payoff matrix changes the ranking more under noise than without it. The seed-to-seed range is at most 0.04.

## Limits

- The 20-strategy pool is hand-picked; the library pools are two random samples of 50 from 224 eligible strategies, not the whole library.
- One match length, one payoff matrix, one field size for the headline numbers.
- Only the full-pool winner and top 3 are examined here, not per-strategy rank spreads (those are in
  the JSON under `per_strategy`).
- Not compared to any other published method. Axelrod (1980) reports a robustness analysis of
  hypothetical alternative tournaments; its method was not read, so novelty relative to it is
  unconfirmed.
