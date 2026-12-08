# Strategy validation

This records how the built-in strategies were checked against Axelrod-Python
(version 4.14.0). The checks run in `tests/test_strategy_validation.py`.

## Method

Each deterministic strategy plays against every possible opponent sequence of
length 10 (all 1,024 of them) with no noise, and its moves are compared with the
reference strategy's moves round by round. Checking every sequence matters: an
earlier version of this check used nine sampled sequences and missed a Prober
difference that depends on the opponent's first three moves. The same exhaustive
check, on length 8, confirms that the class and dispatcher implementations of every
deterministic strategy agree.

## Result: identical to Axelrod-Python (13)

All 13 give the same moves as the reference on all 1,024 sequences.

| This project | Axelrod-Python |
|---|---|
| MrNiceGuy | Cooperator |
| BadCop | Defector |
| TitForTat | TitForTat |
| SuspiciousTitForTat | SuspiciousTitForTat |
| TitForTwoTats | TitFor2Tats |
| TwoTitsForTat | TwoTitsForTat |
| HardTitForTat | HardTitForTat |
| WinStayLoseShift | WinStayLoseShift |
| SoftMajority | GoByMajority |
| HardMajority | HardGoByMajority |
| Prober | Prober |
| Appeaser | Appeaser |
| BadAlternator | Alternator |

Two qualifications. Prober matches only after a correction (below). BadAlternator
matches without noise but not under noise (see the noise section).

### Correction: Prober

Prober decided between exploiting and playing Tit for Tat by looking for opponent
defections in its first three rounds, including round 1. Round 1 cannot be
retaliation, because the opponent plays it at the same time as Prober's first probe.
Axelrod-Python looks at rounds 2 and 3 only. The two disagreed on the 128 of 1,024
sequences where the opponent opens with a defection and then cooperates twice, and
Prober exploited a cooperator that had merely started with a defection. This was a
bug, not a variant, and was fixed in both implementations. Results from earlier
versions of this project involving Prober against opponents that open with defection
may differ.

## Result: deliberate variants (4)

These were renamed because they differ from published strategies that carry the
old names. The old names still work as aliases.

| Current name | Old name | Difference |
|---|---|---|
| ExtendingGradual | Gradual | Defections during punishment or calming add to the outstanding punishment. Matches neither Axelrod-Python's `Gradual` nor its `OriginalGradual`. |
| RearmingGrudger | ForgetfulGrudger | Each new opponent defection restarts the ten-decision punishment, including during punishment. Axelrod-Python's version does not restart. |
| HandshakeCDCC | Handshake | Opens C-D-C-C and recognizes that opening. Axelrod-Python's `Handshake` opens C-D. |
| FlippingPavlov | StochasticPavlov | Also flips its opening move, so it opens with defection 5% of the time. Axelrod-Python's `StochasticWSLS` always opens with cooperation. Without that one flip the two are statistically indistinguishable. |

Note on Gradual: Axelrod-Python's own `Gradual` is an update that, per its
documentation, does not reproduce the results in the paper that introduced the
strategy (Beaufils, Delahaye and Mathieu). The literature therefore has more than
one definition, and ExtendingGradual is a third.

## Stochastic strategies

Move-for-move comparison does not work for random strategies, so each is compared
by distribution. Every strategy plays 5,000 independent trials of 40 rounds against
five fixed opponent sequences (always cooperate, always defect, alternating, two
random). Two things are tested: the probability of cooperating in each round
(two-proportion z-test) and the distribution of total cooperation over the match
(Kolmogorov-Smirnov). p-values are Bonferroni-adjusted over all tests in a
comparison, and a comparison passes when the smallest adjusted p is at least 0.001.
Run it with `python -m research.stochastic_validation --trials 5000 --rounds 40`.

### Matches Axelrod-Python in distribution (8)

| This project | Axelrod-Python (parameters matched to ours) |
|---|---|
| ImSoRandom | Random(p=0.5) |
| GenerousTitForTat | GTFT(p=0.1) |
| Joss | FirstByJoss(p=0.9) |
| MemoryOnePlayer | MemoryOnePlayer((0.9, 0.2, 0.8, 0.1), initial C) |
| ReactivePlayer | ReactivePlayer((0.9, 0.2)) |
| ZDExtort2 | ZDExtort2 |
| ZDGTFT2 | ZDGTFT2 |
| ZDEqualizer | ZDSet2 |

Parameters are matched to this project's defaults. The library's own defaults differ
(for example, `GTFT` forgives with probability 1/3 unless told otherwise).

### Measured differences (2)

- **FlippingPavlov vs StochasticWSLS:** the cooperation rate differs by about 5
  points in round 1 and the gap decays over later rounds. Removing the opening-move
  flip makes the two indistinguishable (adjusted p = 1.0 at 10,000 trials), so that
  flip is the only difference found.
- **ZDGTFT2 vs ZDGen2:** these are different strategies. ZDGTFT2 here is the
  ZDGTFT-2 policy (1, 1/8, 1, 1/4) of Stewart and Plotkin (2012) and matches the
  library's `ZDGTFT2`. The library's `ZDGen2` differs by up to 45 points. The project
  strategy was previously named `ZDGenerous2`, which invites confusion with `ZDGen2`.

### Class and dispatcher agree (23 of 23)

All 23 stochastic strategies give the same distributions from the batch simulator
(`random.Random`) and the web app's incremental runner (an LCG carried through the
whole tournament). A fixed seed therefore does not give identical moves in the two
engines, but it does give the same distributions.

### What these tests can and cannot show

They are necessary conditions. They detect a gap in per-round cooperation or in
total cooperation, and a 2 to 3 point difference in a single round can be inside the
noise at 5,000 trials. They do not test the full joint distribution of moves. The
unit tests use fewer trials and a stricter threshold so they cannot fail by chance;
they catch gross differences such as the 45 point ZDGen2 gap, not the 5 point
FlippingPavlov gap. The full run above is what supports the claims in this file.

## Noise

Execution noise flips the move a player actually plays. Axelrod-Python records the
flipped move in both players' histories, so a strategy remembers what it did. Here a
strategy receives only the opponent's executed history, so a strategy that remembers
its own previous move remembers what it **intended**.

The two models give different results for strategies that condition on their own last
move. Example: Win-Stay, Lose-Shift opens with cooperation and the move is flipped to
defection against a cooperator. Axelrod-Python's version sees its own defection score
5 points, counts it as a win and stays on defection. This project's version remembers
that it intended to cooperate, sees mutual cooperation, and stays on cooperation.

`simulate_tournament` takes `own_move_memory`:

- `"intended"` (the default, unchanged behavior and what the web app uses).
- `"executed"` gives strategies the move actually played, as Axelrod-Python does.
  It is supported by WinStayLoseShift, Appeaser, FlippingPavlov and MemoryOnePlayer
  and its subclasses (ReactivePlayer, ZDExtort2, ZDGTFT2, ZDEqualizer). It raises an
  error for AdaptiveBestResponse, HedgeMetaStrategy, Illuminati, KeepingPeace and
  ParkBus, which remember their own move but cannot use it yet.

The research tools default to `"executed"` so results can be compared with the
literature. The web app does not use this option.

### Method

Two noisy players play 3,000 independent matches of 30 rounds in each engine. For
each of 21 strategies with an Axelrod-Python counterpart, three or four reference
opponents were used (TitForTat, TitForTwoTats, BadCop, MrNiceGuy), and per-round
cooperation and total cooperation were compared as in the stochastic tests. Run it
with `python -m research.noise_validation --noise 0.05,0.1 --trials 3000 --rounds 30`.

### Results, noise 5% and 10%

| Model | Strategies that differ from Axelrod-Python | Largest gap |
|---|---|---|
| `executed` | BadAlternator only | 43 points |
| `intended` | WinStayLoseShift, Appeaser, ZDExtort2, BadAlternator | 11 points (WinStayLoseShift and Appeaser, 5% noise) |

- All other strategies match in both models, including TitForTat, the majority
  strategies, Prober and the stochastic strategies.
- MemoryOnePlayer, ReactivePlayer, ZDGTFT2 and ZDEqualizer also remember their own
  move but show no difference in the `intended` model at this power. ReactivePlayer
  and ZDGTFT2 ignore their own move by construction. The other two depend on it only
  weakly, so a real but small difference could be below what 3,000 trials detect.
- **BadAlternator differs in both models.** It alternates by the clock. Axelrod-Python's
  `Alternator` flips its own last executed move, so a noise flip shifts its phase.
  Without noise they are identical. BadAlternator is therefore excluded from the
  research tools' default pool, and it is not a stand-in for `Alternator` in noisy
  studies.

### Limits

Only a small set of reference opponents was used. A strategy that matches against
them could still differ against opponents that exercise other behavior. Only
execution noise is covered, not noise in what a strategy observes about the opponent.

## Not yet validated

- The 14 stochastic strategies defined by this project that have no Axelrod-Python
  equivalent. They are only checked for class and dispatcher consistency, which says
  nothing about whether they implement what their catalog entries describe.
- Deterministic strategies defined by this project with no equivalent (21).
  Their implementations are checked for class and dispatcher consistency only.
- Evolutionary dynamics (replicator and Moran). Noise is covered above for matches only.

## Implementation consistency

Each strategy exists as a class and as a branch of `play_strategy`. The tests
require both to give identical moves for every deterministic strategy, and the same
distributions for every stochastic strategy.
