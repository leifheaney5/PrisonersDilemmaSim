# Strategy validation

This records how the built-in strategies were checked against Axelrod-Python
(version 4.14.0). The checks run in `tests/test_strategy_validation.py`.

## Method

Each strategy plays 120 rounds against nine fixed opponent sequences (always
cooperate, always defect, alternating, and six seeded random sequences) with no
noise. Its moves are compared with the reference strategy's moves, round by round.
Fixed sequences make the comparison exact for deterministic strategies.

## Result: identical to Axelrod-Python (13)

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

## Not yet validated

- The 14 stochastic strategies defined by this project that have no Axelrod-Python
  equivalent. They are only checked for class and dispatcher consistency, which says
  nothing about whether they implement what their catalog entries describe.
- Deterministic strategies defined by this project with no equivalent (21).
  Their implementations are checked for class and dispatcher consistency only.
- Noise and evolutionary dynamics. Only noise-free play is compared with the library.

## Implementation consistency

Each strategy exists as a class and as a branch of `play_strategy`. The tests
require both to give identical moves for every deterministic strategy, and the same
distributions for every stochastic strategy.
