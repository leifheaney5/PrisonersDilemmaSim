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

## Result: deliberate variants (3)

These were renamed because they differ from published strategies that carry the
old names. The old names still work as aliases.

| Current name | Old name | Difference |
|---|---|---|
| ExtendingGradual | Gradual | Defections during punishment or calming add to the outstanding punishment. Matches neither Axelrod-Python's `Gradual` nor its `OriginalGradual`. |
| RearmingGrudger | ForgetfulGrudger | Each new opponent defection restarts the ten-decision punishment, including during punishment. Axelrod-Python's version does not restart. |
| HandshakeCDCC | Handshake | Opens C-D-C-C and recognizes that opening. Axelrod-Python's `Handshake` opens C-D. |

Note on Gradual: Axelrod-Python's own `Gradual` is an update that, per its
documentation, does not reproduce the results in the paper that introduced the
strategy (Beaufils, Delahaye and Mathieu). The literature therefore has more than
one definition, and ExtendingGradual is a third.

## Not yet validated

- Stochastic strategies (Joss, GenerousTitForTat, the zero-determinant and
  memory-one strategies, StochasticPavlov). These need distribution tests, not
  move-for-move comparison.
- Strategies defined by this project with no Axelrod-Python equivalent. They have
  no external reference. Their definitions are documented in the strategy catalog.
- Noise and evolutionary dynamics. Only noise-free play is checked here.

## Implementation consistency

Each strategy exists as a class and as a branch of `play_strategy`. The tests
require both to give identical moves for every deterministic strategy.
