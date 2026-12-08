# Features and reference

Detail that used to live in the README. The app itself is described in the
[README](../README.md).

## Tournament and match views

- Live charts normalize points and moves by rounds played, so strategies that happened
  to play first are not favored while a round-robin is still in progress.
- The leaderboard comes with a written ranking that follows the selected metric
  (points, win rate, or cooperation).
- The Profiles page has a strategy landscape: each point is a strategy, positioned by how
  its cooperation changes after cooperative versus defective opponents and by how stable
  its actions are. Selecting a point opens its profile.
- A selectable pairwise matrix (payoff, cooperation, win rate, score margin, combined
  payoff, inequality, mutual outcomes, exploitation) opens a round-by-round replay.
  The Match Arena replay shows intended and executed moves, round payoffs and cumulative
  scores for any round.
- The custom builder previews unsaved rules against scripted opponents, with a decision
  trace for the base response, safety override, reputation threshold, endgame rule and noise.
- Experiment settings export to and restore from a versioned JSON file.
- The Experiment page is split into Choose, Configure, Run and Review.

## Errors, self-play and the Classic format

Tournaments and human matches can add reproducible execution errors. The simulator
records both the intended and the executed move. Live tournaments can also include
self-play. The defaults are labeled the **Classic IPD format**; turning on self-play or a
non-zero error probability shows an **Experimental variant** notice. Both variants keep the
same two actions and payoff matrix, and both are saved in exported settings.

## Strategy Lab (experimental extensions)

- **Evolution:** strategy shares change between generations. Choose deterministic
  replicator dynamics or a seeded finite-population Moran process, each with selection and
  mutation. Moran runs record integer counts and stop at a maximum number of birth-death
  events. Populations start from equal shares, seeded random shares, an invasion preset or
  editable shares. Only selected strategies are simulated.
- Completed runs are stored as versioned, JSON-safe state with a generation inspector
  (share, change, fitness, payoff, cooperation), an event log and factual highlights. They
  can be downloaded and reopened in read-only mode; imports are validated and never
  trigger a simulation.
- **Robustness:** seed sweeps with workload limits and per-seed payoff, cooperation and
  rank records. Summaries cover quartiles, rank ranges, win rates and top-three rates,
  shown as box plots and a rank heatmap, with a seed inspector and an interactive ranking
  explorer. Equal values share a competition rank. Results are descriptive and make no causal claims.

## Pages / routes

| Route | Purpose |
|------:|---------|
| `/` | Overview, background, and key concepts |
| `/learn` | Interactive introduction to incentives, repeated play, mistakes, and interpreting results |
| `/experiment` | Live tournament runner + “Play a match” + custom strategy builder |
| `/profiles` | Strategy profiles + analytics + comparisons |
| `/donate` | PayPal hosted button |
| `/explore` | Legacy deep-link (redirects to `/experiment`) |
| `/health` | Lightweight service health response |
| `/health/live` | Process liveness response for deployment monitoring |
| `/health/ready` | Readiness response covering the strategy catalog, assets, and artifact schemas |
| `/version` | App, game, and artifact schema versions |

Unknown routes display a dedicated not-found page with links back to the main
learning and experiment areas.

## How the simulation works

### Payoff matrix (per round)
Each round uses the classic payoff structure shown in-app:
- Mutual cooperation: **3, 3**
- Temptation to defect: **5, 0**
- Sucker’s payoff: **0, 5**
- Mutual defection: **1, 1**

### Tournament structure
- A **match** is two strategies playing for **N rounds**
- A **tournament** is a **round‑robin** across the selected strategies
- **Repetitions** repeat each pairing to reduce randomness and estimate typical performance

### Settings that matter
- **Rounds per match**: longer matches make “forgiveness” and “retaliation” dynamics more visible
- **Repetitions**: stabilizes results (especially with stochastic strategies)
- **Seed**: makes randomness reproducible
- **Known match length**: when enabled, strategies may know the total round count (enabling end‑game behavior)

For performance and clarity, live tournaments are capped at **10 strategies per run**.

## Built-in strategy catalog

The app includes 60 built-in strategies. They range from standard IPD baselines
to project-specific experimental policies:

- **Baselines:** MrNiceGuy (always cooperate), BadCop (always defect), ImSoRandom
- **Reciprocity:** TitForTat, SuspiciousTitForTat, GenerousTitForTat, Joss, WinStayLoseShift
- **Retaliation variants:** TitForTwoTats, TwoTitsForTat, HardTitForTat, ExtendingGradual, HoldingAGrudge, PastTrauma
- **Majority and threshold policies:** SoftMajority, HardMajority, CalculatedDefector, ForgiveButDontForget
- **Testing and adaptive heuristics:** Prober, LongTermRelationship, KeepingPeace, ParkBus, Illuminati
- **Experimental learners:** DebtCollector (repayable trust ledger), PatternHunter (transition prediction),
  EntropyBroker (recent-behavior uncertainty shield), AdaptiveBestResponse, and HedgeMetaStrategy
- **Finite punishment and recovery:** RearmingGrudger, Appeaser, Forgiver, and FlippingPavlov
- **Memory-one research policies:** ReactivePlayer, MemoryOnePlayer, ZDExtort2, ZDGTFT2, and ZDEqualizer
- **Recognition:** HandshakeCDCC, which uses a legal C-D-C-C opening sequence to identify matching copies
- **Schedules and novelty policies:** BadAlternator, RitualDefection, TripleThreat, Pattern, RandomPrime,
  Fibonacci, DefectiveFriedman, CooperativeProth, FriendlySquare, and Shootout
- **Phase and commitment policies:** Pushover, Thief, NeverSwitchUp, LosingMyMind, and DefectiveDeputy
- **Opponent classification and endgame policies:** BadJudgeOfCharacter, BadDivorce, RandomStranger,
  MarkedMan, and Lottery

Three strategies were renamed because they differ from published strategies with
the same names: `Gradual` is now `ExtendingGradual`, `ForgetfulGrudger` is now
`RearmingGrudger`, `Handshake` is now `HandshakeCDCC`, `StochasticPavlov` is now
`FlippingPavlov`, and `ZDGenerous2` is now `ZDGTFT2`. The old names still work. See [the validation notes](strategy-validation.md) for how
strategies were checked against Axelrod-Python.

The similarly named retaliation strategies intentionally differ:

| Strategy | Rule |
|---|---|
| **TitForTwoTats** | Defect only after two consecutive opponent defections |
| **TwoTitsForTat** | Defect when the opponent defected in either of the previous two rounds |
| **HardTitForTat** | Defect when the opponent defected in any of the previous three rounds |
| **ExtendingGradual** | Add increasingly long punishments after successive defections, then cooperate twice to calm the interaction |

## Strategy configuration and reproducibility

Built-in profiles, aliases, traits, and horizon-aware declarations live in
`pages/strategy_catalog.py`. New built-ins must also provide batch and incremental
implementations and parity coverage in `tests/test_strategies.py`.

Batch tournaments use a tournament-local random generator, so a seed produces
repeatable results without changing Python's process-global random state. Live
tournaments keep their random state inside the JSON-serializable tournament state,
allowing a paused experiment to resume exactly.

Custom strategies accept the following normalized fields:

| Field | Accepted value |
|---|---|
| `start_move` | `cooperate` or `defect` |
| `use_tft` | Boolean |
| `use_grudge` | Boolean |
| `response_mode` | `fixed`, `tft`, `anti_tft`, `soft_majority`, or `hard_majority` |
| `retaliation_window` | Non-negative integer |
| `threshold_enabled` | Boolean |
| `defect_rate_threshold` | Number from 0 through 1 |
| `min_history` | Non-negative integer |
| `endgame_after_turn` | Non-negative integer |
| `noise` | Number from 0 through 1 |

Unknown fields and invalid values are rejected before a tournament or human match
starts. The visual builder includes recipe starters and composes rules in an explicit
order: base response, retaliation, reputation threshold, endgame, then noise. Live
tournaments accept 2–10 strategies, with bounded round, repetition,
recent-event, and timeline settings to protect server and browser state.

SoftMajority cooperates on tied histories, including the opening move; HardMajority
defects on ties. Profile pages say whether a policy is deterministic or stochastic,
reactive or scheduled, and how much memory it uses.

## Code layout

- `pages/game_logic.py`: strategies, matches and tournaments
- `pages/analytics.py`: tournament analytics
- `pages/experiment_views.py`: robustness and evolution result presentation, independent of Dash
- `pages/app.py`: layout and callbacks (still large; splitting it is unfinished)
- `research/`: study code behind the paper; `paper/`: LaTeX source, figures, number audit
- Dependencies are pinned in `requirements.txt` and `requirements-dev.txt`
