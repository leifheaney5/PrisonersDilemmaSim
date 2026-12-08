# Prisoner’s Dilemma Simulation

**Prisoner’s Dilemma Simulation** is a public-facing web app for exploring the *Iterated* Prisoner’s Dilemma: run tournaments, inspect strategies, compare head‑to‑head behavior, and play matches yourself.

- Learn the basics: [Stanford Encyclopedia of Philosophy: Prisoner’s Dilemma](https://plato.stanford.edu/entries/prisoner-dilemma/)


## What you can do

- **Run a live tournament** (round‑robin) and watch leaderboards + timelines update in real time
- **Play a match** (you vs any strategy) and see outcomes unfold round‑by‑round
- **Explore strategy profiles** with behavior visualizations and a quick “scorecard”
- **Compare two strategies** head‑to‑head
- **Build a custom strategy** (safe rule-based controls) and test it in tournaments
- **Export results and charts** as CSV / PNG / PDF
- **Learn the game** through an interactive payoff example and short lessons on repetition, mistakes, and result interpretation

### Tournament and match views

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

### Errors, self-play and the Classic format

Tournaments and human matches can add reproducible execution errors. The simulator
records both the intended and the executed move. Live tournaments can also include
self-play. The defaults are labeled the **Classic IPD format**; turning on self-play or a
non-zero error probability shows an **Experimental variant** notice. Both variants keep the
same two actions and payoff matrix, and both are saved in exported settings.

### Strategy Lab (experimental extensions)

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

## How the simulation works (quick)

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
`FlippingPavlov`, and `ZDGenerous2` is now `ZDGTFT2`. The old names still work. See [docs/strategy-validation.md](docs/strategy-validation.md) for how
strategies were checked against Axelrod-Python.

The similarly named retaliation strategies intentionally differ:

| Strategy | Rule |
|---|---|
| **TitForTwoTats** | Defect only after two consecutive opponent defections |
| **TwoTitsForTat** | Defect when the opponent defected in either of the previous two rounds |
| **HardTitForTat** | Defect when the opponent defected in any of the previous three rounds |
| **ExtendingGradual** | Add increasingly long punishments after successive defections, then cooperate twice to calm the interaction |

### Research tooling

`research/` holds the code behind the paper in `paper/`. `research/rank_stability.py`
measures how much tournament rankings change with the field of opponents and with
execution noise. It needs no web server:

```
python -m research.rank_stability --pool project20 --noise 0,0.01,0.05,0.1 --seed 0 --out results.json
```

It plays each pair of strategies once with many repetitions, then scores any number of
sampled fields from that pairwise table. By default it uses only the strategies verified
against Axelrod-Python (see [docs/strategy-validation.md](docs/strategy-validation.md)).
Runs are fully determined by `--seed`, and the JSON output records the configuration.
Under noise, a strategy that remembers its own previous move can remember the move it
intended or the move actually played. `--own-move-memory executed` (the default here)
matches Axelrod-Python. The web app uses the intended-move model. See the noise section
of the validation document.

SoftMajority cooperates on tied histories, including the opening move;
HardMajority defects on ties. Strategy profile pages show whether a policy is
deterministic or stochastic, reactive or scheduled, and how much memory it uses.

### Strategy configuration and reproducibility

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

## Paper

The repository includes a paper, *How Stable Are Iterated Prisoner's Dilemma Tournament
Rankings?*, which measures how far tournament rankings depend on the opponent field,
execution noise, match length and the payoff matrix.

- Source: [`paper/paper.tex`](paper/paper.tex). Build with `latexmk -pdf paper.tex` inside `paper/`.
- Stored results: `research/results/`. Study write-up: [docs/rank-stability-study.md](docs/rank-stability-study.md).
- Every table cell can be checked against the stored results:
  `python paper/audit_numbers.py` from the repository root.
- Figures: `PYTHONPATH=. python paper/make_figures.py`.
- Exact commands that reproduce the results are listed in the paper's Reproducibility section.
  The release tagged `v1.0-paper` matches the paper as written.

## Run locally

### 1) Install dependencies

This project uses Python + Dash. Install dependencies from the repo root:

```bash
pip install -r requirements.txt
```

### 2) Start the app

From the repo root:

```bash
python pages/app.py
```

Then open:

- `http://127.0.0.1:8050/`

## Deploy on Render

This repo is set up for Render with `render.yaml`.

- **Build command**: `pip install -r requirements.txt`
- **Start command**: `gunicorn pages.app:server --bind 0.0.0.0:$PORT`

In the Render dashboard, create a new **Web Service** from this repo. Render will detect `render.yaml` automatically (or you can paste the build/start commands manually).

The Render blueprint uses `/health/ready` for deployment health checks and declares
the production environment and Python runtime. `/version` also reports the public
environment label, commit SHA when supplied by the host, and deployment timestamp.
Security and privacy reporting guidance is available in `SECURITY.md` and
`PRIVACY.md`. The PayPal SDK loads only when the donation page is opened.
The web process also applies a request-size ceiling, request identifiers, and a
small per-process submission limit for robustness and evolution callbacks. This is
an initial public-preview safeguard; a shared Redis-backed limiter and background
worker remain required before increasing public experiment workloads.

CI also runs Playwright smoke tests against a real Gunicorn-hosted Dash process in
desktop and mobile Chromium viewports. The suite covers public routes, Learn page
interaction, the 60-strategy landscape, primary experiment modes, service health,
and response security headers. Failure screenshots, video, traces, and the HTML
report are retained as workflow artifacts.

To run the browser suite locally after installing Node.js:

```bash
npm install --ignore-scripts
npx playwright install chromium
npm run test:e2e
```

Playwright starts a one-worker Gunicorn process automatically unless
`E2E_BASE_URL` points to an existing staging deployment.

## Screenshots

<img width="2348" height="1237" alt="firefox_O8TFtVMfpL" src="https://github.com/user-attachments/assets/784ce6c9-016f-4d00-9cbd-941c246b9f3c" />
<img width="2345" height="1230" alt="firefox_8S6U49I7b4" src="https://github.com/user-attachments/assets/09b8134b-9ddd-427c-8d0b-67071d74247c" />
<img width="2349" height="1158" alt="firefox_arKULWTOkB" src="https://github.com/user-attachments/assets/cabf8873-a6bd-418f-8891-255b5a90033f" />
<img width="2345" height="1235" alt="firefox_j566ruD900" src="https://github.com/user-attachments/assets/68c1c73e-8b3f-43cd-9cbe-24a294ce90c0" />
<img width="2347" height="1232" alt="firefox_ygMpUqeHqO" src="https://github.com/user-attachments/assets/4255c2af-bdf8-4b16-9f1b-866dd4fab99e" />

## Resources
- [Axelrod-Python (Iterated Prisoner’s Dilemma library)](https://axelrod.readthedocs.io/en/stable/)
- Axelrod, R. (1981). *The Evolution of Cooperation*. Science. https://doi.org/10.1126/science.7466396
- Nowak, M. A. (2006). *Five Rules for the Evolution of Cooperation*. Science. https://doi.org/10.1126/science.1133755
- Press, W. H., & Dyson, F. J. (2012). *Iterated Prisoner’s Dilemma contains strategies that dominate any evolutionary opponent*. PNAS. https://doi.org/10.1073/pnas.1206569109

## Repo notes
- Generated artifacts (e.g., Python `__pycache__`) are intentionally ignored via `.gitignore`.
- Runtime and development dependencies are pinned in `requirements.txt` and
  `requirements-dev.txt` so local, CI, and hosted installations use the same versions.
- Core simulation logic lives in `pages/game_logic.py`; reusable tournament analytics
  live in `pages/analytics.py`; and Dash-independent robustness and evolution result
  presentation lives in `pages/experiment_views.py`. The Dash UI and callback
  registration remain in `pages/app.py` while the larger layout/callback refactor
  continues incrementally.

## License and citation

Released under the [MIT License](LICENSE). To cite the software or the paper, use the
metadata in [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button reads it).
