# Prisoner’s Dilemma Simulation

A web app for running iterated Prisoner’s Dilemma tournaments. Pick from 60
strategies, watch a round-robin play out, inspect how each strategy behaves, play a
match against one yourself, or build your own from rules. It also holds the code and
paper behind a study of how stable tournament rankings are (see [Paper](#paper)).

![Overview page](assets/screenshots/overview.png)

## Why this exists

I started this to test a range of strategies for the Prisoner's Dilemma through a
philosophical lens. The more perspectives on cooperation I looked at, the more it grew, and
I kept adding strategies and settings and checking edge cases to see the game from as many
angles as I could. I'm sharing it for anyone who likes philosophy, game theory and algorithms.

## What it does

- Live round-robin tournaments with leaderboard, score and outcome charts
- Play a match against any strategy
- Strategy profiles: behavior by round, head-to-head results, a heuristic scorecard
- A rule-based strategy builder with a decision trace
- Optional execution errors (noise) and self-play, both recorded in exported settings
- Evolution (replicator and Moran dynamics) and a robustness sweep over seeds
- CSV, PNG and PDF export; experiment settings export as versioned JSON

More detail, the strategy catalog and the route list are in [docs/features.md](docs/features.md).

![Live tournament](assets/screenshots/tournament-live.png)
![Strategy landscape](assets/screenshots/strategy-landscape.png)

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python pages/app.py
```

Then open http://127.0.0.1:8050. Dev tools and tests:

```bash
pip install -r requirements-dev.txt
ruff check pages tests research
pytest
```

Deployment on Render and the Playwright browser tests are covered in
[docs/deployment.md](docs/deployment.md).

## Paper

*How Stable Are Iterated Prisoner's Dilemma Tournament Rankings?* measures how far
rankings depend on the opponent field, execution noise, match length and the payoff
matrix.

- Source: [`paper/paper.tex`](paper/paper.tex); build with `latexmk -pdf paper.tex` in `paper/`
- Stored results: `research/results/`; write-up: [docs/rank-stability-study.md](docs/rank-stability-study.md)
- Check every table cell against the results: `python paper/audit_numbers.py` from the repo root
- Rebuild the figures: `PYTHONPATH=. python paper/make_figures.py`
- Exact commands that reproduce the results are in the paper's Reproducibility section; the
  `v1.0-paper` release matches the paper as written

The simulator also runs without the web server. For example:

```bash
python -m research.rank_stability --pool project20 --noise 0,0.01,0.05,0.1 --seed 0 --out results.json
```

Strategy implementations are checked against Axelrod-Python in
[docs/strategy-validation.md](docs/strategy-validation.md).

## References

- [Axelrod-Python](https://axelrod.readthedocs.io/en/stable/)
- Axelrod, R. (1981). The Evolution of Cooperation. *Science*. https://doi.org/10.1126/science.7466396
- Press, W. H., & Dyson, F. J. (2012). Iterated Prisoner’s Dilemma contains strategies that dominate any evolutionary opponent. *PNAS*. https://doi.org/10.1073/pnas.1206569109
- Nowak, M. A. (2006). Five Rules for the Evolution of Cooperation. *Science*. https://doi.org/10.1126/science.1133755

## License and citation

[MIT](LICENSE). Citation metadata is in [CITATION.cff](CITATION.cff).
See also [SECURITY.md](SECURITY.md) and [PRIVACY.md](PRIVACY.md).
