"""Figures 1 to 7 of the paper, built from research/results and one simulated payoff tensor.

Run from the repository root:  PYTHONPATH=. python paper/make_figures.py
"""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from research.rank_stability import (  # noqa: E402
    NOISE_VALIDATED_STRATEGIES,
    VALIDATED_STOCHASTIC_STRATEGIES,
    StabilityConfig,
    field_scores,
    payoff_tensor,
)

RES = "research/results"
NOISE = [0, 1, 5, 10]
plt.rcParams.update(
    {"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
)


def load(name):
    with open(f"{RES}/{name}") as handle:
        return json.load(handle)


main = [load(f"rank_stability_seed{s}.json") for s in range(5)]
sens = [load(f"sensitivity_seed{s}.json") for s in range(5)]
pool0 = load("library_pool0_replicate.json")
pool1 = load("library_pool1_replicate.json")
design_runs = [load("library_pool0_design.json"), load("library_pool0_design_seed1.json"), load("library_pool0_design_seed2.json")]


def short(name):
    return name.replace("TitForTat", "TFT").replace("Tit", "T")


# Figure 1: agreement between rankings, and field size.
tau_fields = np.array([[x["studies"][i]["baseline"]["tau_between_fields_mean"] for x in sens] for i in range(4)])
tau_split = np.array([[x["studies"][i]["matched_split_baseline"]["mean"] for x in sens] for i in range(4)])
tau_boot = np.array([[x["studies"][i]["baseline"]["bootstrap_tau_mean"] for x in sens] for i in range(4)])
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.7))
for y, label, ls, mk in (
    (tau_boot, "Whole-pool bootstrap", "--", "s"),
    (tau_split, "Same field, split halves", "-.", "^"),
    (tau_fields, "Between different fields", "-", "o"),
):
    ax.plot(NOISE, y.mean(1), ls, marker=mk, color="black", ms=4, lw=1.1, label=label)
    ax.fill_between(NOISE, y.min(1), y.max(1), color="black", alpha=0.12, lw=0)
ax.set_xlabel("Execution error rate (%)")
ax.set_ylabel("Kendall $\\tau_b$")
ax.set_ylim(0, 1.02)
ax.set_xticks(NOISE)
ax.legend(frameon=False, fontsize=7.5, loc="lower left")
ax.set_title("(a) Agreement between rankings", fontsize=9)
sizes = [6, 8, 12, 16]
for i, (study, ls, mk, label) in enumerate(((0, "-", "o", "0% noise"), (2, "--", "s", "5% noise"))):
    y = np.array([[x["studies"][study]["field_size_sweep"][j]["tau_between_fields_mean"] for x in sens] for j in range(4)])
    bx.plot(sizes, y.mean(1), ls, marker=mk, color="black", ms=4, lw=1.1, label=label)
    bx.fill_between(sizes, y.min(1), y.max(1), color="black", alpha=0.12, lw=0)
bx.set_xlabel("Field size (opponents of 20)")
bx.set_ylabel("Kendall $\\tau_b$ between fields")
bx.set_ylim(0, 1.02)
bx.set_xticks(sizes)
bx.legend(frameon=False, fontsize=7.5, loc="lower right")
bx.set_title("(b) Field size (overlap-confounded)", fontsize=9)
fig.tight_layout()
fig.savefig("paper/fig1.pdf")
plt.close(fig)

# Figure 2: payoff matrix of the 20-strategy pool, ordered by full-pool score.
pool = NOISE_VALIDATED_STRATEGIES + VALIDATED_STOCHASTIC_STRATEGIES
tensor = payoff_tensor(StabilityConfig(pool=pool, seed=0))
mean_matrix = np.nanmean(tensor, axis=0)
scores = field_scores(mean_matrix, range(len(pool)))
order = np.argsort(-scores)
ordered = mean_matrix[np.ix_(order, order)]
fig, ax = plt.subplots(figsize=(5.6, 4.9))
im = ax.imshow(ordered, cmap="Greys", vmin=0, vmax=5)
ax.set_xticks(range(len(pool)))
ax.set_yticks(range(len(pool)))
ax.set_xticklabels([short(pool[i]) for i in order], rotation=90, fontsize=6.5)
ax.set_yticklabels([short(pool[i]) for i in order], fontsize=6.5)
ax.set_xlabel("Opponent")
ax.set_ylabel("Strategy (ordered by whole-pool score, best first)")
for spine in ax.spines.values():
    spine.set_visible(False)
cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
cbar.set_label("Mean payoff per round")
fig.tight_layout()
fig.savefig("paper/fig2.pdf")
plt.close(fig)

# Figure 3: per-strategy rank percentile spread across fields (seed 0, no noise and 5% noise).
fig, axes = plt.subplots(1, 2, figsize=(6.8, 4.6), sharey=False)
for ax, idx, title in ((axes[0], 0, "0% noise"), (axes[1], 2, "5% noise")):
    rows = main[0]["studies"][idx]["results"]["per_strategy"]
    rows = sorted(rows, key=lambda r: r["mean_rank_percentile"], reverse=True)
    y = np.arange(len(rows))
    mean = np.array([r["mean_rank_percentile"] for r in rows])
    std = np.array([r["std_rank_percentile"] for r in rows])
    lo = np.array([r["min_rank_percentile"] for r in rows])
    hi = np.array([r["max_rank_percentile"] for r in rows])
    ax.hlines(y, lo, hi, color="0.6", lw=1)
    ax.hlines(y, mean - std, mean + std, color="black", lw=2.4)
    ax.plot(mean, y, "o", color="white", mec="black", ms=3.5, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([short(r["strategy"]) for r in rows], fontsize=6.5)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("Rank percentile in the field (0 = first)")
    ax.set_title(title, fontsize=9)
fig.tight_layout()
fig.savefig("paper/fig3.pdf")
plt.close(fig)


# Figure 4: three pools, between-field agreement against the same-field split-half baseline.
def band(values):
    return np.mean([v[0] for v in values]), np.mean([v[1] for v in values]), np.mean([v[2] for v in values])


def project_series():
    between, split = [], []
    for i in range(4):
        b = [(s["studies"][i]["results"]["composition"]["kendall_tau_between_fields"]) for s in main]
        between.append(band([(x["mean"], x["q05"], x["q95"]) for x in b]))
        c = [s["studies"][i]["matched_split_baseline"] for s in sens]
        split.append(band([(x["mean"], x["q05"], x["q95"]) for x in c]))
    return between, split


def library_series(data):
    between, split = [], []
    for noise in (0.0, 0.01, 0.05, 0.1):
        runs = [r for r in data["runs"] if r["noise"] == noise]
        between.append(band([(r["between_fields"]["mean"], r["between_fields"]["q05"], r["between_fields"]["q95"]) for r in runs]))
        split.append(
            band([(r["same_field_split_half"]["mean"], r["same_field_split_half"]["q05"], r["same_field_split_half"]["q95"]) for r in runs])
        )
    return between, split


fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.7), sharey=True)
for ax, (title, series) in zip(
    axes,
    [("20-strategy pool", project_series()), ("Library pool 0", library_series(pool0)), ("Library pool 1", library_series(pool1))],
):
    for values, label, ls, mk in ((series[1], "Same field, split halves", "--", "^"), (series[0], "Between different fields", "-", "o")):
        mean = np.array([v[0] for v in values])
        ax.plot(NOISE, mean, ls, marker=mk, color="black", ms=4, lw=1.1, label=label)
        ax.fill_between(NOISE, [v[1] for v in values], [v[2] for v in values], color="black", alpha=0.1, lw=0)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Execution error rate (%)")
    ax.set_xticks(NOISE)
    ax.set_ylim(-0.3, 1.02)
axes[0].set_ylabel("Kendall $\\tau_b$")
axes[0].legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig("paper/fig4.pdf")
plt.close(fig)

# Figure 5: share of strategy pairs whose order depends on the field.
fig, ax = plt.subplots(figsize=(4.4, 2.8))
proj = [np.mean([s["studies"][i]["results"]["composition"]["pairs_with_consistency_below_0.9"] / s["studies"][i]["results"]["composition"]["pairs_evaluated"] for s in main]) for i in range(4)]
ax.plot(NOISE, proj, "-", marker="o", color="black", ms=4, lw=1.1, label="20-strategy pool")
for data, label, ls, mk in ((pool0, "Library pool 0", "--", "s"), (pool1, "Library pool 1", ":", "^")):
    ys = []
    for noise in (0.0, 0.01, 0.05, 0.1):
        runs = [r for r in data["runs"] if r["noise"] == noise]
        ys.append(np.mean([r["pairs_order_depends_on_field"] / r["pairs_evaluated"] for r in runs]))
    ax.plot(NOISE, ys, ls, marker=mk, color="black", ms=4, lw=1.1, label=label)
ax.set_xlabel("Execution error rate (%)")
ax.set_ylabel("Share of strategy pairs\nwhose order depends on the field")
ax.set_xticks(NOISE)
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig("paper/fig5.pdf")
plt.close(fig)

# Figure 6: core plus disjoint extras.
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), sharey=True)
for ax, data, title in ((axes[0], pool0, "Library pool 0 (3 seeds)"), (axes[1], pool1, "Library pool 1 (3 seeds)")):
    for noise, mk, grey in ((0.0, "o", "0.0"), (0.05, "s", "0.35"), (0.1, "^", "0.6")):
        runs = [r for r in data["runs"] if r["noise"] == noise]
        extras = [row["extras"] for row in runs[0]["core_extras"]]
        between = [np.mean([r["core_extras"][k]["between_fields"]["mean"] for r in runs]) for k in range(len(extras))]
        split = [np.mean([r["core_extras"][k]["split_half_same_field"]["mean"] for r in runs]) for k in range(len(extras))]
        ax.plot(extras, between, "-", marker=mk, color=grey, ms=4, lw=1.1, label=f"{int(noise * 100)}% noise")
        ax.plot(extras, split, "--", color=grey, lw=0.8)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Different opponents $e$ per field")
    ax.set_xticks([2, 4, 8, 12, 20])
    ax.set_ylim(0.3, 1.0)
axes[0].set_ylabel("Kendall $\\tau_b$ of the core ranking")
axes[0].legend(frameon=False, fontsize=7, loc="lower left", title="solid: between fields, dashed: split halves", title_fontsize=6.5)
fig.tight_layout()
fig.savefig("paper/fig6.pdf")
plt.close(fig)

# Figure 7: match length and payoff matrix.
labels = {"rounds10": "10 rounds", "rounds50": "50 rounds", "rounds200": "200 rounds", "game-mild": "R=4", "game-weak-temptation": "T=4"}
fig, ax = plt.subplots(figsize=(5.2, 2.8))
y = np.arange(len(labels))
for noise, mk, off in ((0.0, "o", -0.12), (0.05, "s", 0.12)):
    per_seed = []
    boots = []
    for data in design_runs:
        per_seed.append({r["design"]: r["full_pool_ranking_tau_vs_base"] for r in data["runs"] if r["noise"] == noise})
        boots.append([r["whole_pool_bootstrap"]["mean"] for r in data["runs"] if r["noise"] == noise and r["design"] == "base"][0])
    mean = [np.mean([v[k] for v in per_seed]) for k in labels]
    lo = [min(v[k] for v in per_seed) for k in labels]
    hi = [max(v[k] for v in per_seed) for k in labels]
    ax.hlines(y + off, lo, hi, color="0.6", lw=1)
    ax.plot(mean, y + off, mk, color="black" if noise == 0 else "white", mec="black", ms=5, label=f"{int(noise * 100)}% noise")
    ax.axvline(np.mean(boots), color="black" if noise == 0 else "0.5", lw=0.7, ls=":")
ax.set_yticks(y)
ax.set_yticklabels(list(labels.values()))
ax.invert_yaxis()
ax.set_xlim(0.3, 1.02)
ax.set_xlabel("Kendall $\\tau_b$ with the full-pool ranking of the base design")
ax.legend(frameon=False, fontsize=7.5, loc="lower left")
fig.tight_layout()
fig.savefig("paper/fig7.pdf")
plt.close(fig)
print("ok")
