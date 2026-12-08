"""Recompute the paper's table cells from research/results and check them against paper.tex.

Run from the repository root:  python paper/audit_numbers.py
Exits 1 if a table row computed from the raw results is missing from paper/paper.tex.
"""

import json
import sys

RES = "research/results"
NOISE = (0.0, 0.01, 0.05, 0.1)


def load(name):
    with open(f"{RES}/{name}") as handle:
        return json.load(handle)


def rng(values):
    lo, hi = min(values), max(values)
    a, b = f"{lo:.2f}", f"{hi:.2f}"
    return a if a == b else f"{a}--{b}"


def pct(noise):
    return f"{int(round(noise * 100))}\\%"


def table_main():
    main = [load(f"rank_stability_seed{s}.json") for s in range(5)]
    sens = [load(f"sensitivity_seed{s}.json") for s in range(5)]
    rows = []
    for i, noise in enumerate(NOISE):
        between = [m["studies"][i]["results"]["composition"]["kendall_tau_between_fields"]["mean"] for m in main]
        boot = [m["studies"][i]["results"]["sampling_noise"]["kendall_tau_vs_point_estimate"]["mean"] for m in main]
        split = [s["studies"][i]["matched_split_baseline"]["mean"] for s in sens]
        rows.append(f"{pct(noise)} & {rng(between)} & {rng(split)} & {rng(boot)}")
    return rows


def table_library():
    p0 = load("library_pool0_replicate.json")["runs"]
    p1 = load("library_pool1_replicate.json")["runs"]
    rows = []
    for noise in NOISE:
        cells = []
        for runs in (p0, p1):
            r = [x for x in runs if x["noise"] == noise]
            cells.append(rng([x["between_fields"]["mean"] for x in r]))
            cells.append(rng([x["same_field_split_half"]["mean"] for x in r]))
        rows.append(f"{pct(noise)} & " + " & ".join(cells))
    return rows


def table_extras():
    runs = load("library_pool0_replicate.json")["runs"]
    rows = []
    for noise in (0.0, 0.05, 0.1):
        r = [x for x in runs if x["noise"] == noise]
        cells = []
        for k in range(len(r[0]["core_extras"])):
            b = sum(x["core_extras"][k]["between_fields"]["mean"] for x in r) / len(r)
            s = sum(x["core_extras"][k]["split_half_same_field"]["mean"] for x in r) / len(r)
            cells.append(f"{b:.2f} ({s:.2f})")
        rows.append(f"{pct(noise)} & " + " & ".join(cells))
    return rows


DESIGN_LABELS = (
    ("rounds10", "10 rounds"),
    ("rounds50", "50 rounds"),
    ("rounds200", "200 rounds"),
    ("game-mild", "$R=4$ (milder dilemma)"),
    ("game-weak-temptation", "$T=4$ (weaker temptation)"),
)


def table_design():
    files = ["library_pool0_design.json", "library_pool0_design_seed1.json", "library_pool0_design_seed2.json"]
    data = [load(f)["runs"] for f in files]
    rows = []
    for key, label in DESIGN_LABELS:
        cells = []
        for noise in (0.0, 0.05):
            vals = [
                x["full_pool_ranking_tau_vs_base"] for runs in data for x in runs if x["design"] == key and x["noise"] == noise
            ]
            cells.append(f"{sum(vals) / len(vals):.2f} ({rng(vals)})")
        rows.append(f"{label} & " + " & ".join(cells))
    return rows


def main():
    with open("paper/paper.tex", encoding="utf-8") as handle:
        tex = " ".join(line.strip() for line in handle)
    missing = 0
    for name, rows in (
        ("main", table_main()),
        ("library", table_library()),
        ("extras", table_extras()),
        ("design", table_design()),
    ):
        for row in rows:
            norm = " ".join(row.split())
            ok = norm in " ".join(tex.split()).replace("\\\\ ", "").replace("\\\\", "")
            print(("ok      " if ok else "MISSING ") + f"[{name}] {row}")
            missing += not ok
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
