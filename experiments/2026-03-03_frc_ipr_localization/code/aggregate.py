#!/usr/bin/env python3
"""
Build results/aggregate.csv (the manuscript data contract) from the validated
JSON result files. Recomputes Spearman rho from stored arrays where available;
leaves rho blank where the source JSON did not persist the frc/ipr arrays.

Run from the experiment folder:
    python code/aggregate.py
"""
import json
import os
import csv
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


rows = []  # block, network_class, N, W, p_rewire, measure, stat, value, n_points


def add(block, cls, N, W, p, measure, stat, value, n):
    rows.append(dict(block=block, network_class=cls, N=N, W=W, p_rewire=p,
                     measure=measure, stat=stat,
                     value="" if value is None else round(float(value), 4),
                     n_points="" if n is None else n))


# 1) FRC-IPR correlation across classes (Pearson stored, Spearman recomputed)
for N in (100, 1000):
    d = load(f"correlation_results_n_nodes_{N}_realizations_1000.json")
    for cls, v in d.items():
        n = len(v["frc"])
        add("correlation", cls, N, 0.5, "", "mean_ipr", "pearson_r", v["r"], n)
        add("correlation", cls, N, 0.5, "", "mean_ipr", "spearman_rho",
            spearmanr(v["frc"], v["ipr"]).correlation, n)

# 2) Watts-Strogatz transition (Pearson only; arrays not stored -> no rho)
for N in (100, 1000):
    d = load(f"ws_results_n_nodes_{N}_realizations_1000.json")
    for e in d:
        add("ws_transition", "Watts-Strogatz", N, 0.5, e["p_rewire"],
            "mean_ipr", "pearson_r", e["r"], None)

# 3) Disorder dependence (Pearson only; arrays not stored -> no rho)
for N in (100, 1000):
    d = load(f"disorder_results_n_nodes_{N}_realizations_1000.json")
    for cls, lst in d.items():
        for e in lst:
            add("disorder", cls, N, e["W"], "", "mean_ipr", "pearson_r", e["r"], None)

# 4) Baseline comparison (mixed ensemble). NOTE: this saved JSON is the STALE
#    Mar-3 run and does NOT match the manuscript Fig.4/Table.4 (Apr-1 run with
#    a degree column that was never saved). Flagged in README known-issues.
for N in (100, 1000):
    d = load(f"comparison_results_n_nodes_{N}_realizations_1000.json")
    n = len(d["frc"])
    add("baseline", "mixed(ER+BA+SBM)", N, 0.5, "", "frc_vs_ipr", "pearson_r", d["r_frc"], n)
    add("baseline", "mixed(ER+BA+SBM)", N, 0.5, "", "clustering_vs_ipr", "pearson_r", d["r_clust"], n)
    add("baseline", "mixed(ER+BA+SBM)", N, 0.5, "", "frc_vs_clustering", "pearson_r", d["r_frc_clust"], n)
    # degree_vs_ipr intentionally absent: not present in saved data (reproducibility gap)

# 5) Spectral robustness (N=1000)
d = load("spectral_robustness_n1000_r1000.json")
for cls, meas in d.items():
    for mname, mv in meas.items():
        add("spectral", cls, 1000, 0.5, "", mname, "pearson_r", mv["r"], mv["n"])

out = os.path.join(RES, "aggregate.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["block", "network_class", "N", "W",
                                      "p_rewire", "measure", "stat",
                                      "value", "n_points"])
    w.writeheader()
    w.writerows(rows)

print(f"wrote {out}  ({len(rows)} rows)")
