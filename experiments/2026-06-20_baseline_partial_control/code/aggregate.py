#!/usr/bin/env python3
"""Build results/aggregate.csv (SciFlow data contract) from the analysis JSONs."""
import json
import os
import csv

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")

rows = []
for N in (100, 1000):
    for mix, ens in (("A", "ER+BA+SBM"), ("B", "ER+WS+Caveman")):
        path = os.path.join(RES, f"mix{mix}_n{N}.json")
        if not os.path.isfile(path):
            continue
        a = json.load(open(path))["analysis"]

        def add(metric, value):
            rows.append(dict(mix=f"Mix {mix}", ensemble=ens, N=N, metric=metric,
                             value=round(float(value), 4)))
        for k, v in a["pearson"].items():
            add(f"pearson_{k}", v)
        add("partial_frc_ipr_given_k_k2", a["partial_frc_ipr_given_k_k2"])
        add("partial_frc_ipr_given_k_k2_C", a["partial_frc_ipr_given_k_k2_C"])
        add("triangle_dR2_over_degree", a["triangle_added_value"]["dR2"])
        add("triangle_R2_base", a["triangle_added_value"]["R2_base"])
        add("triangle_R2_full", a["triangle_added_value"]["R2_full"])

# --- within-class rows (R-S3: give tab:within_class traceable provenance) -----
# tab:within_class had no counterpart in any aggregate.csv; only the Mix A / Mix B
# metrics above were exported. These rows come from the same seeded within-class
# arrays that stats_ci_macros.py reads, so the CSV and the manuscript macros are
# the same numbers by construction.
WITHIN_CLASSES = ["Erdős-Rényi", "Barabási-Albert", "SBM", "Caveman", "Watts-Strogatz"]
for N in (100, 1000):
    for cname in WITHIN_CLASSES:
        path = os.path.join(RES, f"withinclass_{cname}_n{N}.json")
        if not os.path.isfile(path):
            continue
        a = json.load(open(path))["analysis"]

        def addw(metric, value):
            if value is None:
                return
            rows.append(dict(mix="within-class", ensemble=cname, N=N, metric=metric,
                             value=round(float(value), 4)))
        # Caveman and Watts-Strogatz at N=1000 came from the fast path
        # (fast_caveman_ws_n1000.py), which records no clustering or triangle
        # density; those files carry r and rho only. Emit what each file has.
        tv = a.get("triangle_added_value") or {}
        addw("pearson_frc_vs_ipr", a.get("pearson_frc_ipr"))
        addw("spearman_frc_vs_ipr", a.get("spearman_frc_ipr"))
        addw("pearson_degree_vs_ipr", a.get("degree_pearson"))
        addw("partial_frc_ipr_given_k_k2", a.get("partial_frc_ipr_given_k_k2"))
        addw("partial_frc_ipr_given_k_k2_C", a.get("partial_frc_ipr_given_k_k2_C"))
        addw("triangle_dR2_over_degree", tv.get("dR2"))
        addw("triangle_R2_base", tv.get("R2_base"))
        addw("triangle_R2_full", tv.get("R2_full"))
        addw("triangle_F", tv.get("F"))
        addw("triangle_p", tv.get("p"))
        addw("n_realizations", a.get("n"))

out = os.path.join(RES, "aggregate.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["mix", "ensemble", "N", "metric", "value"])
    w.writeheader()
    w.writerows(rows)
print(f"wrote {out} ({len(rows)} rows)")
