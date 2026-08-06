#!/usr/bin/env python3
"""Stage-4 aggregation for experiment C (two-regime story).

Flattens the CORRECT result JSONs (degree-matched / strong-disorder, NOT the
contaminated c2_fss.json) into results/aggregate.csv (the manuscript data
contract) and writes results/viz_schema.json.

Rows, tagged by `analysis`:
  c1        per (class, W): within-class raw & degree-controlled correlation, <IPR>   [N=1000]
  c2strong  per (class, W): FSS exponent tau (+CI) and structural <F>,<k>; plus the
            cross-class rho/r(<F>,tau) for that W (same value across classes)        [<k> matched]
  c3        per class: mobility-edge ratio                                            [W=4]
  bw        per (class, W): curvature-bandwidth collinearity and the triangle signal
            surviving a joint control on degree and measured bandwidth               [N=1000]
"""
import csv
import json
import os
import numpy as np
from scipy.stats import spearmanr, pearsonr

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
ORDER = ["Erdős-Rényi", "Barabási-Albert", "SBM", "Caveman", "Watts-Strogatz"]


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    rows = []

    # ---- c1: disorder-resolved within-class correlation ----
    c1 = load("c1_disorder_partial.json")
    if c1:
        for c in ORDER:
            if c not in c1["classes"]:
                continue
            cd = c1["classes"][c]
            for W, rec in cd["perW"].items():
                rows.append(dict(
                    analysis="c1", graph_class=c, W=float(W), N=c1["N"],
                    frc_mean=round(cd["frc_mean_avg"], 3), k_mean=round(cd["k_mean_avg"], 3),
                    mean_ipr=round(rec["mean_ipr"], 6),
                    raw_r=round(rec["raw_r"], 4),
                    partial_r_given_deg=round(rec["partial_r_given_k_k2"], 4),
                    tau="", tau_lo="", tau_hi="", rho_F_tau="", r_F_tau="", edge_over_center=""))

    # ---- c2strong: FSS exponent + cross-class predictive correlation per W ----
    c2 = load("c2_fss_strong.json")
    if c2:
        classes = [c for c in ORDER if c in c2["classes"]]
        Ws = [float(w) for w in c2["W_list"]]
        Fvec = {c: float(np.mean(c2["classes"][c][str(Ws[0])]["frc_mean"])) for c in classes}
        rho_by_W, r_by_W = {}, {}
        for w in Ws:
            tau = np.array([c2["classes"][c][str(w)]["tau"] for c in classes])
            F = np.array([Fvec[c] for c in classes])
            rho_by_W[w] = round(float(spearmanr(F, tau)[0]), 4)
            r_by_W[w] = round(float(pearsonr(F, tau)[0]), 4)
        for c in classes:
            for w in Ws:
                rec = c2["classes"][c][str(w)]
                rows.append(dict(
                    analysis="c2strong", graph_class=c, W=w, N="",
                    frc_mean=round(Fvec[c], 3),
                    k_mean=round(float(np.mean(rec["k_mean"])), 3),
                    mean_ipr="", raw_r="", partial_r_given_deg="",
                    tau=round(rec["tau"], 4),
                    tau_lo=round(rec["tau_ci"][0], 4), tau_hi=round(rec["tau_ci"][1], 4),
                    rho_F_tau=rho_by_W[w], r_F_tau=r_by_W[w], edge_over_center=""))

    # ---- c3: mobility edge ----
    c3 = load("c3_spectral.json")
    if c3:
        for c in ORDER:
            if c not in c3["classes"]:
                continue
            cd = c3["classes"][c]
            rows.append(dict(
                analysis="c3", graph_class=c, W=c3["W"], N=c3["N"],
                frc_mean=round(cd["frc_mean"], 3), k_mean="", mean_ipr="",
                raw_r="", partial_r_given_deg="", tau="", tau_lo="", tau_hi="",
                rho_F_tau="", r_F_tau="", edge_over_center=round(cd["edge_over_center"], 3)))

    # ---- bw: bandwidth control (the decisive test for the geometric reading) ----
    for fname in ("bandwidth_control.json", "bandwidth_control_W4.json",
                  "bandwidth_control_W20.json"):
        bw = load(fname)
        if not bw:
            continue
        for c in ORDER:
            if c not in bw["classes"]:
                continue
            cd = bw["classes"][c]
            rows.append(dict(
                analysis="bw", graph_class=c, W=float(bw["W0"]), N=bw["N"],
                frc_mean="", k_mean="", mean_ipr="",
                raw_r=round(cd["raw_r_F_ipr"], 4),
                partial_r_given_deg=round(cd["partial_F_ipr_given_k_k2"], 4),
                tau="", tau_lo="", tau_hi="", rho_F_tau="", r_F_tau="",
                edge_over_center="",
                corr_F_B=round(cd["corr_F_B"], 4),
                B_mean=round(cd["B_mean"], 3),
                partial_F_given_deg_B=round(cd["partial_F_ipr_given_k_k2_B"], 4),
                partial_T_given_deg=round(cd["partial_T_ipr_given_k_k2"], 4),
                partial_T_given_deg_B=round(cd["partial_T_ipr_given_k_k2_B"], 4)))

    cols = ["analysis", "graph_class", "W", "N", "frc_mean", "k_mean", "mean_ipr",
            "raw_r", "partial_r_given_deg", "tau", "tau_lo", "tau_hi",
            "rho_F_tau", "r_F_tau", "edge_over_center",
            "corr_F_B", "B_mean", "partial_F_given_deg_B",
            "partial_T_given_deg", "partial_T_given_deg_B"]
    for r in rows:
        for k in cols:
            r.setdefault(k, "")
    out = os.path.join(RES, "aggregate.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")

    viz = {"figures": [
        {"title": "Predictive power vs disorder: cross-class rho(<F>,tau)",
         "plot_type": "line", "x_axis": "W", "y_axis": "rho_F_tau", "z_axis": None,
         "series": None, "filters": {"analysis": "c2strong", "graph_class": "Erdős-Rényi"},
         "log_scale_x": False, "log_scale_y": False},
        {"title": "FSS exponent tau vs disorder, per class",
         "plot_type": "line", "x_axis": "W", "y_axis": "tau", "z_axis": None,
         "series": "graph_class", "filters": {"analysis": "c2strong"},
         "log_scale_x": False, "log_scale_y": False},
        {"title": "Within-class degree-controlled correlation vs disorder",
         "plot_type": "line", "x_axis": "W", "y_axis": "partial_r_given_deg", "z_axis": None,
         "series": "graph_class", "filters": {"analysis": "c1"},
         "log_scale_x": True, "log_scale_y": False},
    ]}
    json.dump(viz, open(os.path.join(RES, "viz_schema.json"), "w"), indent=2)
    print("wrote viz_schema.json")


if __name__ == "__main__":
    main()
