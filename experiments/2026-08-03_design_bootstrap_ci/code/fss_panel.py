#!/usr/bin/env python3
"""
R-C9 — what the archived finite-size ensembles can and cannot say about the
curvature-localization relation across N.

The review item assumes this is analysis plus a figure, because c2_fss.json spans
N in {500,1000,2000,4000}. It is not, quite. run.py:286 does `d.pop("ipr_samples")`
before writing, so the archived file keeps CLASS-LEVEL means: at each (N,W) there are
five numbers, one per class. A *within*-class curvature-localization correlation at
each N -- which is what Table 1 reports and what the central claim rests on -- needs
per-graph data at each N, and that does not exist in any archived campaign.

What can honestly be built from the archive is a cross-class panel with n=5 points per
size. This script builds it, computes the correlation with its exact small-sample CI,
and labels it for what it is. A Pearson r on five points has a 95% CI roughly one unit
wide, so the panel can show a trend but cannot establish one.

Usage:  python fss_panel.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.join(EXP, "2026-06-21_localization_physics", "results")
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

CLASSES = ["Erdős-Rényi", "Barabási-Albert", "SBM", "Caveman", "Watts-Strogatz"]
SIZES = [500, 1000, 2000, 4000]


def fisher_ci(r, n, alpha=0.05):
    """Exact-ish CI for Pearson r via the Fisher z transform (n>3)."""
    if n <= 3 or not np.isfinite(r) or abs(r) >= 1:
        return float("nan"), float("nan")
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    zc = 1.959963984540054
    return float(np.tanh(z - zc * se)), float(np.tanh(z + zc * se))


def load(fname):
    with open(os.path.join(SRC, fname)) as f:
        return json.load(f)


def collect(doc, W):
    """Per size: the five class-level (frc_mean, mean_ipr) pairs."""
    per = {}
    for N_i, N in enumerate(doc["sizes"]):
        F, I, names = [], [], []
        for c in CLASSES:
            d = doc["classes"][c][str(W)]
            F.append(d["frc_mean"][N_i])
            I.append(d["mean_ipr"][N_i])
            names.append(c)
        per[N] = {"frc": F, "ipr": I, "classes": names}
    return per


def main():
    out = {"note": "cross-class panel, n=5 points per size; NOT a within-class "
                   "correlation, which the archive cannot support",
           "n_points_per_size": len(CLASSES), "runs": {}}

    for tag, fname in [("unmatched", "c2_fss.json"),
                       ("degree_matched", "c2_fss_matched.json")]:
        doc = load(fname)
        out["runs"][tag] = {"source": fname, "W": {}}
        for W in doc["W_list"]:
            per = collect(doc, W)
            rec = {}
            for N, d in per.items():
                F, I = np.asarray(d["frc"]), np.asarray(d["ipr"])
                r = float(np.corrcoef(F, I)[0, 1])
                rs = float(np.corrcoef(np.argsort(np.argsort(F)).astype(float),
                                       np.argsort(np.argsort(I)).astype(float))[0, 1])
                lo, hi = fisher_ci(r, len(F))
                # log-log slope of <IPR> vs N is reported per class by c2_fss (tau);
                # here we only characterise the cross-class association at each size.
                rec[str(N)] = {"n": len(F), "pearson_r": r, "spearman_rho": rs,
                               "ci95": [lo, hi], "frc": d["frc"], "ipr": d["ipr"],
                               "classes": d["classes"]}
                print(f"  [{tag:14s} W={W:4.1f}] N={N:5d}  r={r:+.3f} "
                      f"CI[{lo:+.2f},{hi:+.2f}]  rho={rs:+.3f}  (n=5)")
            out["runs"][tag]["W"][str(W)] = rec

    # per-class tau (already in the archive) — the one quantity that IS well measured
    doc = load("c2_fss.json")
    out["tau_per_class"] = {
        c: {str(W): {"tau": doc["classes"][c][str(W)]["tau"],
                     "ci": doc["classes"][c][str(W)]["tau_ci"]}
            for W in doc["W_list"]} for c in CLASSES}

    with open(os.path.join(RES, "fss_panel.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nwrote results/fss_panel.json")


if __name__ == "__main__":
    main()
