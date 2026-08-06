#!/usr/bin/env python3
"""
R-B3 (first half) + R-C5 — Table 3 with a CI and a p-value per cell, and the
collinearity of the {k,k2,B} design quantified.

Re-runs the bandwidth control with the seeding fix of run.py:gen_graphs and with the
per-graph arrays persisted, then computes for every (class, W) cell of Table 3:

  * the point estimate  r(T,IPR | k,k2,B)                        [as published]
  * an analytic p-value from the partial-correlation t-test,
        t = r*sqrt((n-q-2)/(1-r^2)),  df = n-q-2,  q = 3 controls
    which is the test the referee applied by hand (n=120, q=3 -> df=115)
  * an i.i.d. percentile bootstrap CI over the 120 realizations
  * a cluster bootstrap CI over design points (same keys as design_bootstrap.py)
  * VIF per predictor and the condition number of the scaled [1,k,k2,B] matrix

THRESHOLD, DECLARED BEFORE IT IS APPLIED (see plan.md): a residual is treated as
uninterpretable when VIF > 10 (tolerance < 0.1) or the scaled condition number
kappa > 30. Both are the standard cutoffs (conventional VIF bound;
Belsley-Kuh-Welsch for kappa). This replaces the post hoc criterion of sign
stability across three W values.

Writes into THIS experiment's results/, leaving the archived
2026-06-21_localization_physics/results/bandwidth_control*.json untouched: those came
from unseeded topologies and are kept as the record of what produced Table 3.

Usage:  python rerun_bandwidth_seeded.py [--smoke]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.stats import t as tdist

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(EXP, "2026-06-21_localization_physics", "code"))
sys.path.insert(0, os.path.join(EXP, "2026-06-20_baseline_partial_control", "code"))
_ARGV = sys.argv[:]                          # run_bandwidth_control reads argv at import,
sys.argv = [sys.argv[0]]                     # so hide ours from it and restore afterwards
from run import gen_graphs, CLASSES, BASE_SEED                        # noqa: E402
from run_bandwidth_control import metrics_and_bandwidth, mean_ipr_from_H  # noqa: E402
from baseline_control import build_tight_binding_hamiltonian, partial_corr  # noqa: E402
sys.argv = _ARGV

os.makedirs(RES, exist_ok=True)
N, NG, B_BOOT, SEED = 1000, 120, 2000, 20260620
W_LIST = [0.5, 4.0, 20.0]
VIF_MAX, KAPPA_MAX = 10.0, 30.0              # declared in advance

CLUSTER_KEY = {"Erdős-Rényi": "continuous", "SBM": "continuous",
               "Barabási-Albert": "degree", "Caveman": "degree",
               "Watts-Strogatz": "degree"}


def clusters_of(name, k):
    if CLUSTER_KEY[name] == "continuous":
        return np.arange(len(k)), len(k)
    _, lab = np.unique(np.round(k, 9), return_inverse=True)
    return lab, int(lab.max()) + 1


def partial_p(r, n, q):
    """Two-sided p for a partial correlation with q controls."""
    df = n - q - 2
    if df <= 0 or not np.isfinite(r) or abs(r) >= 1:
        return float("nan"), float("nan"), df
    tstat = r * np.sqrt(df / (1 - r * r))
    return float(tstat), float(2 * tdist.sf(abs(tstat), df)), df


def vif_and_kappa(cols):
    """VIF per predictor and Belsley-Kuh-Welsch condition number of [1|cols]."""
    X = np.column_stack(cols).astype(float)
    vifs = []
    for j in range(X.shape[1]):
        y = X[:, j]
        Z = np.column_stack([np.ones(len(y))] + [X[:, m] for m in range(X.shape[1]) if m != j])
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
        resid = y - Z @ beta
        sst = float(((y - y.mean()) ** 2).sum())
        r2 = 1 - float(resid @ resid) / sst if sst > 0 else 1.0
        vifs.append(float(1.0 / (1 - r2)) if r2 < 1 else float("inf"))
    S = np.column_stack([np.ones(len(X))] + [X[:, m] for m in range(X.shape[1])])
    norms = np.linalg.norm(S, axis=0)
    norms[norms == 0] = 1.0
    sv = np.linalg.svd(S / norms, compute_uv=False)
    kappa = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
    return vifs, kappa


def boot_ci(T, ipr, k, k2, Bw, labels, G, clustered, rng):
    members = [np.flatnonzero(labels == g) for g in range(G)] if clustered else None
    n = len(T)
    vals = []
    for _ in range(B_BOOT):
        if clustered:
            idx = np.concatenate([members[g] for g in rng.integers(0, G, G)])
        else:
            idx = rng.integers(0, n, n)
        if np.ptp(T[idx]) == 0 or np.ptp(ipr[idx]) == 0:
            continue
        v = partial_corr(T[idx], ipr[idx], [k[idx], k2[idx], Bw[idx]])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    ng = 12 if a.smoke else NG
    wl = [0.5] if a.smoke else W_LIST
    classes = CLASSES[:2] if a.smoke else CLASSES

    t0 = time.time()
    out = {"N": N, "n_graphs": ng, "W_list": wl, "B_bootstrap": B_BOOT,
           "seeded": True, "topo_seed": 0,
           "thresholds": {"VIF_max": VIF_MAX, "kappa_max": KAPPA_MAX,
                          "declared": "before application, see plan.md"},
           "classes": {}}

    for ci, cname in enumerate(classes):
        graphs = gen_graphs(cname, N, ng, ci, matched=False, topo_seed=0)
        F, k, k2, T, Bw = [], [], [], [], []
        for G_ in graphs:
            f, kk, kk2, tt, bb = metrics_and_bandwidth(G_)
            F.append(f); k.append(kk); k2.append(kk2); T.append(tt); Bw.append(bb)
        F, k, k2, T, Bw = map(np.asarray, (F, k, k2, T, Bw))
        labels, G = clusters_of(cname, k)
        vifs, kappa = vif_and_kappa([k, k2, Bw])
        interpretable = max(vifs) <= VIF_MAX and kappa <= KAPPA_MAX
        rec = {"n": len(graphs), "n_clusters": G,
               "vif": {"k": vifs[0], "k2": vifs[1], "B": vifs[2]},
               "kappa": kappa, "interpretable": bool(interpretable),
               "corr_F_B": float(np.corrcoef(F, Bw)[0, 1]),
               "per_graph": {"F": F.tolist(), "k": k.tolist(), "k2": k2.tolist(),
                             "T": T.tolist(), "B": Bw.tolist()},
               "perW": {}}
        print(f"\n[{cname}]  VIF k={vifs[0]:.1f} k2={vifs[1]:.1f} B={vifs[2]:.1f}  "
              f"kappa={kappa:.1f}  -> {'interpretable' if interpretable else 'UNINTERPRETABLE'}"
              f"  (G={G} design points)", flush=True)

        for W in wl:
            ipr = np.empty(len(graphs))
            for gi, G_ in enumerate(graphs):
                np.random.seed(BASE_SEED + ci * 10**7 + N + int(W * 1000) + gi)
                ipr[gi] = mean_ipr_from_H(build_tight_binding_hamiltonian(G_, W))
            r = partial_corr(T, ipr, [k, k2, Bw])
            tstat, p, df = partial_p(r, len(T), 3)
            ci_i = boot_ci(T, ipr, k, k2, Bw, labels, G, False, np.random.default_rng(SEED))
            ci_c = boot_ci(T, ipr, k, k2, Bw, labels, G, True, np.random.default_rng(SEED + 1))
            rec["perW"][str(W)] = {
                "partial_T_ipr_given_k_k2_B": r, "t": tstat, "p": p, "df": df,
                "ci_iid": ci_i, "ci_clustered": ci_c,
                "partial_T_ipr_given_k_k2": partial_corr(T, ipr, [k, k2]),
                "mean_ipr": float(ipr.mean()), "ipr": ipr.tolist(),
            }
            print(f"    W={W:5.1f}  r={r:+.4f}  t={tstat:+.2f}  p={p:.4f}  "
                  f"iid[{ci_i[0]:+.3f},{ci_i[1]:+.3f}]  "
                  f"clust[{ci_c[0]:+.3f},{ci_c[1]:+.3f}]", flush=True)
        out["classes"][cname] = rec

    out["wallclock_s"] = time.time() - t0
    fn = "bandwidth_seeded_smoke.json" if a.smoke else "bandwidth_seeded.json"
    with open(os.path.join(RES, fn), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nwrote results/{fn}  ({out['wallclock_s']/60:.1f} min)")


if __name__ == "__main__":
    main()
