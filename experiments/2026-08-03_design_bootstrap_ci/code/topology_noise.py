#!/usr/bin/env python3
"""
R-B9 — why two seeded campaigns disagree by 0.16 on r(<F>,<IPR> | <k>,<k^2>) for SBM
at N=1000, W=0.5: +0.44 in Fig. 4 (150 graphs) against +0.60 in the bandwidth control
(120 graphs).

The review item proposes explaining the gap with the R-B1 bootstrap. The measured cause
is more basic: until the 2026-08-03 fix, gen_graphs seeded only the generator PARAMETERS,
not the topology (networkx draws from Python's global `random`, which was never seeded).
The two campaigns were written to share their graphs -- same BASE_SEED, same per-index
seed, and the bandwidth control's 120 are nominally the first 120 of C1's 150 -- and in
fact drew independent topologies. So the gap is not a methodological difference to be
reconciled; it is sampling noise over an unmeasured source of variation.

This script measures that source directly. With the seeding fixed, `topo_seed` varies the
topology while holding the design fixed, so R independent draws of the SAME design give
the sampling distribution of the coefficient. Each draw resolves the gap into three parts:

  * topology            : spread across topo_seed at fixed n and fixed disorder seeding
  * n = 120 vs 150      : nested, the first 120 graphs of each 150-graph draw
  * disorder seeding    : C1 offsets the seed by int(W*1000), the bandwidth control does
                          not, so the two draw different on-site potentials

Usage:  python topology_noise.py [--smoke]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import networkx as nx

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(EXP, "2026-06-21_localization_physics", "code"))
sys.path.insert(0, os.path.join(EXP, "2026-06-20_baseline_partial_control", "code"))
from run import gen_graphs, CLASSES, BASE_SEED                          # noqa: E402
from run_bandwidth_control import mean_ipr_from_H                       # noqa: E402
from baseline_control import build_tight_binding_hamiltonian, partial_corr  # noqa: E402

os.makedirs(RES, exist_ok=True)
CLASS, N, W, R, NG = "SBM", 1000, 0.5, 12, 150
CI = CLASSES.index(CLASS)


def metrics_light(G):
    """F, <k>, <k^2>, T via A^2 — no eigvalsh, since bandwidth is not needed here."""
    A = nx.to_numpy_array(G)
    A2 = A @ A
    deg = A.sum(1)
    iu, ju = np.nonzero(np.triu(A, 1))
    E = len(iu)
    F = float((4.0 - deg[iu] - deg[ju] + 3.0 * A2[iu, ju]).mean())
    T = 3.0 * (float((A * A2).sum()) / 6.0) / E
    return F, float(deg.mean()), float((deg ** 2).mean()), T


def one_draw(topo_seed, ng):
    graphs = gen_graphs(CLASS, N, ng, CI, matched=False, topo_seed=topo_seed)
    F, k, k2, T = [], [], [], []
    for G in graphs:
        f, kk, kk2, tt = metrics_light(G)
        F.append(f); k.append(kk); k2.append(kk2); T.append(tt)
    F, k, k2, T = map(np.asarray, (F, k, k2, T))
    # two disorder seedings, same graphs
    ipr_c1 = np.empty(len(graphs))     # C1 convention: seed offset by int(W*1000)
    ipr_bw = np.empty(len(graphs))     # bandwidth-control convention: no W offset
    for gi, G in enumerate(graphs):
        np.random.seed(BASE_SEED + CI * 10**7 + N + int(W * 1000) + gi)
        ipr_c1[gi] = mean_ipr_from_H(build_tight_binding_hamiltonian(G, W))
        np.random.seed(BASE_SEED + CI * 10**7 + N + gi)
        ipr_bw[gi] = mean_ipr_from_H(build_tight_binding_hamiltonian(G, W))
    out = {"topo_seed": topo_seed}
    for tag, ipr in (("c1_disorder", ipr_c1), ("bw_disorder", ipr_bw)):
        for nn in (120, ng):
            s = slice(0, nn)
            out[f"{tag}_n{nn}"] = {
                "partial_F_ipr_given_k_k2": partial_corr(F[s], ipr[s], [k[s], k2[s]]),
                "raw_r_F_ipr": float(np.corrcoef(F[s], ipr[s])[0, 1]),
                "partial_T_ipr_given_k_k2": partial_corr(T[s], ipr[s], [k[s], k2[s]]),
            }
    return out


def summarise(draws, key):
    v = np.array([d[key]["partial_F_ipr_given_k_k2"] for d in draws])
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
            "min": float(v.min()), "max": float(v.max()),
            "p2.5": float(np.percentile(v, 2.5)),
            "p97.5": float(np.percentile(v, 97.5)), "values": v.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    R_, NG_ = (3, 20) if a.smoke else (R, NG)

    t0 = time.time()
    draws = []
    for s in range(R_):
        d = one_draw(s, NG_)
        draws.append(d)
        print(f"  draw {s:2d}  c1/n150={d[f'c1_disorder_n{NG_}']['partial_F_ipr_given_k_k2']:+.4f}  "
              f"c1/n120={d['c1_disorder_n120']['partial_F_ipr_given_k_k2']:+.4f}  "
              f"bw/n120={d['bw_disorder_n120']['partial_F_ipr_given_k_k2']:+.4f}  "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)

    keys = [f"c1_disorder_n{NG_}", "c1_disorder_n120",
            f"bw_disorder_n{NG_}", "bw_disorder_n120"]
    summ = {k: summarise(draws, k) for k in keys}
    out = {"class": CLASS, "N": N, "W": W, "R_draws": R_, "n_graphs": NG_,
           "published": {"fig4_c1_150graphs": 0.44, "bandwidth_control_120graphs": 0.6012},
           "summary": summ, "draws": draws, "wallclock_s": time.time() - t0}

    print(f"\n{'configuration':22s} {'mean':>8} {'sd':>7} {'min':>8} {'max':>8}")
    for k in keys:
        s = summ[k]
        print(f"{k:22s} {s['mean']:+8.4f} {s['sd']:7.4f} {s['min']:+8.4f} {s['max']:+8.4f}")

    fn = "topology_noise_smoke.json" if a.smoke else "topology_noise.json"
    with open(os.path.join(RES, fn), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nwrote results/{fn}  ({out['wallclock_s']/60:.1f} min)")


if __name__ == "__main__":
    main()
