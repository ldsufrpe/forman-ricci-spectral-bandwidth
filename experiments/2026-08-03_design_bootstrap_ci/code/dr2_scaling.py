#!/usr/bin/env python3
"""
R-B3 (second half) — does the triangle variance gain itself shrink with system size?

The surviving positive result is the SBM triangle residual, and the archive already
hints that the underlying dR^2 collapses with N (0.213 at N=100 down to ~0.02-0.03 at
N=1000, at W=0.5). If dR^2 -> 0 as N grows, the effect is a small-system artefact and
the claim cannot be stated for the thermodynamic limit.

Measured here for SBM at W=20 -- the strong-disorder end, where the residual of Table 3
is weakest (+0.15) and where the referee showed p ~ 0.10 -- across
N in {500,1000,2000,4000}, with a bootstrap band on each point.

PRIMARY RUN IS DEGREE-MATCHED. The default generators raise <k> with N (p_in, p_out are
drawn from fixed ranges while the block size grows), so an unmatched dR^2(N) would
confound system size with density -- the very confound the review criticises elsewhere.
make_generators_matched holds <k>=10 at every N, so what varies is the size alone.
An unmatched run at the two cheap sizes is included for comparison with the archive.

SBM is the one clustered-design-free ensemble (p_in, p_out are drawn continuously), so
the i.i.d. bootstrap here is also the design bootstrap; no clustering correction applies.

Usage:  python dr2_scaling.py [--smoke]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(EXP, "2026-06-21_localization_physics", "code"))
sys.path.insert(0, os.path.join(EXP, "2026-06-20_baseline_partial_control", "code"))
from run import gen_graphs, CLASSES, BASE_SEED                          # noqa: E402
from run_bandwidth_control import metrics_and_bandwidth, mean_ipr_from_H  # noqa: E402
from baseline_control import build_tight_binding_hamiltonian, nested_regression  # noqa: E402

os.makedirs(RES, exist_ok=True)
W = 20.0
CLASS = "SBM"
CI = CLASSES.index(CLASS)
N_BY_SIZE = {500: 400, 1000: 400, 2000: 400, 4000: 150}   # N=4000 trimmed (19.6 s/eigh)
B_BOOT, SEED = 2000, 20260620


def one_size(N, ng, matched):
    t0 = time.time()
    graphs = gen_graphs(CLASS, N, ng, CI, matched=matched, topo_seed=0)
    F, k, k2, T = [], [], [], []
    for G in graphs:
        f, kk, kk2, tt, _ = metrics_and_bandwidth(G)
        F.append(f); k.append(kk); k2.append(kk2); T.append(tt)
    ipr = np.empty(len(graphs))
    for gi, G in enumerate(graphs):
        np.random.seed(BASE_SEED + CI * 10**7 + N + int(W * 1000) + gi)
        ipr[gi] = mean_ipr_from_H(build_tight_binding_hamiltonian(G, W))
    F, k, k2, T = map(np.asarray, (F, k, k2, T))

    nr = nested_regression(ipr, [k, k2], T)
    rng = np.random.default_rng(SEED)
    n = len(ipr)
    boots = []
    for _ in range(B_BOOT):
        idx = rng.integers(0, n, n)
        if np.ptp(T[idx]) == 0:
            continue
        boots.append(nested_regression(ipr[idx], [k[idx], k2[idx]], T[idx])["dR2"])
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    rec = {"N": N, "n": n, "matched": matched, "W": W,
           "dR2": nr["dR2"], "ci95": [lo, hi], "F": nr["F"], "p": nr["p"],
           "R2_base": nr["R2_base"], "R2_full": nr["R2_full"],
           "k_mean": float(k.mean()), "frc_mean": float(F.mean()),
           "mean_ipr": float(ipr.mean()), "N_times_mean_ipr": float(N * ipr.mean()),
           "per_graph": {"F": F.tolist(), "k": k.tolist(), "k2": k2.tolist(),
                         "T": T.tolist(), "ipr": ipr.tolist()},
           "wallclock_s": time.time() - t0}
    print(f"  [{'matched' if matched else 'unmatch'}] N={N:5d} n={n:4d}  "
          f"dR2={nr['dR2']:.4f} CI[{lo:.4f},{hi:.4f}]  p={nr['p']:.2e}  "
          f"<k>={k.mean():.1f}  N<IPR>={N*ipr.mean():.2f}  "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sizes = {200: 12, 400: 12} if a.smoke else N_BY_SIZE

    t0 = time.time()
    out = {"class": CLASS, "W": W, "B_bootstrap": B_BOOT,
           "primary": "degree_matched", "matched": [], "unmatched": []}
    print(f"### dR2(N) for {CLASS} at W={W} — degree-matched (primary)")
    for N, ng in sizes.items():
        out["matched"].append(one_size(N, ng, matched=True))
    print(f"### unmatched, cheap sizes only (comparison with the archive)")
    for N, ng in list(sizes.items())[:2]:
        out["unmatched"].append(one_size(N, ng, matched=False))
    out["wallclock_s"] = time.time() - t0

    fn = "dr2_scaling_smoke.json" if a.smoke else "dr2_scaling.json"
    with open(os.path.join(RES, fn), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nwrote results/{fn}  ({out['wallclock_s']/60:.1f} min)")


if __name__ == "__main__":
    main()
