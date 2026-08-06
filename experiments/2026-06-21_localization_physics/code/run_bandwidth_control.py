#!/usr/bin/env python3
"""
BANDWIDTH CONTROL (referee concern R3): is the <F>-IPR association geometry, or
just a spectral-bandwidth / effective-disorder artifact?

<F> = 4 - 2<k^2>/<k> + 3T is tied to <k^2>/<k>, which sets the adjacency spectral
bandwidth B. At fixed disorder W, a larger-B graph has smaller EFFECTIVE disorder
W/B, hence more extended states / lower IPR. So <F>->IPR could be a bandwidth effect.

Test, within each ensemble (seeded, N=1000), per graph:
  - B  = full spectral bandwidth of A  (lambda_max - lambda_min)
  - IPR at fixed W                     (the paper's setting)
  - IPR at fixed EFFECTIVE disorder    (W_i = W0 * B_i/<B>, so W/B is constant)
Then:
  raw r(F,IPR);  partial r(F,IPR | B);  partial r(F,IPR | k,k^2,B);
  r(F, IPR_eff) at fixed effective disorder;  triangle: partial r(T,IPR | k,k^2,B).

Decisive: if partial r(F,IPR|B) and r(F,IPR_eff) collapse to ~0, the signal was
bandwidth. If they survive, curvature/triangles carry geometry beyond bandwidth.

Usage: python run_bandwidth_control.py            (N=1000, W0=0.5)
"""
import json
import os
import sys
import numpy as np
import networkx as nx
from scipy.linalg import eigh, eigvalsh
from scipy.stats import pearsonr

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import gen_graphs, CLASSES, BASE_SEED           # seeded generators (paper's within-class)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "2026-06-20_baseline_partial_control", "code")))
from baseline_control import build_tight_binding_hamiltonian, partial_corr  # noqa: E402

W0 = 0.5           # disorder strength; set from argv in __main__, not at import time
N = 1000
NG = 120           # graphs per class


def mean_ipr_from_H(H):
    _, v = eigh(H)
    return float(np.mean(np.sum(np.abs(v) ** 4, axis=0)))


def metrics_and_bandwidth(G):
    """A^2-based F, <k>, <k^2>, T (no nx.triangles) + spectral bandwidth of A."""
    A = nx.to_numpy_array(G)
    ev = eigvalsh(A)
    B = float(ev[-1] - ev[0])
    A2 = A @ A
    deg = A.sum(1)
    iu, ju = np.nonzero(np.triu(A, 1))
    E = len(iu)
    F = float((4.0 - deg[iu] - deg[ju] + 3.0 * A2[iu, ju]).mean())
    n_tri = float((A * A2).sum()) / 6.0
    T = 3.0 * n_tri / E
    return F, float(deg.mean()), float((deg ** 2).mean()), T, B


def run(topo_seed=0, outfile=None):
    out = {"N": N, "W0": W0, "n_graphs": NG, "topo_seed": topo_seed, "classes": {}}
    for ci, cname in enumerate(CLASSES):
        graphs = gen_graphs(cname, N, NG, ci, matched=False, topo_seed=topo_seed)
        F, k, k2, T, B, iprW = [], [], [], [], [], []
        for gi, G in enumerate(graphs):
            f, kk, kk2, tt, bb = metrics_and_bandwidth(G)
            F.append(f); k.append(kk); k2.append(kk2); T.append(tt); B.append(bb)
            np.random.seed(BASE_SEED + ci * 10**7 + N + gi)
            iprW.append(mean_ipr_from_H(build_tight_binding_hamiltonian(G, W0)))
        F, k, k2, T, B = map(np.array, (F, k, k2, T, B))
        iprW = np.array(iprW)
        Bref = B.mean()
        # IPR at fixed effective disorder: W_i = W0 * B_i / <B>  (=> W/B constant)
        iprEff = np.empty(NG)
        for gi, G in enumerate(graphs):
            np.random.seed(BASE_SEED + ci * 10**7 + N + 777 + gi)
            iprEff[gi] = mean_ipr_from_H(build_tight_binding_hamiltonian(G, W0 * B[gi] / Bref))

        rec = {
            "n": NG,
            "corr_F_B": float(pearsonr(F, B)[0]),          # confound premise: F vs bandwidth
            "corr_B_ipr": float(pearsonr(B, iprW)[0]),     # confound premise: bandwidth vs IPR
            "raw_r_F_ipr": float(pearsonr(F, iprW)[0]),
            "partial_F_ipr_given_B": partial_corr(F, iprW, [B]),
            "partial_F_ipr_given_k_k2": partial_corr(F, iprW, [k, k2]),
            "partial_F_ipr_given_k_k2_B": partial_corr(F, iprW, [k, k2, B]),
            "r_F_iprEff": float(pearsonr(F, iprEff)[0]),    # fixed effective disorder
            "partial_F_iprEff_given_k_k2": partial_corr(F, iprEff, [k, k2]),
            "partial_T_ipr_given_k_k2": partial_corr(T, iprW, [k, k2]),
            "partial_T_ipr_given_k_k2_B": partial_corr(T, iprW, [k, k2, B]),
            "B_mean": float(Bref), "B_cv": float(B.std() / Bref),
            # PER-GRAPH ARRAYS (2026-08-03): required for a per-cell CI and p-value in
            # Table 3 and for the VIF / condition number of the {k,k2,B} design, neither
            # of which can be computed from class-level summaries.
            "per_graph": {"F": F.tolist(), "k": k.tolist(), "k2": k2.tolist(),
                          "T": T.tolist(), "B": B.tolist(),
                          "ipr": iprW.tolist(), "ipr_eff": iprEff.tolist()},
        }
        out["classes"][cname] = rec
        print(f"[{cname:16s}] raw r(F,IPR)={rec['raw_r_F_ipr']:+.2f} | "
              f"|B) {rec['partial_F_ipr_given_B']:+.2f} | "
              f"|k,k2,B) {rec['partial_F_ipr_given_k_k2_B']:+.2f} | "
              f"fixedEff r={rec['r_F_iprEff']:+.2f} | "
              f"T|k,k2,B {rec['partial_T_ipr_given_k_k2_B']:+.2f} | "
              f"corr(F,B)={rec['corr_F_B']:+.2f}", flush=True)
    fname = outfile or f"bandwidth_control_W{W0:g}.json"
    with open(os.path.join(RES, fname), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote results/{fname}")
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:
        W0 = float(sys.argv[1])
    run()
