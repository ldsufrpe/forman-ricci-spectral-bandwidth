#!/usr/bin/env python3
"""
G2: make the Spearman columns of Tables 2 (WS transition) and 3 (disorder)
reproducible. The original ws_results/disorder_results JSONs stored only Pearson
r; here we re-run both blocks SEEDED, save the per-realization frc/ipr arrays,
and record BOTH Pearson r and Spearman rho per cell.

Usage:
  python g2_ws_disorder.py --n 100  --realizations 1000
  python g2_ws_disorder.py --n 1000 --realizations 1000   # heavier (Caveman)
"""
import argparse
import json
import os
import numpy as np
import networkx as nx
from scipy.stats import pearsonr, spearmanr

from baseline_control import (
    factor_pairs, forman_ricci_curvature, build_tight_binding_hamiltonian,
    mean_ipr,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
BASE_SEED = 20260620


def mean_frc(G):
    return float(np.mean(list(forman_ricci_curvature(G).values())))


def cell(frc, ipr):
    r = float(pearsonr(frc, ipr)[0])
    rho = float(spearmanr(frc, ipr).correlation)
    return r, rho


def ws_transition(N, n_real, W=0.5):
    p_values = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    ks = [4, 6, 8, 10]
    out = []
    for pi, p in enumerate(p_values):
        frc, ipr = [], []
        for ki, k in enumerate(ks):
            for j in range(n_real // len(ks)):
                np.random.seed(BASE_SEED + 31 * 10**6 + pi * 10**4 + ki * 10**3 + N + j)
                G = nx.watts_strogatz_graph(N, k, p)
                frc.append(mean_frc(G))
                ipr.append(mean_ipr(build_tight_binding_hamiltonian(G, W)))
        r, rho = cell(frc, ipr)
        out.append({"p_rewire": p, "r": round(r, 4), "rho": round(rho, 4),
                    "n": len(frc), "frc": frc, "ipr": ipr})
        print(f"  WS p={p:<4} r={r:+.3f} rho={rho:+.3f} (n={len(frc)})")
    return out


def disorder(N, n_real):
    W_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    pairs = factor_pairs(N)
    if N <= 100:
        er = lambda: nx.erdos_renyi_graph(N, np.random.uniform(0.08, 0.25))
    else:
        er = lambda: nx.erdos_renyi_graph(N, np.random.uniform(0.008, 0.025))
    classes = [("Erdős-Rényi", er),
               ("Caveman", lambda: nx.connected_caveman_graph(*pairs[np.random.randint(len(pairs))]))]
    out = {}
    for ci, (name, gen) in enumerate(classes):
        out[name] = []
        for wi, W in enumerate(W_values):
            frc, ipr = [], []
            got, j = 0, 0
            while got < n_real:
                np.random.seed(BASE_SEED + 41 * 10**6 + ci * 10**5 + wi * 10**4 + N + j)
                j += 1
                G = gen()
                if not nx.is_connected(G):
                    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
                if G.number_of_nodes() < 0.4 * N:
                    continue
                frc.append(mean_frc(G))
                ipr.append(mean_ipr(build_tight_binding_hamiltonian(G, W)))
                got += 1
            r, rho = cell(frc, ipr)
            out[name].append({"W": W, "r": round(r, 4), "rho": round(rho, 4),
                              "n": len(frc), "frc": frc, "ipr": ipr})
            print(f"  {name:12s} W={W:<5} r={r:+.3f} rho={rho:+.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--realizations", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    print(f"WS transition (N={a.n}):")
    ws = ws_transition(a.n, a.realizations)
    print(f"Disorder (N={a.n}):")
    dis = disorder(a.n, a.realizations)
    with open(os.path.join(RES, f"ws_results_seeded_n{a.n}.json"), "w") as f:
        json.dump(ws, f)
    with open(os.path.join(RES, f"disorder_results_seeded_n{a.n}.json"), "w") as f:
        json.dump(dis, f)
    print(f"\nwrote ws_results_seeded_n{a.n}.json + disorder_results_seeded_n{a.n}.json (arrays + r + rho)")


if __name__ == "__main__":
    main()
