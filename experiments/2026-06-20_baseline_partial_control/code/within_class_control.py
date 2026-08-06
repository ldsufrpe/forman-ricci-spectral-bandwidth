#!/usr/bin/env python3
"""
WITHIN-CLASS partial-correlation control (peer review High #1) + G2/G3.

The headline Table-1 correlations (r=0.53-0.93) are computed by sweeping each
class's generator parameter, which varies degree and IPR together — they were
never controlled for degree. Here, for EACH class separately, we measure whether
mean Forman-Ricci curvature predicts mean IPR BEYOND degree:
  raw r(F,IPR);  partial r(F,IPR | <k>,<k^2>);  partial r(F,IPR | <k>,<k^2>,<C>);
  triangle dR^2 over a degree-only regression.

Seeded (G3) and per-realization arrays saved (G2) so Table-1 Pearson AND Spearman
become reproducible.

Usage:
  python within_class_control.py --smoke
  python within_class_control.py --n 100  --realizations 1000
  python within_class_control.py --n 1000 --realizations 1000
"""
import argparse
import json
import os
import numpy as np
import networkx as nx
from scipy.stats import pearsonr, spearmanr

from baseline_control import (
    factor_pairs, build_tight_binding_hamiltonian, mean_ipr, create_sbm,
    network_metrics_ext, partial_corr, nested_regression,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
BASE_SEED = 20260620


def generators(N):
    pairs = factor_pairs(N)
    if N <= 100:
        return {
            "Erdős-Rényi": lambda: nx.erdos_renyi_graph(N, np.random.uniform(0.05, 0.30)),
            "Barabási-Albert": lambda: nx.barabasi_albert_graph(N, np.random.randint(2, 8)),
            "SBM": lambda: create_sbm(4, N // 4, np.random.uniform(0.3, 0.7), np.random.uniform(0.02, 0.15)),
            "Caveman": lambda: nx.connected_caveman_graph(*pairs[np.random.randint(len(pairs))]),
            "Watts-Strogatz": lambda: nx.watts_strogatz_graph(N, np.random.randint(4, 10), np.random.uniform(0.1, 0.5)),
        }
    return {
        "Erdős-Rényi": lambda: nx.erdos_renyi_graph(N, np.random.uniform(0.005, 0.030)),
        "Barabási-Albert": lambda: nx.barabasi_albert_graph(N, np.random.randint(2, 8)),
        "SBM": lambda: create_sbm(4, N // 4, np.random.uniform(0.03, 0.07), np.random.uniform(0.002, 0.015)),
        "Caveman": lambda: nx.connected_caveman_graph(*pairs[np.random.randint(len(pairs))]),
        "Watts-Strogatz": lambda: nx.watts_strogatz_graph(N, np.random.randint(4, 10), np.random.uniform(0.1, 0.5)),
    }


def run_class(ci, name, gen, N, n_real, W):
    out = {k: [] for k in ["frc_mean", "k_mean", "k2_mean", "clustering",
                           "tri_density", "deg2_over_E", "ipr"]}
    got, i = 0, 0
    while got < n_real:
        np.random.seed(BASE_SEED + ci * 10**7 + N * 1000 + i)
        i += 1
        G = gen()
        if not nx.is_connected(G):
            G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        if G.number_of_nodes() < 0.3 * N:
            continue
        m = network_metrics_ext(G)
        for k in ["frc_mean", "k_mean", "k2_mean", "clustering", "tri_density", "deg2_over_E"]:
            out[k].append(m[k])
        out["ipr"].append(mean_ipr(build_tight_binding_hamiltonian(G, W)))
        got += 1
    return out


def analyze(d):
    frc = np.array(d["frc_mean"]); ipr = np.array(d["ipr"])
    k = np.array(d["k_mean"]); k2 = np.array(d["k2_mean"]); C = np.array(d["clustering"])
    T = np.array(d["tri_density"])
    return {
        "n": len(frc),
        "pearson_frc_ipr": float(pearsonr(frc, ipr)[0]),
        "spearman_frc_ipr": float(spearmanr(frc, ipr).correlation),
        "partial_frc_ipr_given_k_k2": partial_corr(frc, ipr, [k, k2]),
        "partial_frc_ipr_given_k_k2_C": partial_corr(frc, ipr, [k, k2, C]),
        "triangle_added_value": nested_regression(ipr, [k, k2], T),
        "degree_pearson": float(pearsonr(k, ipr)[0]),
        "identity_max_resid": float(np.max(np.abs(frc - (4 - np.array(d["deg2_over_E"]) + 3 * T)))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--realizations", type=int, default=1000)
    ap.add_argument("--W", type=float, default=0.5)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    N = 100 if a.smoke else a.n
    nreal = 40 if a.smoke else a.realizations

    summary = {}
    gens = generators(N)
    print(f"\n{'class':18s} {'n':>5} {'raw r':>7} {'rho':>7} {'r|k,k2':>8} {'r|k,k2,C':>9} {'triΔR2':>8}")
    for ci, (name, gen) in enumerate(gens.items()):
        data = run_class(ci, name, gen, N, nreal, a.W)
        res = analyze(data)
        summary[name] = res
        if not a.smoke:
            with open(os.path.join(RES, f"withinclass_{name}_n{N}.json"), "w") as f:
                json.dump({"data": data, "analysis": res}, f)
        tv = res["triangle_added_value"]
        print(f"{name:18s} {res['n']:>5} {res['pearson_frc_ipr']:+7.3f} "
              f"{res['spearman_frc_ipr']:+7.3f} {res['partial_frc_ipr_given_k_k2']:+8.3f} "
              f"{res['partial_frc_ipr_given_k_k2_C']:+9.3f} {tv['dR2']:+8.3f}")

    if not a.smoke:
        with open(os.path.join(RES, f"within_class_summary_n{N}.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nwrote results/withinclass_*_n{N}.json  (+ summary, arrays saved → G2/G3)")
    else:
        print("\n[smoke OK]")


if __name__ == "__main__":
    main()
