#!/usr/bin/env python3
"""
Fast, seeded N=1000 within-class run for the two classes that are
computationally pathological with per-graph nx.triangles/clustering on dense
cliques (Caveman) or that the slow run never reached (Watts-Strogatz).

Only Table-1 quantities are needed here: mean curvature <F> and mean IPR <IPR>
(the partial-correlation analysis is N=100, already complete). <F> is computed
from the adjacency matrix via A^2 (A^2[u,v] = number of common neighbours of an
edge), which is mathematically identical to the edge-loop curvature but avoids
the O(E*d) Python loop and the expensive nx.triangles/average_clustering calls.

Generators and parameter ranges match within_class_control.generators(N=1000);
graphs are explicitly seeded for reproducibility. Outputs are written in the
same JSON layout as within_class_control so stats_ci_macros.py can consume them.
"""
import json
import os
import numpy as np
import networkx as nx
from scipy.stats import pearsonr, spearmanr

from baseline_control import factor_pairs, build_tight_binding_hamiltonian, mean_ipr

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
BASE_SEED = 20260620
N = 1000
W = 0.5
NREAL = 1000


def frc_mean_fast(G, nodes):
    A = nx.to_numpy_array(G, nodelist=nodes)
    A2 = A @ A
    deg = A.sum(1)
    iu, ju = np.nonzero(np.triu(A, 1))            # one index per undirected edge
    F = 4.0 - deg[iu] - deg[ju] + 3.0 * A2[iu, ju]
    E = len(iu)
    return float(F.mean()), deg, E


def run_class(ci, name, gen_seeded):
    """gen_seeded(seed) -> graph, using `seed` for both params and structure."""
    out = {k: [] for k in ["frc_mean", "k_mean", "k2_mean", "deg2_over_E", "ipr"]}
    got, i = 0, 0
    while got < NREAL:
        seed = BASE_SEED + ci * 10**7 + N * 1000 + i
        i += 1
        G = gen_seeded(seed)
        if not nx.is_connected(G):
            G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        if G.number_of_nodes() < 0.3 * N:
            continue
        nodes = list(G.nodes())
        frc, deg, E = frc_mean_fast(G, nodes)
        out["frc_mean"].append(frc)
        out["k_mean"].append(float(deg.mean()))
        out["k2_mean"].append(float((deg**2).mean()))
        out["deg2_over_E"].append(float((deg**2).sum() / E))
        out["ipr"].append(mean_ipr(build_tight_binding_hamiltonian(G, W)))
        got += 1
        if got % 100 == 0:
            print(f"  {name}: {got}/{NREAL}", flush=True)
    return out


def caveman_gen(seed):
    rng = np.random.RandomState(seed)
    pairs = factor_pairs(N)
    a, b = pairs[rng.randint(len(pairs))]
    return nx.connected_caveman_graph(a, b)          # deterministic given (a,b)


def ws_gen(seed):
    rng = np.random.RandomState(seed)
    k = int(rng.randint(4, 10))
    p = float(rng.uniform(0.1, 0.5))
    return nx.watts_strogatz_graph(N, k, p, seed=seed)


def analyze(d):
    frc = np.asarray(d["frc_mean"]); ipr = np.asarray(d["ipr"])
    return {
        "n": len(frc),
        "pearson_frc_ipr": float(pearsonr(frc, ipr)[0]),
        "spearman_frc_ipr": float(spearmanr(frc, ipr).correlation),
    }


def main():
    os.makedirs(RES, exist_ok=True)
    jobs = [(3, "Caveman", caveman_gen), (4, "Watts-Strogatz", ws_gen)]
    for ci, name, gen in jobs:
        print(f"running {name} (ci={ci}, N={N}, {NREAL} realizations)...", flush=True)
        d = run_class(ci, name, gen)
        res = analyze(d)
        with open(os.path.join(RES, f"withinclass_{name}_n1000.json"), "w") as f:
            json.dump({"data": d, "analysis": res}, f)
        print(f"  {name}: r={res['pearson_frc_ipr']:+.3f} rho={res['spearman_frc_ipr']:+.3f} n={res['n']}", flush=True)
    print("DONE caveman+ws n1000", flush=True)


if __name__ == "__main__":
    main()
