#!/usr/bin/env python3
"""
Baseline (degree included) + decisive partial-correlation control.

Closes task #1 (G1: rebuild the 4-predictor baseline / Table 4 / Fig 4 with
degree saved) and task #2 (does FRC predict IPR beyond degree?).

Two mixes:
  Mix A = ER + BA + SBM        (low clustering; reproduces manuscript Table 4)
  Mix B = ER + WS + Caveman    (spans clustering; triangle term has variance)

Core physics identical to ../2026-03-03_frc_ipr_localization/code/Geocalc_*.py
(functions copied verbatim so the script is standalone). Seeded for
reproducibility (gap G3).

Usage:
  python baseline_control.py --smoke               # tiny sanity run
  python baseline_control.py --n 100 --realizations 1000
  python baseline_control.py --n 1000 --realizations 1000
"""
import argparse
import json
import os
import numpy as np
import networkx as nx
from scipy import linalg
from scipy.stats import pearsonr, spearmanr, f as fdist

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
BASE_SEED = 20260620


# ---------- core (verbatim from migrated code) ----------
def factor_pairs(k):
    pairs = []
    for n in range(2, int(k**0.5) + 1):
        if k % n == 0:
            m = k // n
            pairs.append((n, m))
            if n != m:
                pairs.append((m, n))
    return pairs


def forman_ricci_curvature(G):
    frc = {}
    for u, v in G.edges():
        tri = len(set(G.neighbors(u)) & set(G.neighbors(v)))
        frc[(u, v)] = 4 - G.degree(u) - G.degree(v) + 3 * tri
    return frc


def build_tight_binding_hamiltonian(G, W):
    N = G.number_of_nodes()
    nodes = list(G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    H = np.zeros((N, N))
    for u, v in G.edges():
        i, j = idx[u], idx[v]
        H[i, j] = -1.0
        H[j, i] = -1.0
    np.fill_diagonal(H, np.random.uniform(-W, W, N))
    return H


def mean_ipr(H):
    _, vecs = linalg.eigh(H)
    return float(np.mean(np.sum(np.abs(vecs)**4, axis=0)))


def create_sbm(n_comm, per_comm, p_in, p_out, seed=None):
    sizes = [per_comm] * n_comm
    probs = np.full((n_comm, n_comm), p_out)
    np.fill_diagonal(probs, p_in)
    return nx.stochastic_block_model(sizes, probs, seed=seed)


# ---------- extended metrics (adds k2 and triangle density) ----------
def network_metrics_ext(G):
    degs = np.array([d for _, d in G.degree()], dtype=float)
    E = G.number_of_edges()
    frc = np.mean(list(forman_ricci_curvature(G).values()))
    n_tri = sum(nx.triangles(G).values()) / 3.0
    # triangle density T s.t.  <F> = 4 - (sum deg^2)/E + 3T   (manuscript identity)
    T = (3.0 * n_tri) / E
    return dict(
        frc_mean=float(frc),
        k_mean=float(degs.mean()),
        k2_mean=float((degs**2).mean()),
        clustering=float(nx.average_clustering(G)),
        tri_density=float(T),
        deg2_over_E=float((degs**2).sum() / E),  # = 2<k^2>/<k>
    )


# ---------- generators per mix / size ----------
def generators(mix, N):
    if mix == "A":  # low clustering, reproduces Table 4
        if N <= 100:
            return [
                ("BA", lambda: nx.barabasi_albert_graph(N, np.random.randint(2, 8))),
                ("ER", lambda: nx.erdos_renyi_graph(N, np.random.uniform(0.05, 0.3))),
                ("SBM", lambda: create_sbm(4, N // 4, np.random.uniform(0.3, 0.7), np.random.uniform(0.02, 0.15))),
            ]
        return [
            ("BA", lambda: nx.barabasi_albert_graph(N, np.random.randint(2, 8))),
            ("ER", lambda: nx.erdos_renyi_graph(N, np.random.uniform(0.005, 0.030))),
            ("SBM", lambda: create_sbm(4, N // 4, np.random.uniform(0.03, 0.07), np.random.uniform(0.002, 0.015))),
        ]
    # mix B: spans clustering
    pairs = factor_pairs(N)
    if N <= 100:
        er = lambda: nx.erdos_renyi_graph(N, np.random.uniform(0.05, 0.3))
    else:
        er = lambda: nx.erdos_renyi_graph(N, np.random.uniform(0.005, 0.030))
    return [
        ("ER", er),
        ("WS", lambda: nx.watts_strogatz_graph(N, np.random.randint(4, 10), np.random.uniform(0.1, 0.5))),
        ("Caveman", lambda: nx.connected_caveman_graph(*pairs[np.random.randint(len(pairs))])),
    ]


def run_mix(mix, N, n_real, W=0.5):
    gens = generators(mix, N)
    out = {k: [] for k in ["cls", "frc_mean", "k_mean", "k2_mean", "clustering",
                           "tri_density", "deg2_over_E", "ipr"]}
    got = 0
    i = 0
    while got < n_real:
        np.random.seed(BASE_SEED + (0 if mix == "A" else 10**6) + N * 1000 + i)
        i += 1
        name, gen = gens[np.random.randint(len(gens))]
        G = gen()
        if not nx.is_connected(G):
            G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        if G.number_of_nodes() < 0.3 * N:
            continue
        m = network_metrics_ext(G)
        out["cls"].append(name)
        for k in ["frc_mean", "k_mean", "k2_mean", "clustering", "tri_density", "deg2_over_E"]:
            out[k].append(m[k])
        out["ipr"].append(mean_ipr(build_tight_binding_hamiltonian(G, W)))
        got += 1
    return out


# ---------- statistics ----------
def _resid(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta, beta


def partial_corr(x, y, controls):
    """Pearson r between x and y after linearly removing `controls` (list of arrays)."""
    n = len(x)
    X = np.column_stack([np.ones(n)] + [np.asarray(c, float) for c in controls])
    rx, _ = _resid(np.asarray(x, float), X)
    ry, _ = _resid(np.asarray(y, float), X)
    return float(pearsonr(rx, ry)[0])


def nested_regression(y, base_cols, extra_col):
    """R^2 of y ~ base vs y ~ base+extra; ΔR^2 and F-test for the extra term."""
    y = np.asarray(y, float)
    n = len(y)
    Xb = np.column_stack([np.ones(n)] + [np.asarray(c, float) for c in base_cols])
    Xf = np.column_stack([Xb, np.asarray(extra_col, float)])
    rb, _ = _resid(y, Xb)
    rf, _ = _resid(y, Xf)
    sse_b, sse_f = float(rb @ rb), float(rf @ rf)
    sst = float(((y - y.mean())**2).sum())
    r2b, r2f = 1 - sse_b / sst, 1 - sse_f / sst
    p_b, p_f = Xb.shape[1], Xf.shape[1]
    Fstat = ((sse_b - sse_f) / (p_f - p_b)) / (sse_f / (n - p_f))
    pval = float(fdist.sf(Fstat, p_f - p_b, n - p_f))
    return dict(R2_base=r2b, R2_full=r2f, dR2=r2f - r2b, F=float(Fstat), p=pval, n=n)


def analyze(data):
    frc = np.array(data["frc_mean"]); ipr = np.array(data["ipr"])
    k = np.array(data["k_mean"]); k2 = np.array(data["k2_mean"])
    C = np.array(data["clustering"]); T = np.array(data["tri_density"])
    deg = np.array(data["k_mean"])
    res = {
        "n": len(frc),
        "pearson": {
            "frc_vs_ipr": float(pearsonr(frc, ipr)[0]),
            "clustering_vs_ipr": float(pearsonr(C, ipr)[0]),
            "degree_vs_ipr": float(pearsonr(deg, ipr)[0]),
            "frc_vs_clustering": float(pearsonr(frc, C)[0]),
        },
        # decisive: partial r of FRC with IPR controlling degree moments only
        # (NOT clustering: leave the triangle part inside FRC)
        "partial_frc_ipr_given_k_k2": partial_corr(frc, ipr, [k, k2]),
        "partial_frc_ipr_given_k_k2_C": partial_corr(frc, ipr, [k, k2, C]),
        # does the triangle term add R^2 beyond degree moments?
        "triangle_added_value": nested_regression(ipr, [k, k2], T),
        # identity residual: <F> ?= 4 - deg2_over_E + 3T
        "identity_max_resid": float(np.max(np.abs(
            frc - (4 - np.array(data["deg2_over_E"]) + 3 * T)))),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--realizations", type=int, default=1000)
    ap.add_argument("--W", type=float, default=0.5)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    N = 100 if a.smoke else a.n
    nreal = 30 if a.smoke else a.realizations

    summary = {}
    for mix in ("A", "B"):
        data = run_mix(mix, N, nreal, a.W)
        res = analyze(data)
        summary[f"mix{mix}_n{N}"] = res
        if not a.smoke:
            with open(os.path.join(RES, f"mix{mix}_n{N}.json"), "w") as f:
                json.dump({"data": data, "analysis": res}, f)
        print(f"\n=== Mix {mix}  N={N}  n={res['n']} ===")
        print("  Pearson:", {k: round(v, 3) for k, v in res["pearson"].items()})
        print(f"  partial r(FRC,IPR | k,k2)     = {res['partial_frc_ipr_given_k_k2']:+.3f}")
        print(f"  partial r(FRC,IPR | k,k2,C)   = {res['partial_frc_ipr_given_k_k2_C']:+.3f}")
        tv = res["triangle_added_value"]
        print(f"  triangle ΔR² over degree-only = {tv['dR2']:+.3f}  (R²:{tv['R2_base']:.3f}->{tv['R2_full']:.3f}, F={tv['F']:.1f}, p={tv['p']:.1e})")
        print(f"  identity max residual         = {res['identity_max_resid']:.2e}")

    if a.smoke:
        print("\n[smoke OK]")
    else:
        with open(os.path.join(RES, f"partial_correlation_summary_n{N}.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nwrote results/*_n{N}.json")


if __name__ == "__main__":
    main()
