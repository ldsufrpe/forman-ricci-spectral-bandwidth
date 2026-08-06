#!/usr/bin/env python3
"""
Experiment C — real Anderson-localization physics for the FRC-IPR paper.

Three analyses (see ../plan.md):
  C1 (headline) disorder-resolved within-class partial correlation
                r(<F>,<IPR> | <k>,<k^2>) as a function of disorder W.
  C2 (physics)  finite-size scaling of <IPR> vs N -> exponent tau per class/W.
  C3 (support)  spectral / mobility-edge IPR(E) profile.

Same operator H = -A + diag(eps), eps~U[-W,W] and same full-spectrum mean-IPR
convention as campaign B (experiments/2026-06-20_baseline_partial_control), so C
is directly comparable. Seeded throughout (BASE_SEED = 20260620).

Usage:
  python run.py --smoke
  python run.py --c1            # disorder-resolved partial correlation (N=1000)
  python run.py --c2            # finite-size scaling (N up to 4000)
  python run.py --c3            # spectral / mobility edge
  python run.py --all           # c1, c2, c3 in order
"""
import argparse
import json
import os
import platform
import random
import sys
import time

import numpy as np
import networkx as nx
from scipy.stats import pearsonr, spearmanr
from scipy import linalg

# ---- reuse campaign-B machinery verbatim (identical operator => comparable) ----
SIB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "..", "2026-06-20_baseline_partial_control", "code")
sys.path.insert(0, os.path.abspath(SIB))
from baseline_control import (                     # noqa: E402
    factor_pairs, build_tight_binding_hamiltonian, mean_ipr, create_sbm,
    network_metrics_ext, partial_corr, nested_regression,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
LOG = os.path.join(HERE, "experiment_log.json")
BASE_SEED = 20260620
os.makedirs(RES, exist_ok=True)

# disorder ladder (weak -> strong) for C1; FSS uses the two anchors W in {0.5, 4}
W_LADDER = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]
W_FSS = [0.5, 4.0]
CLASSES = ["Erdős-Rényi", "Barabási-Albert", "SBM", "Caveman", "Watts-Strogatz"]


# ----------------------------- new helpers -----------------------------
def frc_mean_fast(G, nodes=None):
    """Mean augmented Forman-Ricci via A^2 (== edge-loop curvature, but survives
    dense Caveman cliques). F(u,v) = 4 - deg(u) - deg(v) + 3*|common neighbours|."""
    if nodes is None:
        nodes = list(G.nodes())
    A = nx.to_numpy_array(G, nodelist=nodes)
    A2 = A @ A
    deg = A.sum(1)
    iu, ju = np.nonzero(np.triu(A, 1))
    F = 4.0 - deg[iu] - deg[ju] + 3.0 * A2[iu, ju]
    return float(F.mean()), deg, len(iu)


def metrics_fast(G):
    """Degree moments + A^2 curvature, no nx.triangles (safe at large N)."""
    frc, deg, E = frc_mean_fast(G)
    k = float(deg.mean())
    k2 = float((deg ** 2).mean())
    return dict(frc_mean=frc, k_mean=k, k2_mean=k2,
                deg2_over_E=float((deg ** 2).sum() / E))


def ipr_spectrum(H):
    """Full spectrum: eigenvalues and per-state IPR = sum |psi|^4."""
    vals, vecs = linalg.eigh(H)
    ipr = np.sum(np.abs(vecs) ** 4, axis=0)
    return vals, ipr


def make_generators(N):
    """Seeded generators with comparable <k> where possible (Rule N3)."""
    pairs = factor_pairs(N)
    if N <= 100:
        er_p = lambda: np.random.uniform(0.05, 0.30)
        sbm = lambda: create_sbm(4, N // 4, np.random.uniform(0.3, 0.7),
                                 np.random.uniform(0.02, 0.15))
    else:
        er_p = lambda: np.random.uniform(0.005, 0.030)
        sbm = lambda: create_sbm(4, N // 4, np.random.uniform(0.03, 0.07),
                                 np.random.uniform(0.002, 0.015))
    return {
        "Erdős-Rényi": lambda: nx.erdos_renyi_graph(N, er_p()),
        "Barabási-Albert": lambda: nx.barabasi_albert_graph(N, np.random.randint(2, 8)),
        "SBM": sbm,
        "Caveman": lambda: nx.connected_caveman_graph(*pairs[np.random.randint(len(pairs))]),
        "Watts-Strogatz": lambda: nx.watts_strogatz_graph(N, np.random.randint(4, 10),
                                                          np.random.uniform(0.1, 0.5)),
    }


def make_generators_matched(N, kbar=10):
    """Generators with mean degree <k> matched to `kbar` across ALL sizes
    (Rule N3) — required for honest finite-size scaling: otherwise <k> grows
    with N and tau conflates density with localization."""
    k = max(11, kbar + 1)                       # clique size for Caveman (deg ~ k-1)
    l = max(2, round(N / k))                     # number of cliques
    pin = 30.77 / N                              # SBM: <k>~10 with p_in:p_out=10:1
    return {
        "Erdős-Rényi": lambda: nx.erdos_renyi_graph(N, kbar / (N - 1)),
        "Barabási-Albert": lambda: nx.barabasi_albert_graph(N, kbar // 2),
        "SBM": lambda: create_sbm(4, N // 4, pin, pin / 10.0),
        "Caveman": lambda: nx.connected_caveman_graph(l, k),
        "Watts-Strogatz": lambda: nx.watts_strogatz_graph(N, kbar, 0.3),
    }


def gen_graphs(class_name, N, n_graphs, ci, matched=False, topo_seed=0):
    """Deterministically seeded list of connected graphs (giant component, >=0.3N).

    SEEDING FIX (2026-08-03). Until this date only `np.random` was seeded here, which
    fixes the generator PARAMETERS (BA's m, ER's p, WS's k and p_rew, SBM's p_in/p_out,
    Caveman's factor pair) but NOT the topology: the networkx generators are decorated
    with `@py_random_state` and, called with seed=None, draw from Python's global
    `random`, which was never seeded. Measured consequence: two identical calls returned
    1002 vs 1020 edges, and re-running the bandwidth control moved SBM's
    partial r(F,IPR|k,k2) from +0.6012 to +0.5310. Caveman was the sole reproducible
    class, `connected_caveman_graph` being deterministic.

    Seeding both RNGs makes the ensemble reproducible. Results produced BEFORE this fix
    (results/c1_disorder_partial.json, c2_fss*.json, c3_spectral.json,
    bandwidth_control*.json) came from unseeded topologies and cannot be regenerated
    by this function; they are archived as-is.

    `topo_seed` offsets the topology stream only, leaving the parameter sweep fixed, so
    independent topology draws of the SAME design can be generated to measure sampling
    noise (see 2026-08-03_design_bootstrap_ci/code/topology_noise.py).
    """
    gens = make_generators_matched(N) if matched else make_generators(N)
    gen = gens[class_name]
    out, got, i = [], 0, 0
    while got < n_graphs:
        s = BASE_SEED + ci * 10**7 + N * 1000 + i
        np.random.seed(s)
        random.seed(s + topo_seed * 10**9)
        i += 1
        if i > 50 * n_graphs:           # safety against pathological filters
            break
        G = gen()
        if G.number_of_nodes() == 0:
            continue
        if not nx.is_connected(G):
            G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        if G.number_of_nodes() < 0.3 * N:
            continue
        out.append(G)
        got += 1
    return out


# ----------------------------- C1 -----------------------------
def run_c1(N=1000, n_graphs=150, W_list=W_LADDER, topo_seed=0,
           outfile="c1_disorder_partial.json"):
    """Disorder-resolved within-class partial correlation. For each class build a
    graph sweep once; for each W redraw the disorder diagonal and measure per-graph
    mean IPR. Report raw/partial r and triangle dR^2 as functions of W."""
    t0 = time.time()
    result = {"N": N, "n_graphs": n_graphs, "W_list": W_list,
              "topo_seed": topo_seed, "classes": {}}
    for ci, cname in enumerate(CLASSES):
        graphs = gen_graphs(cname, N, n_graphs, ci, topo_seed=topo_seed)
        # structural metrics (W-independent) — use full nx metrics at N=1000
        # (tractable) so clustering is available for the 3-control partial.
        mt = []
        for G in graphs:
            try:
                m = network_metrics_ext(G)
            except Exception:
                m = metrics_fast(G); m["clustering"] = float("nan"); m["tri_density"] = float("nan")
            mt.append(m)
        frc = np.array([m["frc_mean"] for m in mt])
        k = np.array([m["k_mean"] for m in mt])
        k2 = np.array([m["k2_mean"] for m in mt])
        C = np.array([m["clustering"] for m in mt])
        T = np.array([m["tri_density"] for m in mt])
        perW = {}
        for W in W_list:
            ipr = np.empty(len(graphs))
            for gi, G in enumerate(graphs):
                np.random.seed(BASE_SEED + ci * 10**7 + N + int(W * 1000) + gi)
                ipr[gi] = mean_ipr(build_tight_binding_hamiltonian(G, W))
            rec = {
                "_ipr": ipr.tolist(),          # popped into per_graph below
                "mean_ipr": float(ipr.mean()),
                "raw_r": float(pearsonr(frc, ipr)[0]),
                "raw_rho": float(spearmanr(frc, ipr)[0]),
                "partial_r_given_k_k2": partial_corr(frc, ipr, [k, k2]),
                "degree_r": float(pearsonr(k, ipr)[0]),
            }
            if np.all(np.isfinite(C)) and len(graphs) >= 6:
                rec["partial_r_given_k_k2_C"] = partial_corr(frc, ipr, [k, k2, C])
                rec["triangle_dR2"] = nested_regression(ipr, [k, k2], T)
            perW[str(W)] = rec
            print(f"  [C1] {cname:16s} W={W:5.2f}  raw r={rec['raw_r']:+.3f}  "
                  f"partial r|deg={rec['partial_r_given_k_k2']:+.3f}  "
                  f"<IPR>={rec['mean_ipr']:.4f}", flush=True)
        result["classes"][cname] = {
            "n": len(graphs),
            "frc_mean_avg": float(frc.mean()),
            "k_mean_avg": float(k.mean()),
            "perW": perW,
            # PER-GRAPH ARRAYS (2026-08-03). These were built in memory and discarded
            # on every run before this date, so no archived campaign can be re-analysed
            # at the graph level: no clustered bootstrap, no per-cell CI or p-value, no
            # collinearity diagnostic. Persisted here as the structural vectors (W-independent)
            # plus one IPR vector per disorder strength.
            "per_graph": {
                "frc": frc.tolist(), "k": k.tolist(), "k2": k2.tolist(),
                "C": C.tolist(), "T": T.tolist(),
                "ipr": {str(W): perW[str(W)].pop("_ipr") for W in W_list},
            },
        }
    result["wallclock_s"] = time.time() - t0
    with open(os.path.join(RES, outfile), "w") as f:
        json.dump(result, f, indent=2)
    _log("c1", {"N": N, "n_graphs": n_graphs, "nW": len(W_list)}, result["wallclock_s"])
    return result


# ----------------------------- C2 -----------------------------
def run_c2(sizes=(500, 1000, 2000, 4000), seeds_by_size=None, W_list=W_FSS,
           matched=False, outfile="c2_fss.json"):
    """Finite-size scaling of disorder-averaged <IPR> vs N; tau per (class, W)
    with bootstrap CI from the seed ensemble. matched=True uses <k>-matched
    generators (Rule N3) so tau measures localization, not density."""
    t0 = time.time()
    if seeds_by_size is None:
        seeds_by_size = {500: 30, 1000: 30, 2000: 30, 4000: 20}
    result = {"sizes": list(sizes), "W_list": W_list, "matched_degree": matched,
              "seeds_by_size": seeds_by_size, "classes": {}}
    # ---- global progress bar (each diagonalization = one work unit) ----
    total = len(CLASSES) * sum(seeds_by_size[N] for N in sizes) * len(W_list)
    done = [0]
    TTY = sys.stdout.isatty()

    def _cols():
        try:
            return os.get_terminal_size().columns
        except OSError:
            return 80

    def _bar(tag=""):
        if not TTY:                       # redirected to a file/nohup: no \r spam
            return
        f = done[0] / total
        el = time.time() - t0
        eta = (el / f - el) if f > 0 else 0.0
        nb = int(f * 10)
        line = (f"  {done[0]}/{total} [{100*f:.0f}%] |{'#'*nb}{'.'*(10-nb)}| "
                f"ETA {eta/60:.0f}m {tag}")
        cols = _cols()
        line = line[:cols - 1]
        sys.stdout.write("\r" + line + " " * max(0, cols - 1 - len(line)))
        sys.stdout.flush()

    def _clear_bar():
        if TTY:
            sys.stdout.write("\r" + " " * (_cols() - 1) + "\r")

    for ci, cname in enumerate(CLASSES):
        per = {str(W): {"N": [], "mean_ipr": [], "sem_ipr": [], "ipr_samples": [],
                        "frc_mean": [], "k_mean": []} for W in W_list}
        for N in sizes:
            ns = seeds_by_size[N]
            graphs = gen_graphs(cname, N, ns, ci, matched=matched)
            ff = [frc_mean_fast(G) for G in graphs]
            frcs = np.array([x[0] for x in ff])
            kbars = np.array([x[1].mean() for x in ff])
            for W in W_list:
                ipr = np.empty(len(graphs))
                for gi, G in enumerate(graphs):
                    np.random.seed(BASE_SEED + ci * 10**7 + N + int(W * 1000) + gi)
                    ipr[gi] = mean_ipr(build_tight_binding_hamiltonian(G, W))
                    done[0] += 1
                    _bar(f"{cname[:3]} N={N} W={W:g}")
                d = per[str(W)]
                d["N"].append(N)
                d["mean_ipr"].append(float(ipr.mean()))
                d["sem_ipr"].append(float(ipr.std(ddof=1) / np.sqrt(len(ipr))))
                d["ipr_samples"].append(ipr.tolist())
                d["frc_mean"].append(float(frcs.mean()))
                d["k_mean"].append(float(kbars.mean()))
                _clear_bar()
                print(f"  [C2] [{100*done[0]/total:5.1f}%] {cname:16s} N={N:5d} "
                      f"W={W:4.1f}  <IPR>={ipr.mean():.5f}  <F>={frcs.mean():+.2f}  "
                      f"<k>={kbars.mean():.1f}", flush=True)
                _bar(f"{cname[:3]} N={N} W={W:g}")
        # tau fit + bootstrap CI (resample seeds at each N)
        for W in W_list:
            d = per[str(W)]
            Ns = np.array(d["N"], float)
            logN = np.log(Ns)
            tau = float(np.polyfit(logN, np.log(d["mean_ipr"]), 1)[0])
            boots = []
            samples = d["ipr_samples"]
            for b in range(2000):
                rng = np.random.RandomState(BASE_SEED + 7 * b)
                means = []
                for arr in samples:
                    a = np.asarray(arr)
                    means.append(a[rng.randint(0, len(a), len(a))].mean())
                boots.append(np.polyfit(logN, np.log(means), 1)[0])
            d["tau"] = tau
            d["tau_ci"] = [float(np.percentile(boots, 2.5)),
                           float(np.percentile(boots, 97.5))]
            d.pop("ipr_samples")          # keep JSON small
            _clear_bar()
            print(f"  [C2] {cname:16s} W={W:4.1f}  tau={tau:+.3f} "
                  f"CI[{d['tau_ci'][0]:+.3f},{d['tau_ci'][1]:+.3f}]", flush=True)
        result["classes"][cname] = per
    result["wallclock_s"] = time.time() - t0
    with open(os.path.join(RES, outfile), "w") as f:
        json.dump(result, f, indent=2)
    _log("c2" + ("_matched" if matched else ""),
         {"sizes": list(sizes), "W_list": W_list, "matched": matched},
         result["wallclock_s"])
    return result


# ----------------------------- C3 -----------------------------
def run_c3(N=2000, W=4.0, classes=("Erdős-Rényi", "Barabási-Albert", "Caveman"),
           n_graphs=8, nbins=40):
    """Spectral / mobility-edge profile: per-state IPR binned by eigenvalue."""
    t0 = time.time()
    result = {"N": N, "W": W, "nbins": nbins, "classes": {}}
    for ci, cname in enumerate(CLASSES):
        if cname not in classes:
            continue
        graphs = gen_graphs(cname, N, n_graphs, ci)
        all_E, all_I = [], []
        for gi, G in enumerate(graphs):
            np.random.seed(BASE_SEED + ci * 10**7 + N + int(W * 1000) + gi)
            H = build_tight_binding_hamiltonian(G, W)
            E, I = ipr_spectrum(H)
            all_E.append(E); all_I.append(I)
        E = np.concatenate(all_E); I = np.concatenate(all_I)
        lo, hi = np.percentile(E, 1), np.percentile(E, 99)
        edges = np.linspace(lo, hi, nbins + 1)
        cen = 0.5 * (edges[:-1] + edges[1:])
        which = np.clip(np.digitize(E, edges) - 1, 0, nbins - 1)
        prof = np.array([I[which == b].mean() if np.any(which == b) else np.nan
                         for b in range(nbins)])
        # band edge = outer 20% of the window, center = inner 20%
        span = hi - lo
        edge_mask = (E < lo + 0.2 * span) | (E > hi - 0.2 * span)
        cent_mask = (E > lo + 0.4 * span) & (E < hi - 0.4 * span)
        result["classes"][cname] = {
            "n_graphs": len(graphs),
            "bin_centers": cen.tolist(),
            "ipr_profile": prof.tolist(),
            "edge_ipr": float(np.nanmean(I[edge_mask])),
            "center_ipr": float(np.nanmean(I[cent_mask])),
            "edge_over_center": float(np.nanmean(I[edge_mask]) / np.nanmean(I[cent_mask])),
            "frc_mean": float(np.mean([frc_mean_fast(G)[0] for G in graphs])),
        }
        r = result["classes"][cname]
        print(f"  [C3] {cname:16s} edge/center IPR={r['edge_over_center']:.2f}  "
              f"<F>={r['frc_mean']:+.2f}", flush=True)
    result["wallclock_s"] = time.time() - t0
    with open(os.path.join(RES, "c3_spectral.json"), "w") as f:
        json.dump(result, f, indent=2)
    _log("c3", {"N": N, "W": W}, result["wallclock_s"])
    return result


# ----------------------------- smoke -----------------------------
def smoke():
    print("== SMOKE ==", flush=True)
    # 1. operator sanity
    G = nx.erdos_renyi_graph(50, 0.2, seed=1)
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    np.random.seed(0)
    H = build_tight_binding_hamiltonian(G, 0.5)
    assert np.allclose(H, H.T), "H not symmetric"
    off = H - np.diag(np.diag(H))
    assert set(np.unique(off)).issubset({0.0, -1.0}), "off-diag not -A"
    assert np.all(np.abs(np.diag(H)) <= 0.5 + 1e-12), "disorder out of range"
    # 2. IPR convention
    mi = mean_ipr(H)
    vals, ipr = ipr_spectrum(H)
    assert abs(mi - ipr.mean()) < 1e-12, "mean_ipr != ipr_spectrum mean"
    assert 1.0 / H.shape[0] - 1e-9 <= mi <= 1.0 + 1e-9, "IPR out of [1/N,1]"
    # 3. A^2 curvature == edge-loop curvature
    nodes = list(G.nodes())
    f_fast = frc_mean_fast(G, nodes)[0]
    f_loop = network_metrics_ext(G)["frc_mean"]
    assert abs(f_fast - f_loop) < 1e-9, f"A^2 frc {f_fast} != loop {f_loop}"
    # 4. seeded reproducibility
    np.random.seed(123); a = mean_ipr(build_tight_binding_hamiltonian(G, 0.5))
    np.random.seed(123); b = mean_ipr(build_tight_binding_hamiltonian(G, 0.5))
    assert a == b, "not reproducible under fixed seed"
    print(f"  ops ok | mean_ipr={mi:.4f} | frc(A2)={f_fast:.3f}=={f_loop:.3f} | repro ok", flush=True)
    # 5/6. tiny end-to-end of each analysis on N=200, 2 classes
    global CLASSES
    saved = CLASSES
    CLASSES = ["Erdős-Rényi", "Barabási-Albert"]
    try:
        run_c1(N=200, n_graphs=4, W_list=[0.5, 4.0])
        run_c2(sizes=(200, 400), seeds_by_size={200: 4, 400: 4}, W_list=[0.5])
        run_c3(N=200, W=4.0, classes=("Erdős-Rényi", "Barabási-Albert"), n_graphs=2, nbins=10)
    finally:
        CLASSES = saved
    print("== SMOKE PASSED ==", flush=True)


# ----------------------------- logging -----------------------------
def _log(stage, params, wall):
    entry = {"stage": stage, "params": params, "wallclock_s": wall,
             "seed_base": BASE_SEED, "status": "success",
             "python": platform.python_version()}
    log = []
    if os.path.exists(LOG):
        try:
            log = json.load(open(LOG))
        except Exception:
            log = []
    log.append(entry)
    json.dump(log, open(LOG, "w"), indent=2)


def write_system_info():
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "networkx": nx.__version__,
        "n_cpu": os.cpu_count(),
    }
    try:
        import scipy
        info["scipy"] = scipy.__version__
    except Exception:
        pass
    json.dump(info, open(os.path.join(HERE, "env", "system_info.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--c1", action="store_true")
    ap.add_argument("--c2", action="store_true")
    ap.add_argument("--c2fix", action="store_true",
                    help="C2 finite-size scaling with <k>-matched generators")
    ap.add_argument("--c2strong", action="store_true",
                    help="C2 FSS, <k>-matched, strong-disorder ladder W={4..20} "
                         "to seek the genuine Anderson transition (tau: -1 -> 0)")
    ap.add_argument("--c3", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    write_system_info()
    if args.smoke:
        smoke(); return
    if args.all or args.c1:
        print("\n### C1 disorder-resolved partial correlation ###", flush=True)
        run_c1()
    if args.all or args.c2:
        print("\n### C2 finite-size scaling ###", flush=True)
        run_c2()
    if args.c2fix:
        print("\n### C2 finite-size scaling (<k>-matched) ###", flush=True)
        run_c2(matched=True, outfile="c2_fss_matched.json")
    if args.c2strong:
        print("\n### C2 FSS strong-disorder ladder (<k>-matched) ###", flush=True)
        run_c2(matched=True, W_list=[4.0, 8.0, 12.0, 16.0, 20.0],
               seeds_by_size={500: 25, 1000: 20, 2000: 12, 4000: 6},
               outfile="c2_fss_strong.json")
    if args.all or args.c3:
        print("\n### C3 spectral / mobility edge ###", flush=True)
        run_c3()
    if not (args.all or args.c1 or args.c2 or args.c3):
        ap.error("choose --smoke / --c1 / --c2 / --c3 / --all")


if __name__ == "__main__":
    main()
