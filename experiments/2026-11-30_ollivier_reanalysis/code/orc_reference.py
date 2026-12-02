#!/usr/bin/env python3
"""Independent checks of the library: V4, V5, V6 of plan.md. Card R3-1.

Runs in the PROJECT .venv (scipy 1.17.0, HiGHS), never in env/.venv-orc, so the
reference shares no code with GraphRicciCurvature/POT:

  --sample   writes results/ref_sample.json: seed 20261130, in each class (ER, BA, SBM,
             WS) graphs 0, 59, 119, 100 edges drawn without replacement from the
             canonical edges plus the edge of largest d_x + d_y (101 per graph).
  --check    V4: W1 by scipy.optimize.linprog (HiGHS dual simplex) with BFS distances
                 restricted to the two supports, kappa = 1 - W1, against the library
                 at alpha = 0.5, to 1e-8 on every sampled edge.
             V5: on every edge of every graph, membership in a 3-, 4- or 5-cycle from
                 C = A M A with M[u,w] = 1 iff d(u,w) <= 2; equality
                 kappa = 1/dx + 1/dy - 1 to 1e-9 outside short cycles, and the lower
                 bound kappa >= 1/dx + 1/dy - 1 - 1e-9 on every edge (plan.md, App. A).
                 Also Delta = <kappa> - (2/<k> - 1) per graph (descriptive, P3).
             V6: kappa_0.75 / 0.25 = kappa_0.5 / 0.5 to 1e-9 on the sample (library at
                 both alpha), and the LP at alpha = 0.75 against the library to 1e-8.
  --smoke    V4 on 20 edges and V5 on all edges of the smoke graphs that have kappa.

Arbitration (plan.md): if V5 fails where V4 passes, the derivation is wrong, not the
library; if V6's ratio fails while the LP agrees with the library at both alpha, the
reading of the theorem is wrong. Neither stops the Ollivier analysis; V4 does.
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import shortest_path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_orc as O  # noqa: E402

TOL_V4 = 1e-8
TOL_V5 = 1e-9
TOL_V6_RATIO = 1e-9
TOL_V6_LP = 1e-8


class GraphView:
    """Node index map, adjacency lists and BFS distances of one stored graph."""

    def __init__(self, nodes, edges, need_D=True):
        self.nodes = nodes
        self.idx = {int(v): j for j, v in enumerate(nodes)}
        n = len(nodes)
        iu = np.array([self.idx[int(u)] for u, _ in edges])
        iv = np.array([self.idx[int(v)] for _, v in edges])
        data = np.ones(2 * len(iu))
        self.A = csr_matrix((data, (np.r_[iu, iv], np.r_[iv, iu])), shape=(n, n))
        self.nbrs = [self.A.indices[self.A.indptr[j]:self.A.indptr[j + 1]] for j in range(n)]
        self.deg = np.diff(self.A.indptr)
        self.D = shortest_path(self.A, unweighted=True, directed=False) if need_D else None


def w1_lp(gv, x, y, alpha):
    """Exact W1 between mu_x and mu_y (idleness alpha) by HiGHS; x, y are indices."""
    Sx = np.r_[x, gv.nbrs[x]]
    Sy = np.r_[y, gv.nbrs[y]]
    mx = np.r_[alpha, np.full(len(Sx) - 1, (1 - alpha) / (len(Sx) - 1))]
    my = np.r_[alpha, np.full(len(Sy) - 1, (1 - alpha) / (len(Sy) - 1))]
    C = gv.D[np.ix_(Sx, Sy)]
    m, n = C.shape
    var = np.arange(m * n)
    rows = np.r_[np.repeat(np.arange(m), n), m + np.tile(np.arange(n), m)]
    cols = np.r_[var, var]
    A = coo_matrix((np.ones(2 * m * n), (rows, cols)), shape=(m + n, m * n)).tocsr()
    res = linprog(C.ravel(), A_eq=A, b_eq=np.r_[mx, my], bounds=(0, None),
                  method="highs-ds",
                  options={"primal_feasibility_tolerance": 1e-10,
                           "dual_feasibility_tolerance": 1e-10})
    if res.status != 0:
        raise RuntimeError(f"HiGHS status {res.status}: {res.message}")
    return float(res.fun)


def kappa_lp(gv, u, v, alpha):
    x, y = gv.idx[int(u)], gv.idx[int(v)]
    return 1.0 - w1_lp(gv, x, y, alpha) / gv.D[x, y]


def load_kappa(slug, i, outdir):
    return np.load(os.path.join(outdir, "edge_kappa", slug, f"g{i:03d}.npy"))


# ---------------------------------------------------------------- sample
def make_sample(root, per_graph=O.SAMPLE_PER_GRAPH, graphs=O.SAMPLE_GRAPHS, classes=None,
                seed=O.SAMPLE_SEED):
    rng = np.random.default_rng(seed)
    out = {"seed": seed, "per_graph": per_graph, "plus": "edge of largest d_x + d_y "
           "(first in canonical order on ties)", "graphs": []}
    for c in classes or O.CLASSES:
        st = O.EdgeStore(c, root)
        for g in graphs:
            nl, el = st.graph_arrays(g)
            can = O.canonical_edges(el).astype(np.int64)
            gv = GraphView(nl, el, need_D=False)
            s = gv.deg[[gv.idx[int(u)] for u in can[:, 0]]] + \
                gv.deg[[gv.idx[int(v)] for v in can[:, 1]]]
            jmax = int(np.argmax(s))
            pool = np.delete(np.arange(len(can)), jmax)
            pick = np.sort(rng.choice(pool, size=per_graph, replace=False))
            pos = pick.tolist() + [jmax]
            out["graphs"].append({"class": O.SLUG[c], "graph": g, "positions": pos,
                                  "edges": can[pos].tolist(),
                                  "max_degree_sum": int(s[jmax])})
    return out


# ---------------------------------------------------------------- V4 / V6
def v4(sample, root, outdir, alpha=O.ALPHA, lib_vals=None):
    rows, maxdev, n = [], 0.0, 0
    for g in sample["graphs"]:
        c = O.BY_SLUG[g["class"]]
        nl, el = O.EdgeStore(c, root).graph_arrays(g["graph"])
        gv = GraphView(nl, el)
        if lib_vals is None:
            kap = load_kappa(g["class"], g["graph"], outdir)[g["positions"]]
        else:
            kap = np.asarray(lib_vals[(g["class"], g["graph"])])
        lp = np.array([kappa_lp(gv, u, v, alpha) for u, v in g["edges"]])
        dev = np.abs(lp - kap)
        maxdev = max(maxdev, float(dev.max()))
        n += len(dev)
        rows.append({"class": g["class"], "graph": g["graph"], "edges": len(dev),
                     "max_abs_dev": float(dev.max()),
                     "kappa_lp_largest_degree_edge": float(lp[-1])})
        print(f"[V4 a={alpha}] {g['class']} g{g['graph']:03d} {len(dev)} edges "
              f"max|dev|={dev.max():.2e}", flush=True)
    return {"alpha": alpha, "passed": maxdev <= TOL_V4, "tolerance": TOL_V4,
            "items_examined": n, "max_abs_dev": maxdev, "graphs": rows}


def v6(sample, root, outdir):
    lib75 = O.read_json(os.path.join(outdir, "v6_alpha075.json"))
    vals75 = {(g["class"], g["graph"]): g["kappa"] for g in lib75["graphs"]}
    maxdev, n = 0.0, 0
    rows = []
    for g in sample["graphs"]:
        k50 = load_kappa(g["class"], g["graph"], outdir)[g["positions"]]
        k75 = np.asarray(vals75[(g["class"], g["graph"])])
        dev = np.abs(k75 / (1 - 0.75) - k50 / (1 - 0.5))
        maxdev = max(maxdev, float(dev.max()))
        n += len(dev)
        rows.append({"class": g["class"], "graph": g["graph"], "edges": len(dev),
                     "max_abs_dev_lly": float(dev.max())})
    lp = v4(sample, root, outdir, alpha=0.75, lib_vals=vals75)
    return {"ratio": {"passed": maxdev <= TOL_V6_RATIO, "tolerance": TOL_V6_RATIO,
                      "items_examined": n, "max_abs_dev": maxdev, "graphs": rows,
                      "statement": "kappa_0.75/(1-0.75) = kappa_0.5/(1-0.5) = kappa_LLY "
                                   "(Bourne et al., arXiv:1704.04398, p. 2)"},
            "lp_alpha075": lp,
            "passed": maxdev <= TOL_V6_RATIO and lp["passed"]}


# ---------------------------------------------------------------- V5
def v5_graph(nodes, edges, kap):
    gv = GraphView(nodes, edges, need_D=False)
    n = len(nodes)
    A = gv.A.toarray()
    A2 = A @ A
    M = ((A2 + A + np.eye(n)) > 0).astype(float)
    C = A @ M @ A
    can = O.canonical_edges(edges).astype(np.int64)
    iu = np.array([gv.idx[int(u)] for u in can[:, 0]])
    iv = np.array([gv.idx[int(v)] for v in can[:, 1]])
    du, dv = gv.deg[iu].astype(float), gv.deg[iv].astype(float)
    count = C[iu, iv] - du - dv + 1.0
    short = count > 0.5
    lower = 1.0 / du + 1.0 / dv - 1.0
    excess = kap - lower
    kbar = 2.0 * len(can) / n
    delta = float(np.mean(kap)) - (2.0 / kbar - 1.0)
    return {"edges": int(len(can)), "tree_edges": int((~short).sum()),
            "frac_short": float(short.mean()),
            "max_tree_dev": float(np.abs(excess[~short]).max()) if (~short).any() else 0.0,
            "min_margin": float(excess.min()),
            "delta": delta, "delta_check": abs(delta - float(np.mean(excess)))}


def v5(root, outdir, classes=None, graphs=None):
    per, tot_edges, tot_tree, maxdev, minmarg, maxchk = {}, 0, 0, 0.0, np.inf, 0.0
    for c in classes or O.CLASSES:
        slug = O.SLUG[c]
        st = O.EdgeStore(c, root)
        rec = {"delta": [], "frac_short": [], "tree_edges": [], "edges": []}
        for i in (graphs if graphs is not None else range(st.n_graphs)):
            nl, el = st.graph_arrays(i)
            r = v5_graph(nl, el, load_kappa(slug, i, outdir))
            for q in rec:
                rec[q].append(r[q])
            tot_edges += r["edges"]
            tot_tree += r["tree_edges"]
            maxdev = max(maxdev, r["max_tree_dev"])
            minmarg = min(minmarg, r["min_margin"])
            maxchk = max(maxchk, r["delta_check"])
        per[slug] = rec
        print(f"[V5] {slug}: {sum(rec['edges'])} edges, {sum(rec['tree_edges'])} outside short "
              f"cycles, mean frac_short={np.mean(rec['frac_short']):.3f}", flush=True)
    ok = maxdev <= TOL_V5 and minmarg >= -TOL_V5
    return {"passed": bool(ok), "tolerance": TOL_V5, "items_examined": tot_edges,
            "edges_outside_short_cycles": tot_tree, "max_abs_dev_outside": maxdev,
            "min_margin_all_edges": float(minmarg), "max_delta_identity_check": maxchk,
            "per_graph": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t_start, t0 = O.now_iso(), time.time()
    if a.smoke:
        root = outdir = os.path.join(O.RES, "smoke")
        have = [c for c in O.CLASSES
                if os.path.exists(os.path.join(outdir, "edge_kappa", O.SLUG[c], "g000.npy"))]
        sample = make_sample(root, per_graph=20, graphs=(0,),
                             classes=[c for c in have if O.SLUG[c] == "WS"])
        rep = {"V4": v4(sample, root, outdir), "V5": v5(root, outdir, have, [0])}
        rep["passed"] = rep["V4"]["passed"] and rep["V5"]["passed"]
        rep["run_record"] = O.run_record(
            "code/orc_reference.py --smoke", t_start, t0, time.time(), "success", 0,
            {"sample_per_graph": 20, "classes_V5": [O.SLUG[c] for c in have]},
            {"sample": O.SAMPLE_SEED}, {"data_files": ["results/smoke/edges_*.npz"]},
            {"result_files": ["results/smoke/reference_smoke.json"]})
        O.write_json(os.path.join(outdir, "reference_smoke.json"), rep)
        print(f"smoke V4 passed={rep['V4']['passed']} ({rep['V4']['items_examined']} edges, "
              f"max {rep['V4']['max_abs_dev']:.2e}); V5 passed={rep['V5']['passed']} "
              f"({rep['V5']['items_examined']} edges)")
        sys.exit(0 if rep["passed"] else 3)
    if a.sample:
        s = make_sample(O.DATA)
        s["run_record"] = O.run_record(
            "code/orc_reference.py --sample", t_start, t0, time.time(), "success", 0,
            {"graphs": list(O.SAMPLE_GRAPHS), "per_graph": O.SAMPLE_PER_GRAPH},
            {"sample": O.SAMPLE_SEED}, {"data_files": ["data/edges_*.npz"]},
            {"result_files": ["results/ref_sample.json"]})
        O.write_json("ref_sample.json", s)
        print(f"wrote results/ref_sample.json ({sum(len(g['edges']) for g in s['graphs'])} edges)")
        return
    if a.check:
        sample = O.read_json("ref_sample.json")
        rep = {"V4": v4(sample, O.DATA, O.RES)}
        rep["V5"] = v5(O.DATA, O.RES)
        rep["V6"] = v6(sample, O.DATA, O.RES)
        rep["arbitration"] = {
            "V5_withdrawn": (not rep["V5"]["passed"]) and rep["V4"]["passed"],
            "V6_LLY_withdrawn": (not rep["V6"]["ratio"]["passed"])
            and rep["V6"]["lp_alpha075"]["passed"] and rep["V4"]["passed"]}
        rep["run_record"] = O.run_record(
            "code/orc_reference.py --check", t_start, t0, time.time(), "success", 0,
            {"tol_V4": TOL_V4, "tol_V5": TOL_V5, "tol_V6_ratio": TOL_V6_RATIO,
             "tol_V6_lp": TOL_V6_LP, "solver": "scipy.optimize.linprog highs-ds"},
            {"sample": O.SAMPLE_SEED},
            {"data_files": ["data/edges_*.npz", "results/edge_kappa/*/g*.npy",
                            "results/ref_sample.json", "results/v6_alpha075.json"]},
            {"result_files": ["results/reference_checks.json"]})
        O.write_json("reference_checks.json", rep)
        print(f"V4 passed={rep['V4']['passed']} n={rep['V4']['items_examined']} "
              f"max={rep['V4']['max_abs_dev']:.2e} | V5 passed={rep['V5']['passed']} "
              f"n={rep['V5']['items_examined']} | V6 passed={rep['V6']['passed']}")
        sys.exit(0 if rep["V4"]["passed"] else 3)
    ap.print_help()


if __name__ == "__main__":
    main()
