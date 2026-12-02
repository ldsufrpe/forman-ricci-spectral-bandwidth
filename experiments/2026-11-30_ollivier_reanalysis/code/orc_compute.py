#!/usr/bin/env python3
"""Method (2) of plan.md: mean Ollivier-Ricci curvature per graph. Card R3-1.

Runs in env/.venv-orc ONLY (GraphRicciCurvature 0.6.1 needs scipy<=1.13.1):
  ../env/.venv-orc/bin/python orc_compute.py --selftest           V-lib and V3
  ../env/.venv-orc/bin/python orc_compute.py --roundtrip          V2 (all edge lists)
  ../env/.venv-orc/bin/python orc_compute.py --run WS             kappa, checkpointed
  ../env/.venv-orc/bin/python orc_compute.py --alpha 0.75 --sample results/ref_sample.json   V6
  ../env/.venv-orc/bin/python orc_compute.py --det                V-det
  --root results/smoke --outdir results/smoke  : the smoke-test and cost-probe copies.

Conventions (plan.md, Method 2): OllivierRicci(G, alpha=0.5, method="OTD",
verbose="ERROR"), unit weights (the library sets weight 1.0 when none is present),
default proc = cpu_count() (8 here); <kappa> = math.fsum over the edges in canonical
order (u < v, lexsorted) divided by E, so the arrival order of the pool's results
cannot move the last bit. The library's lru_caches are module-global and keyed by node
index, so they are cleared before every graph (V-det tests that this is enough).
Every UserWarning is an error before the pool forks: POT reports numItermax,
infeasible and unbounded problems as UserWarning, and none may pass silently.
"""
import argparse
import inspect
import json
import math
import os
import subprocess
import sys
import time
import warnings
from fractions import Fraction

import numpy as np
import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_orc as O  # noqa: E402

import GraphRicciCurvature  # noqa: E402
import GraphRicciCurvature.OllivierRicci as ORM  # noqa: E402

warnings.filterwarnings("error", category=UserWarning)

METHOD = "OTD"
EXPECTED_VERSION = "0.6.1"
VLIB_SNIPPETS = [
    ("missing weights set to 1.0",
     "self.G[v1][v2][weight] = 1.0"),
    ("neighbour weight base ** (-w ** exp_power)",
     "w = _base ** (-_Gk.weight(node, nbr) ** _exp_power)"),
    ("neighbour mass (1 - alpha) * w / sum",
     "distributions = [(1.0 - _alpha) * w / nbr_edge_weight_sum for w, _ in "
     "heap_weight_node_pair]"),
    ("alpha left at the node",
     "return distributions + [_alpha], nbr + [node]"),
    ("OTD branch uses exact transport",
     'if _method == "OTD":\n        x, y, d = _distribute_densities(source, target)\n'
     "        m = _optimal_transportation_distance(x, y, d)"),
    ("exact transport is ot.emd2",
     "m = ot.emd2(x, y, d)"),
    ("kappa = 1 - W / d",
     "result = 1 - (m / source_target_distance)"),
    ("all edges of G.edges() when no edge list",
     "args = [(nx2nk_ndict[source], nx2nk_ndict[target]) for source, target in G.edges()]"),
    ("fresh fork pool per call",
     "with mp.get_context('fork').Pool(processes=_proc) as pool:"),
    ("transport cost from all-pairs shortest paths",
     "d = _apsp[np.ix_(source_topknbr, target_topknbr)]"),
    ("edge length from all-pairs shortest paths",
     "return _apsp[source][target]"),
    ("nbr_topk default 3000",
     "nbr_topk=3000, verbose=\"ERROR\""),
]


# ---------------------------------------------------------------- library wrapper
def clear_caches():
    ORM._get_single_node_neighbors_distributions.cache_clear()
    ORM._source_target_shortest_path.cache_clear()
    ORM._source_target_shortest_paths.cache_clear()


def kappa_graph(G, alpha=O.ALPHA):
    """Per-edge kappa in canonical edge order, and the canonical edges."""
    clear_caches()
    orc = ORM.OllivierRicci(G, alpha=alpha, method=METHOD, verbose="ERROR")
    orc.compute_ricci_curvature()
    can = O.canonical_edges(np.asarray(list(G.edges()), dtype=np.int64))
    kap = np.empty(len(can))
    for j, (u, v) in enumerate(can.astype(np.int64)):
        kap[j] = float(orc.G[int(u)][int(v)]["ricciCurvature"])
    if len(can) != G.number_of_edges():
        raise RuntimeError("edge count mismatch")
    return can, kap


def summary(kap):
    return {"kappa_mean": math.fsum(kap.tolist()) / len(kap),
            "kappa_sd": float(np.std(kap)), "kappa_min": float(kap.min()),
            "kappa_max": float(kap.max()), "frac_negative": float(np.mean(kap < 0))}


# ---------------------------------------------------------------- V-lib and V3
def vlib():
    src = inspect.getsource(ORM)
    checks = [{"convention": lab, "found": snip in src} for lab, snip in VLIB_SNIPPETS]
    version = getattr(GraphRicciCurvature, "__version__", "unknown")
    checks.append({"convention": f"version {EXPECTED_VERSION}",
                   "found": version == EXPECTED_VERSION, "value": version})
    import ot
    import networkit
    import scipy
    return {"passed": all(c["found"] for c in checks), "items_examined": len(checks),
            "checks": checks, "module_file": ORM.__file__,
            "module_sha256": O.sha256_file(ORM.__file__),
            "versions": {"GraphRicciCurvature": version, "POT": ot.__version__,
                         "networkit": networkit.__version__, "networkx": nx.__version__,
                         "numpy": np.__version__, "scipy": scipy.__version__}}


def known_cases():
    """(name, graph, {edge: exact expected kappa_{1/2}}) for V3."""
    cases = []
    for n in range(3, 11):
        G = nx.complete_graph(n)
        val = 1 - abs(Fraction(1, 2) - Fraction(1, 2 * (n - 1)))
        cases.append((f"K{n}", G, {e: val for e in G.edges()}))
    cyc = {3: Fraction(3, 4), 4: Fraction(1, 2), 5: Fraction(1, 4)}
    for n in range(3, 11):
        G = nx.cycle_graph(n)
        cases.append((f"C{n}", G, {e: cyc.get(n, Fraction(0)) for e in G.edges()}))
    for d in range(1, 11):
        G = nx.star_graph(d)
        cases.append((f"star{d}", G, {e: Fraction(1, d) for e in G.edges()}))
    for name, G in (("path6", nx.path_graph(6)), ("binary_tree_depth3", nx.balanced_tree(2, 3))):
        deg = dict(G.degree())
        cases.append((name, G, {(u, v): Fraction(1, deg[u]) + Fraction(1, deg[v]) - 1
                                for u, v in G.edges()}))
    return cases


def v3(tol=1e-12):
    out, n_edges, maxdev = [], 0, 0.0
    for name, G, exp in known_cases():
        clear_caches()
        orc = ORM.OllivierRicci(G, alpha=O.ALPHA, method=METHOD, verbose="ERROR")
        orc.compute_ricci_curvature()
        devs = [abs(float(orc.G[u][v]["ricciCurvature"]) - float(val))
                for (u, v), val in exp.items()]
        n_edges += len(devs)
        maxdev = max(maxdev, max(devs))
        out.append({"graph": name, "edges": len(devs), "expected": str(next(iter(exp.values())))
                    if len(set(exp.values())) == 1 else "1/dx + 1/dy - 1",
                    "max_abs_dev": max(devs)})
    return {"passed": maxdev <= tol, "tolerance": tol, "graphs": len(out),
            "items_examined": n_edges, "max_abs_dev": maxdev, "cases": out}


# ---------------------------------------------------------------- V2
def roundtrip(root):
    arch, sha = O.load_archive()
    man = O.read_json(os.path.join(root, "edges_manifest.json"))
    rep = {"source_sha256": sha, "classes": {}}
    n_items, ok_all = 0, True
    for c in O.CLASSES:
        st = O.EdgeStore(c, root)
        mrec = man["classes"][O.SLUG[c]]
        file_ok = O.sha256_file(st.path) == mrec["sha256"]
        dev = {q: 0.0 for q in ("F", "k", "k2", "T")}
        sha_ok, ne_ok = True, True
        for i in range(st.n_graphs):
            nl, el = st.graph_arrays(i)
            s = O.structural_from_arrays(nl, el)
            g = mrec["graphs"][i]
            ne_ok &= (s["n"] == g["n"] and s["E"] == g["E"])
            sha_ok &= O.sha256_bytes(O.canonical_edges(el).tobytes()) == g["sha256_canonical_edges"]
            for q in dev:
                dev[q] = max(dev[q], abs(s[q] - arch[c][q][i]) / abs(arch[c][q][i]))
            n_items += 1
        cls_ok = file_ok and sha_ok and ne_ok and max(dev.values()) <= 1e-12
        ok_all &= cls_ok
        rep["classes"][O.SLUG[c]] = {"graphs": st.n_graphs, "file_sha256_ok": file_ok,
                                     "canonical_sha256_ok": bool(sha_ok),
                                     "n_E_match_manifest": bool(ne_ok),
                                     "max_rel_dev": dev, "passed": bool(cls_ok)}
    rep.update(passed=bool(ok_all), items_examined=n_items,
               criterion="every graph rebuilt from the npz: n and E equal to the manifest, "
                         "canonical edge sha256 equal, and <k>, <k2>, T, <F> equal to "
                         "the archive (integer sums; max relative deviation reported, "
                         "threshold 1e-12)")
    return rep


# ---------------------------------------------------------------- the run
def run_class(slug, root, outdir, graphs=None):
    c = O.BY_SLUG[slug]
    st = O.EdgeStore(c, root)
    ekdir = os.path.join(outdir, "edge_kappa", slug)
    os.makedirs(ekdir, exist_ok=True)
    jl = os.path.join(outdir, f"kappa_{slug}.jsonl")
    done = {r["index"] for r in O.read_jsonl(jl)}
    todo = [i for i in (graphs if graphs is not None else range(st.n_graphs)) if i not in done]
    print(f"[{slug}] {len(done)} done, {len(todo)} to do", flush=True)
    for i in todo:
        t0 = time.time()
        G = st.graph(i)
        can, kap = kappa_graph(G)
        p = os.path.join(ekdir, f"g{i:03d}.npy")
        np.save(p, kap)
        rec = {"index": i, "n": G.number_of_nodes(), "E": G.number_of_edges(),
               **summary(kap), "alpha": O.ALPHA, "method": METHOD,
               "max_degree": int(max(d for _, d in G.degree())),
               "wallclock_s": round(time.time() - t0, 3),
               "sha256_kappa": O.sha256_bytes(kap.tobytes()),
               "sha256_canonical_edges": O.sha256_bytes(can.tobytes())}
        with open(jl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{slug}] g{i:03d} E={rec['E']} <kappa>={rec['kappa_mean']:+.6f} "
              f"({rec['wallclock_s']:.1f} s)", flush=True)


def one(slug, i, out, root):
    G = O.EdgeStore(O.BY_SLUG[slug], root).graph(i)
    _, kap = kappa_graph(G)
    np.save(out, kap)


def det(root, outdir):
    """V-det: graphs 0 and 119 of each class, each in a fresh process, reverse class order."""
    tmp = os.path.join(outdir, "vdet_tmp")
    os.makedirs(tmp, exist_ok=True)
    rows, ok = [], True
    for c in reversed(O.RUN_ORDER):
        slug = O.SLUG[c]
        for i in (O.NG - 1, 0):
            out = os.path.join(tmp, f"{slug}_g{i:03d}.npy")
            t0 = time.time()
            subprocess.run([sys.executable, os.path.abspath(__file__), "--one", slug, str(i),
                            out, "--root", root], check=True)
            a = np.load(out)
            b = np.load(os.path.join(outdir, "edge_kappa", slug, f"g{i:03d}.npy"))
            same = bool(a.shape == b.shape and np.array_equal(a, b))
            ok &= same
            rows.append({"class": slug, "graph": i, "edges": int(len(a)), "bitwise_equal": same,
                         "max_abs_dev": float(np.max(np.abs(a - b))) if a.shape == b.shape
                         else None, "wallclock_s": round(time.time() - t0, 2)})
            os.remove(out)
            print(f"[V-det] {slug} g{i:03d} bitwise_equal={same}", flush=True)
    os.rmdir(tmp)
    return {"passed": bool(ok), "items_examined": len(rows),
            "edges_compared": int(sum(r["edges"] for r in rows)), "graphs": rows,
            "procedure": "each graph recomputed in a fresh Python process, classes in reverse "
                         "run order (ER, BA, SBM, WS), graph 119 before graph 0; per-edge "
                         "arrays compared with np.array_equal against the run's"}


def v6_alpha(alpha, sample_path, root, outpath):
    t_start, t0 = O.now_iso(), time.time()
    sample = O.read_json(sample_path)
    out = {"alpha": alpha, "method": METHOD, "sample": os.path.relpath(sample_path, O.HERE),
           "graphs": []}
    for g in sample["graphs"]:
        c = O.BY_SLUG[g["class"]]
        G = O.EdgeStore(c, root).graph(g["graph"])
        edges = [tuple(e) for e in g["edges"]]
        clear_caches()
        orc = ORM.OllivierRicci(G, alpha=alpha, method=METHOD, verbose="ERROR")
        res = orc.compute_ricci_curvature_edges(edges)
        vals = [float(res[(u, v)]) for u, v in edges]
        out["graphs"].append({"class": g["class"], "graph": g["graph"], "edges": g["edges"],
                              "kappa": vals})
        print(f"[V6] {g['class']} g{g['graph']:03d} {len(vals)} edges at alpha={alpha}",
              flush=True)
    out["run_record"] = O.run_record(
        f"code/orc_compute.py --alpha {alpha} --sample", t_start, t0, time.time(), "success",
        0, {"alpha": alpha, "method": METHOD}, {"sample": O.SAMPLE_SEED},
        {"data_files": ["data/edges_*.npz", os.path.relpath(sample_path, O.HERE)]},
        {"result_files": [os.path.relpath(outpath, O.HERE)]})
    O.write_json(outpath, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--roundtrip", action="store_true")
    ap.add_argument("--run", metavar="SLUG")
    ap.add_argument("--graphs", default=None, help="comma-separated indices (default all)")
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--sample", default=None)
    ap.add_argument("--det", action="store_true")
    ap.add_argument("--one", nargs=3, metavar=("SLUG", "IDX", "OUT"))
    ap.add_argument("--root", default=O.DATA)
    ap.add_argument("--outdir", default=O.RES)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    outdir = os.path.abspath(a.outdir)
    t_start, t0 = O.now_iso(), time.time()
    tag = os.path.relpath(outdir, O.HERE)

    if a.one:
        one(a.one[0], int(a.one[1]), a.one[2], root)
        return
    if a.selftest:
        rep = {"V-lib": vlib(), "V3": v3()}
        rep["passed"] = rep["V-lib"]["passed"] and rep["V3"]["passed"]
        rep["run_record"] = O.run_record(
            "code/orc_compute.py --selftest", t_start, t0, time.time(), "success", 0,
            {"alpha": O.ALPHA, "method": METHOD}, {}, {"data_files": []},
            {"result_files": [f"{tag}/orc_selftest.json"]})
        O.write_json(os.path.join(outdir, "orc_selftest.json"), rep)
        print(json.dumps({k: (v["passed"] if isinstance(v, dict) else v)
                          for k, v in rep.items() if k != "run_record"}))
        print(f"V-lib items={rep['V-lib']['items_examined']}  V3 edges="
              f"{rep['V3']['items_examined']} max_abs_dev={rep['V3']['max_abs_dev']:.2e}")
        sys.exit(0 if rep["passed"] else 3)
    if a.roundtrip:
        rep = roundtrip(root)
        rep["run_record"] = O.run_record(
            "code/orc_compute.py --roundtrip", t_start, t0, time.time(), "success", 0,
            {"root": os.path.relpath(root, O.HERE)}, {}, {"data_files": [O.SRC_REL]},
            {"result_files": [f"{tag}/v2_roundtrip.json"]})
        O.write_json(os.path.join(outdir, "v2_roundtrip.json"), rep)
        print(f"V2 passed={rep['passed']} items={rep['items_examined']}")
        sys.exit(0 if rep["passed"] else 3)
    if a.run:
        gr = [int(x) for x in a.graphs.split(",")] if a.graphs else None
        run_class(a.run, root, outdir, gr)
        return
    if a.alpha is not None:
        v6_alpha(a.alpha, os.path.abspath(a.sample), root,
                 os.path.join(outdir, f"v6_alpha{str(a.alpha).replace('.', '')}.json"))
        return
    if a.det:
        rep = det(root, outdir)
        rep["run_record"] = O.run_record(
            "code/orc_compute.py --det", t_start, t0, time.time(), "success", 0,
            {"alpha": O.ALPHA, "method": METHOD}, {}, {"data_files": []},
            {"result_files": [f"{tag}/vdet.json"]})
        O.write_json(os.path.join(outdir, "vdet.json"), rep)
        print(f"V-det passed={rep['passed']} graphs={rep['items_examined']}")
        sys.exit(0 if rep["passed"] else 3)
    ap.print_help()


if __name__ == "__main__":
    main()
