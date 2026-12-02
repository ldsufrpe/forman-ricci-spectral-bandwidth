#!/usr/bin/env python3
"""Method (1) of plan.md: regeneration, reproduction gate (V1) and edge lists. Card R3-1.

Runs in the PROJECT .venv (networkx 3.6.1, the version that produced the archive).

For ER (ci=0), BA (1), SBM (2) and WS (4):
  graphs = gen_graphs(cname, 1000, 120, ci, matched=False, topo_seed=0)   [run.py:123]
  F, k, k2, T, B = metrics_and_bandwidth(G)                               [run_bandwidth_control.py:48]
Gate: a class reproduces iff 120 graphs come back and, graph by graph in order, k, k2, T
and F agree with bandwidth_seeded.json to 1e-12 relative and B to 1e-8 absolute (V7 of
the 2026-11-27 campaign, with F added to the criterion). SBM: Q of the planted partition
recomputed and compared with modularity_sbm.json to 1e-12 relative.
Edge lists of every graph go to data/edges_<cls>.npz (plan.md, Method 1) with a
manifest; a class that fails the gate is written too, but flagged, and gets no kappa.

H is never diagonalized; B needs eigvalsh of the adjacency only.

  ../../../.venv/bin/python regen_graphs.py            # all 480 graphs
  ../../../.venv/bin/python regen_graphs.py --smoke    # graph 0 of each class -> results/smoke/
"""
import argparse
import os
import sys
import time

import numpy as np
import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_orc as O  # noqa: E402

sys.path.insert(0, os.path.join(O.EXP, "2026-06-20_baseline_partial_control", "code"))
sys.path.insert(0, os.path.join(O.EXP, "2026-06-21_localization_physics", "code"))
import run as RUN  # noqa: E402
from run_bandwidth_control import metrics_and_bandwidth  # noqa: E402

REL_TOL = 1e-12
ABS_TOL_B = 1e-8
QUANTS = ("F", "k", "k2", "T", "B")


def planted_partition(G):
    """modularity_sbm.py:70, verbatim."""
    blocks = {}
    for v, b in G.nodes(data="block"):
        blocks.setdefault(b, set()).add(v)
    return [blocks[b] for b in sorted(blocks)]


def regen_class(cname, n_graphs):
    assert RUN.CLASSES.index(cname) == O.CI[cname], "class index drifted from run.py"
    graphs = RUN.gen_graphs(cname, O.N, n_graphs, O.CI[cname], matched=False, topo_seed=0)
    met = {q: [] for q in QUANTS}
    for G in graphs:
        for q, v in zip(QUANTS, metrics_and_bandwidth(G)):
            met[q].append(v)
    return graphs, {q: np.asarray(v) for q, v in met.items()}


def gate(cname, graphs, met, arch, n_expected, mod=None):
    a = {q: arch[cname][q][:n_expected] for q in QUANTS}
    rep = {"class": cname, "slug": O.SLUG[cname], "ci": O.CI[cname],
           "call": f"gen_graphs('{cname}', 1000, {n_expected}, ci={O.CI[cname]}, "
                   f"matched=False, topo_seed=0)",
           "n_expected": n_expected, "n_regenerated": len(graphs),
           "nodes_min": int(min(G.number_of_nodes() for G in graphs)),
           "nodes_max": int(max(G.number_of_nodes() for G in graphs)),
           "edges_min": int(min(G.number_of_edges() for G in graphs)),
           "edges_max": int(max(G.number_of_edges() for G in graphs)),
           "edges_total": int(sum(G.number_of_edges() for G in graphs)),
           "max_degree": int(max(max(d for _, d in G.degree()) for G in graphs)),
           "tolerances": {"F_k_k2_T_relative": REL_TOL, "B_absolute": ABS_TOL_B},
           "items_examined": 0}
    if len(graphs) != n_expected:
        rep.update(reproduces=False, reason=f"{len(graphs)} graphs, archive has {n_expected}")
        return rep
    for q in ("F", "k", "k2", "T"):
        rep[f"max_rel_dev_{q}"] = float(np.max(np.abs(met[q] - a[q]) / np.abs(a[q])))
    rep["max_abs_dev_B"] = float(np.max(np.abs(met["B"] - a["B"])))
    rep["items_examined"] = 5 * len(graphs)
    ok = (max(rep[f"max_rel_dev_{q}"] for q in ("F", "k", "k2", "T")) <= REL_TOL
          and rep["max_abs_dev_B"] <= ABS_TOL_B)
    if cname == "SBM" and mod is not None:
        Q = np.asarray([nx.community.modularity(G, planted_partition(G)) for G in graphs])
        blocks_ok = all(len(planted_partition(G)) == 4 for G in graphs)
        rep["max_rel_dev_Q"] = float(np.max(np.abs(Q - mod["Q"][:n_expected])
                                            / np.abs(mod["Q"][:n_expected])))
        rep["planted_partition_4_blocks"] = bool(blocks_ok)
        rep["items_examined"] += len(graphs)
        ok = ok and rep["max_rel_dev_Q"] <= REL_TOL and blocks_ok
    rep["reproduces"] = bool(ok)
    rep["criterion"] = ("F, k, k2, T to 1e-12 relative and B to 1e-8 absolute, graph by "
                        "graph in order; SBM also Q of the planted partition to 1e-12")
    return rep


def write_edges(cname, graphs, root):
    os.makedirs(root, exist_ok=True)
    path = O.edges_path(cname, root)
    np.savez_compressed(path, **O.pack_graphs(graphs))
    per_graph = []
    for i, G in enumerate(graphs):
        can = O.canonical_edges(np.asarray(list(G.edges()), dtype=np.int64))
        per_graph.append({"index": i, "n": G.number_of_nodes(), "E": G.number_of_edges(),
                          "sha256_canonical_edges": O.sha256_bytes(can.tobytes())})
    return {"file": os.path.relpath(path, O.HERE), "sha256": O.sha256_file(path),
            "bytes": os.path.getsize(path), "graphs": per_graph}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t_start, t0 = O.now_iso(), time.time()
    n_graphs = 1 if a.smoke else O.NG
    root = os.path.join(O.RES, "smoke") if a.smoke else O.DATA
    arch, sha = O.load_archive()
    mod, mod_sha = O.load_modularity()
    if sha != O.SRC_SHA or mod_sha != O.MOD_SHA:
        raise SystemExit(f"V0 failed: source sha256 {sha} / {mod_sha}")
    report = {"experiment_id": O.EXPERIMENT_ID, "addresses": O.ADDRESSES,
              "step": "V1 reproduction gate" + (" (smoke: graph 0 only)" if a.smoke else ""),
              "source": O.SRC_REL, "source_sha256": sha,
              "modularity_source": O.MOD_REL, "modularity_sha256": mod_sha,
              "networkx": nx.__version__, "numpy": np.__version__, "classes": {}}
    manifest = {"format": "np.savez_compressed: nodes (uint16, G.nodes() order, "
                          "concatenated), node_offsets (int64, n_graphs+1), edges (uint16, "
                          "G.edges() order, concatenated), edge_offsets (int64, n_graphs+1). "
                          "sha256_canonical_edges: sha256 of the (E,2) uint16 C-contiguous "
                          "array of (min,max) pairs, lexsorted.",
                "classes": {}}
    for cname in O.CLASSES:
        tc = time.time()
        graphs, met = regen_class(cname, n_graphs)
        rep = gate(cname, graphs, met, arch, n_graphs, mod if cname == "SBM" else None)
        rep["wallclock_s"] = round(time.time() - tc, 2)
        report["classes"][O.SLUG[cname]] = rep
        manifest["classes"][O.SLUG[cname]] = write_edges(cname, graphs, root)
        devs = "  ".join(f"{k}={v:.2e}" for k, v in rep.items() if k.startswith("max_")
                         and k != "max_degree")
        print(f"[{O.SLUG[cname]:3s}] n={rep['n_regenerated']} reproduces={rep['reproduces']}"
              f"  {devs}  E_total={rep['edges_total']} maxdeg={rep['max_degree']} "
              f"({rep['wallclock_s']} s)", flush=True)
    report["all_reproduce"] = all(r["reproduces"] for r in report["classes"].values())
    report["items_examined_total"] = sum(r["items_examined"] for r in report["classes"].values())
    O.write_json(os.path.join(root, "edges_manifest.json"), manifest)
    t1 = time.time()
    outs = [os.path.relpath(os.path.join(root, "edges_manifest.json"), O.HERE)] + \
        [m["file"] for m in manifest["classes"].values()]
    name = "smoke/regen_check.json" if a.smoke else "regen_check.json"
    outs.append(f"results/{name}")
    report["run_record"] = O.run_record(
        script="code/regen_graphs.py" + (" --smoke" if a.smoke else ""),
        t_start_iso=t_start, t0=t0, t1=t1, status="success", exit_code=0,
        parameters={"N": O.N, "n_graphs": n_graphs, "topo_seed": 0, "matched": False,
                    "classes": [O.SLUG[c] for c in O.CLASSES]},
        seeds={"graph_base_seed": RUN.BASE_SEED,
               "rule": "np.random.seed(s) and random.seed(s + topo_seed*1e9), "
                       "s = BASE_SEED + ci*1e7 + N*1000 + attempt (run.py:154)"},
        inputs={"data_files": [O.SRC_REL, O.MOD_REL]},
        outputs={"result_files": outs},
        notes="gate " + ("passed in all classes" if report["all_reproduce"] else "FAILED in "
                         + ", ".join(k for k, r in report["classes"].items()
                                     if not r["reproduces"])))
    O.write_json(name, report)
    print(f"all_reproduce={report['all_reproduce']}  items={report['items_examined_total']}  "
          f"({t1 - t0:.1f} s)")


if __name__ == "__main__":
    main()
