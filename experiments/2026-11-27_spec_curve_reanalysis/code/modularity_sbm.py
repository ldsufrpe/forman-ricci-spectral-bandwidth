#!/usr/bin/env python3
"""Item (4) of plan.md: modularity Q of the 120 seeded SBM graphs. Card R4-5.

GATE FIRST (V7). The SBM graphs are regenerated with the archived seeds,
gen_graphs("SBM", 1000, 120, ci=2, matched=False, topo_seed=0), and k, k2, T, B are
recomputed with metrics_and_bandwidth. The graphs reproduce iff, graph by graph in
order, k, k2 and T agree with bandwidth_seeded.json to 1e-12 relative and B to 1e-8
absolute. The gate result is written to results/sbm_regen_check.json either way. If it
fails, item (4) stops there: nothing else is computed and the README says "does not
reproduce".

IF IT PASSES:
  * Q = Newman modularity of the planted 4-block partition (node attribute `block`
    written by nx.stochastic_block_model, kept by the giant-component copy);
  * r(T, Q) with intervals;
  * for each of the nine specifications (author, 2026-11-27):
      T direction  tolerance of T against spec + {Q}, r(T, <IPR> | spec + {Q})
      mirror       tolerance of Q against spec + {T}, r(Q, <IPR> | spec + {T})
    same bootstrap and same summary rule as item (1);
  * generator parameters (approved 2026-11-27): R^2 of <k>, <k2>/<k>, T, Q and B on
    (p_in, p_out), and of the S1 residuals of T and Q on log(p_in/p_out).

(p_in, p_out) are recorded by a wrapper around create_sbm in the `run` namespace that
calls the original unchanged and tags the returned graph. It draws nothing: p_in and
p_out are drawn by np.random inside the generator lambda BEFORE create_sbm is called.
The tag travels with the graph through the giant-component copy, so the pair attached
to accepted graph i is exactly the one that generated it, whatever attempts gen_graphs
rejected. The gate proves the generation did not change.

The adjacency spectrum is computed for B (the reproduction check); H is never
diagonalized and no IPR is recomputed: <IPR> comes from the archive.

Run:  ../../../.venv/bin/python modularity_sbm.py
"""
import os
import sys
import time

import numpy as np
import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

sys.path.insert(0, os.path.join(C.EXP, "2026-06-20_baseline_partial_control", "code"))
sys.path.insert(0, os.path.join(C.EXP, "2026-06-21_localization_physics", "code"))
import run as RUN  # noqa: E402
from run_bandwidth_control import metrics_and_bandwidth  # noqa: E402

CLASS = "SBM"
REL_TOL_KKT = 1e-12
ABS_TOL_B = 1e-8

# ---- recording wrapper: records arguments, draws nothing -----------------------------
_ORIG_CREATE_SBM = RUN.create_sbm
ATTEMPTS = []


def _recording_create_sbm(n_comm, per_comm, p_in, p_out, seed=None):
    g = _ORIG_CREATE_SBM(n_comm, per_comm, p_in, p_out, seed=seed)
    g.graph["sciflow_p_in"] = float(p_in)
    g.graph["sciflow_p_out"] = float(p_out)
    ATTEMPTS.append((float(p_in), float(p_out)))
    return g


RUN.create_sbm = _recording_create_sbm


def planted_partition(G):
    blocks = {}
    for v, b in G.nodes(data="block"):
        blocks.setdefault(b, set()).add(v)
    return [blocks[b] for b in sorted(blocks)]


def regen_and_check(arch):
    assert RUN.CLASSES == C.CLASSES, "class order drifted from run.py"
    ci = RUN.CLASSES.index(CLASS)
    graphs = RUN.gen_graphs(CLASS, C.N, C.NG, ci, matched=False, topo_seed=0)
    new = {q: [] for q in ("F", "k", "k2", "T", "B")}
    nodes, edges = [], []
    for G in graphs:
        f, k, k2, t, b = metrics_and_bandwidth(G)
        for q, v in zip(("F", "k", "k2", "T", "B"), (f, k, k2, t, b)):
            new[q].append(v)
        nodes.append(G.number_of_nodes())
        edges.append(G.number_of_edges())
    new = {q: np.asarray(v) for q, v in new.items()}
    rep = {"n_regenerated": len(graphs), "n_attempts": len(ATTEMPTS),
           "n_rejected": len(ATTEMPTS) - len(graphs),
           "nodes_min": int(min(nodes)), "nodes_max": int(max(nodes)),
           "edges_min": int(min(edges)), "edges_max": int(max(edges)),
           "tolerances": {"k_k2_T_relative": REL_TOL_KKT, "B_absolute": ABS_TOL_B}}
    if len(graphs) != C.NG:
        rep["reproduces"] = False
        rep["reason"] = f"regenerated {len(graphs)} graphs, archive has {C.NG}"
        return graphs, new, rep
    for q in ("F", "k", "k2", "T"):
        rep[f"max_rel_dev_{q}"] = float(np.max(np.abs(new[q] - arch[q]) / np.abs(arch[q])))
    rep["max_abs_dev_B"] = float(np.max(np.abs(new["B"] - arch["B"])))
    ok = (max(rep["max_rel_dev_k"], rep["max_rel_dev_k2"], rep["max_rel_dev_T"])
          <= REL_TOL_KKT and rep["max_abs_dev_B"] <= ABS_TOL_B)
    rep["reproduces"] = bool(ok)
    rep["criterion"] = ("k, k2, T to 1e-12 relative and B to 1e-8 absolute, graph by "
                        "graph in order (F recorded, not part of the criterion)")
    return graphs, new, rep


def stat_cell(stat, n, labels, G):
    """A scalar statistic on all 120 graphs, with both bootstrap intervals."""
    lo_i, hi_i, nv_i = C.boot_ci(stat, n, labels, G, False,
                                 np.random.default_rng(C.SEED_IID))
    lo_c, hi_c, nv_c = C.boot_ci(stat, n, labels, G, True,
                                 np.random.default_rng(C.SEED_CLU))
    return {"estimate": float(stat(np.arange(n))),
            "ci_iid": [float(lo_i[0]), float(hi_i[0])],
            "ci_clustered": [float(lo_c[0]), float(hi_c[0])],
            "n_valid_iid": nv_i, "n_valid_clustered": nv_c}


def main():
    t_start, t0 = C.now_iso(), time.time()
    data, sha, _ = C.load_source()
    d = data[CLASS]
    graphs, new, rep = regen_and_check(d)
    rep.update({"experiment_id": C.EXPERIMENT_ID, "source": C.SRC_REL,
                "source_sha256": sha, "class": CLASS,
                "call": "gen_graphs('SBM', 1000, 120, ci=2, matched=False, topo_seed=0)"})
    print(f"[gate] reproduces={rep['reproduces']}  " + "  ".join(
        f"{k}={v:.3e}" for k, v in rep.items() if k.startswith("max_")), flush=True)
    C.write_json("sbm_regen_check.json", rep)
    if not rep["reproduces"]:
        t1 = time.time()
        rep["run_record"] = C.run_record(
            run_id=None, script="code/modularity_sbm.py", t_start_iso=t_start, t0=t0,
            t1=t1, status="success", exit_code=0,
            parameters={"class": CLASS, "N": C.N, "n_graphs": C.NG, "topo_seed": 0},
            seeds={"graph_base_seed": RUN.BASE_SEED},
            outputs={"result_files": ["results/sbm_regen_check.json"]},
            notes="gate failed: the regenerated SBM graphs do not reproduce the archive; "
                  "item (4) skipped as plan.md specifies")
        C.write_json("sbm_regen_check.json", rep)
        print("item (4) skipped: does not reproduce")
        return

    # ---- planted-partition modularity ----
    Q, p_in, p_out, problems = [], [], [], []
    for i, G in enumerate(graphs):
        parts = planted_partition(G)
        if len(parts) != 4 or sum(len(p) for p in parts) != G.number_of_nodes():
            problems.append(f"graph {i}: {len(parts)} blocks")
        Q.append(nx.community.modularity(G, parts))
        p_in.append(G.graph["sciflow_p_in"])
        p_out.append(G.graph["sciflow_p_out"])
    Q, p_in, p_out = map(np.asarray, (Q, p_in, p_out))
    if problems or not np.all((Q > 0) & (Q < 0.75)):
        problems.append("Q outside (0, 0.75)")
    T = d["T"]
    labels, G = C.clusters_of(CLASS, d["k"])

    out = {"experiment_id": C.EXPERIMENT_ID, "item": "(4) modularity",
           "addresses": ["R4-5"], "source": C.SRC_REL, "source_sha256": sha,
           "gate": "results/sbm_regen_check.json (passed)",
           "Q_definition": "Newman modularity of the planted 4-block partition, "
                           "networkx.community.modularity",
           "partition_problems": problems,
           "per_graph": {"Q": Q.tolist(), "p_in": p_in.tolist(), "p_out": p_out.tolist()},
           "Q_summary": {"min": float(Q.min()), "max": float(Q.max()),
                         "mean": float(Q.mean())},
           "B_bootstrap": C.B_BOOT, "seeds": {"iid": C.SEED_IID, "clustered": C.SEED_CLU},
           "n_design_points": G, "design_key": C.CLUSTER_KEY[CLASS]}

    def stat_tq(idx):
        return C.pearson(T[idx], Q[idx])
    cell = stat_cell(stat_tq, C.NG, labels, G)
    out["r_T_Q"] = {"r": cell["estimate"], "ci_iid": cell["ci_iid"],
                    "ci_clustered": cell["ci_clustered"],
                    "n_valid_iid": cell["n_valid_iid"],
                    "n_valid_clustered": cell["n_valid_clustered"]}
    print(f"r(T,Q) = {out['r_T_Q']['r']:+.4f}  {out['r_T_Q']['ci_clustered']}", flush=True)

    # ---- both directions over the nine specifications ----
    zQ, zT = C.zscore(Q), C.zscore(T)
    for direction, x, extra in (("T_given_spec_plus_Q", T, zQ),
                                ("Q_given_spec_plus_T", Q, zT)):
        drec = {"specs": {}, "summary": {}}
        for s in C.SPEC_IDS:
            Z = np.column_stack([C.spec_columns(s, d), extra])
            tol = C.tolerance(x, Z)
            srec = {"controls": C.SPEC_LABEL[s] + (" + Q" if extra is zQ else " + T"),
                    "q": Z.shape[1], "tolerance": tol, "perW": {}}
            for W in C.W_LIST:
                srec["perW"][str(W)] = C.partial_cell(x, d["ipr"][W], Z, labels, G, tol)
            drec["specs"][s] = srec
        for W in C.W_LIST:
            statuses = [drec["specs"][s]["perW"][str(W)]["status"] for s in C.SPEC_IDS]
            rs = [drec["specs"][s]["perW"][str(W)]["r"] for s in C.SPEC_IDS]
            label, counts, rmin, rmax = C.classify(statuses, rs)
            drec["summary"][str(W)] = {"label": label, "counts": counts,
                                       "r_min": rmin, "r_max": rmax,
                                       "statuses": dict(zip(C.SPEC_IDS, statuses))}
            print(f"[{direction}] W={W:g}: {label} [{rmin:+.3f}, {rmax:+.3f}] "
                  f"{C.label_counts_str(counts)}", flush=True)
        out[direction] = drec

    # ---- generator parameters ----
    P = np.column_stack([p_in, p_out])
    logratio = np.log(p_in / p_out)
    Z1 = C.spec_columns("S1", d)
    quantities = {"k": d["k"], "rho": d["k2"] / d["k"], "T": T, "Q": Q, "B": d["B"]}
    gp = {"on_p_in_p_out": {}, "S1_residual_on_log_ratio": {}}
    for name, X in quantities.items():
        gp["on_p_in_p_out"][name] = stat_cell(lambda idx, X=X: C.r2_on(X[idx], P[idx]),
                                              C.NG, labels, G)
    for name, X in (("T", T), ("Q", Q)):
        def stat_res(idx, X=X):
            e = C.resid(X[idx], C.design(Z1[idx]))
            return C.r2_on(e, logratio[idx])
        gp["S1_residual_on_log_ratio"][name] = stat_cell(stat_res, C.NG, labels, G)
    out["generator_parameters"] = gp
    print("R2 on (p_in,p_out): " + "  ".join(
        f"{k}={v['estimate']:.3f}" for k, v in gp["on_p_in_p_out"].items()), flush=True)
    print("R2 of S1 residual on log(p_in/p_out): " + "  ".join(
        f"{k}={v['estimate']:.3f}" for k, v in gp["S1_residual_on_log_ratio"].items()), flush=True)

    t1 = time.time()
    out["run_record"] = C.run_record(
        run_id=None, script="code/modularity_sbm.py", t_start_iso=t_start, t0=t0,
        t1=t1, status="success", exit_code=0,
        parameters={"class": CLASS, "N": C.N, "n_graphs": C.NG, "topo_seed": 0,
                    "specs": C.SPEC_IDS, "W_list": C.W_LIST, "B_bootstrap": C.B_BOOT},
        seeds={"graph_base_seed": RUN.BASE_SEED, "iid": C.SEED_IID,
               "clustered": C.SEED_CLU},
        outputs={"result_files": ["results/sbm_regen_check.json",
                                  "results/modularity_sbm.json"]})
    C.write_json("modularity_sbm.json", out)
    print(f"wrote results/modularity_sbm.json ({t1 - t0:.1f} s)")


if __name__ == "__main__":
    main()
