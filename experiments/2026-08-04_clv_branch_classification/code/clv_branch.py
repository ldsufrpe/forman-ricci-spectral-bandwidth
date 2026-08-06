#!/usr/bin/env python3
"""
CHUNG--LU--VU BRANCH CLASSIFICATION (peer-review finding R-C12).

Sec. 4.3 of the manuscript states the spectral-radius result of Chung, Lu and Vu
(PNAS 100:6313, 2003) in two branches, and then declines to say which one governs
each ensemble:

    lambda_max = (1+o(1)) * <k^2>/<k>      when  rho > log N
    lambda_max = (1+o(1)) * sqrt(k_max)    when  rho < 1/log N
    with rho = (<k^2>/<k>) / sqrt(k_max),

leaving an intermediate window in which NEITHER branch is asserted.  This script
measures <k^2>/<k> and k_max per ensemble and assigns the verdict.

Three blocks (see ../plan.md):
  B1  classification at the paper's own design (N=1000, unmatched generators --
      bit-for-bit the design of run_bandwidth_control.py).
  B2  size trend, N in {1000,2000,4000} with <k> MATCHED at 10, so the trend
      reflects the degree tail and not density rising with N.
  B3  empirical anchor: measured lambda_max against both branch predictions.

REPRODUCIBILITY.  The bandwidth-control topologies were drawn before the 2026-08-03
seeding fix and cannot be regenerated (run.py:126-138).  This is a FRESH SEEDED DRAW
of the same design, not a re-measurement of those graphs.  Macros carry the \\Clv
prefix so they cannot be mistaken for the \\Bw numbers of Table 3.

MARGIN CONVENTION.  The log-factor margin is taken as main.tex:500 states it; the
paper itself is not in the local repository and the exact convention (log n vs
log^2 n) was NOT verified from source.  rho is emitted as the primary macro so the
verdict is re-derivable under any convention, and log10 is reported as sensitivity.

Usage:
  python clv_branch.py --smoke     # N=200, 5 graphs/class, all three blocks (<1 min)
  python clv_branch.py --all       # the real campaign
"""
import argparse
import csv
import json
import math
import os
import platform
import resource
import sys
import time
from datetime import datetime, timezone

import numpy as np
import networkx as nx
from scipy.linalg import eigvalsh
from scipy.sparse.linalg import eigsh

# ---- reuse the seeded generators of campaign C verbatim (same design => comparable) ----
SIB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "..", "2026-06-21_localization_physics", "code")
sys.path.insert(0, os.path.abspath(SIB))
from run import gen_graphs, metrics_fast, CLASSES, BASE_SEED      # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
LOG = os.path.join(HERE, "experiment_log.json")
os.makedirs(RES, exist_ok=True)

TAG = {"Erdős-Rényi": "ER", "Barabási-Albert": "BA", "SBM": "SBM",
       "Caveman": "Cav", "Watts-Strogatz": "WS"}

# Block-1/3 sample size: 120 graphs per class, the NG of run_bandwidth_control.py.
NG_MAIN = 120
# Block-2 sample size: 40 is enough for a mean trend and keeps N=4000 cheap.
NG_TREND = 40
SIZES_TREND = (1000, 2000, 4000)


# ----------------------------- measurement -----------------------------
def degree_stats(G):
    """The two quantities the CLV branches are stated in, plus a cross-check.

    d_tilde = <k^2>/<k> = sum(k_i^2)/sum(k_i) is the 'second-order average degree'.
    deg2_over_E is what metrics_fast() in run.py already computes, namely
    sum(k_i^2)/E; since sum(k_i) = 2E the two must satisfy d_tilde =
    deg2_over_E/2 exactly.  Carrying both gives an independent path through
    existing code for verification criterion 2.
    """
    deg = np.array([d for _, d in G.degree()], dtype=float)
    s1, s2 = deg.sum(), (deg ** 2).sum()
    return {
        "d_tilde": float(s2 / s1),
        "k_max": float(deg.max()),
        "k_mean": float(deg.mean()),
        "n": int(G.number_of_nodes()),
        "m": int(G.number_of_edges()),
        "deg2_over_E": float(s2 / G.number_of_edges()),
    }


def classify(d_tilde, k_max, N, base="e"):
    """Which CLV branch, if any, is asserted for these degree statistics.

    margin is the logarithmic factor by which one quantity must beat the other
    before the corresponding branch applies.  Returns 'ratio' for the
    <k^2>/<k> branch, 'sqrt_kmax' for the sqrt(k_max) branch, and 'window' when
    neither condition is met -- the intermediate regime the manuscript names.
    """
    margin = math.log(N) if base == "e" else math.log10(N)
    root = math.sqrt(k_max)
    if d_tilde > root * margin:
        return "ratio"
    if root > d_tilde * margin:
        return "sqrt_kmax"
    return "window"


def summarize(vals):
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max()), "n": int(a.size)}


def majority(labels):
    """Most common verdict, with the full count kept alongside it."""
    counts = {v: labels.count(v) for v in set(labels)}
    return max(counts, key=counts.get), counts


def measure_class(cname, N, ng, ci, matched):
    """Degree statistics and per-graph verdicts for one ensemble."""
    graphs = gen_graphs(cname, N, ng, ci, matched=matched, topo_seed=0)
    rows = [degree_stats(G) for G in graphs]
    d = [r["d_tilde"] for r in rows]
    km = [r["k_max"] for r in rows]
    rho = [r["d_tilde"] / math.sqrt(r["k_max"]) for r in rows]

    # verification criterion 2: independent path through run.py's metrics_fast
    xcheck = max(abs(r["d_tilde"] - r["deg2_over_E"] / 2.0) for r in rows)

    # verification criterion 3, PER GRAPH.  It has to be per graph: comparing the
    # aggregates (max over graphs of <k> against min over graphs of k_max) compares
    # different graphs and fails on ensembles whose generator parameters vary widely
    # -- Caveman draws a random factor pair of N, so one draw's mean degree legally
    # exceeds another draw's maximum degree.
    bounds_ok = all(r["k_mean"] <= r["k_max"] <= r["n"] - 1 for r in rows)

    v_e = [classify(r["d_tilde"], r["k_max"], N, "e") for r in rows]
    v_10 = [classify(r["d_tilde"], r["k_max"], N, "10") for r in rows]
    vt_e, cnt_e = majority(v_e)
    vt_10, cnt_10 = majority(v_10)

    # Caveman with matched parameters is deterministic (connected_caveman_graph takes
    # no randomness), so all draws coincide and sd=0 is construction, not measurement.
    degenerate = bool(np.std(rho) == 0.0 and len(rho) > 1)

    return {
        "n_graphs": len(graphs),
        "d_tilde": summarize(d),
        "k_max": summarize(km),
        "sqrt_k_max": summarize([math.sqrt(x) for x in km]),
        "rho": summarize(rho),
        "k_mean": summarize([r["k_mean"] for r in rows]),
        "n_nodes": summarize([r["n"] for r in rows]),
        "verdict_ln": vt_e, "verdict_counts_ln": cnt_e,
        "verdict_log10": vt_10, "verdict_counts_log10": cnt_10,
        "d_tilde_xcheck_max_abs_err": xcheck,
        "degree_bounds_ok": bounds_ok,
        "degenerate": degenerate,
        "n_eff": 1 if degenerate else len(graphs),
        "per_graph": {"d_tilde": d, "k_max": km, "rho": rho},
    }


# ----------------------------- blocks -----------------------------
def block1_classification(N=1000, ng=NG_MAIN):
    """The classification that speaks to Sec. 4.3 and Table 3: the paper's own
    unmatched design at N=1000."""
    t0 = time.time()
    out = {"N": N, "n_graphs": ng, "design": "unmatched (make_generators)",
           "margin_ln": math.log(N), "margin_log10": math.log10(N),
           "topo_seed": 0, "classes": {}}
    for ci, cname in enumerate(CLASSES):
        r = measure_class(cname, N, ng, ci, matched=False)
        out["classes"][cname] = r
        print(f"[B1 {cname:16s}] <k2>/<k>={r['d_tilde']['mean']:8.2f}  "
              f"k_max={r['k_max']['mean']:7.1f}  rho={r['rho']['mean']:6.3f}  "
              f"(margin {out['margin_ln']:.2f})  -> {r['verdict_ln']}", flush=True)
    out["wallclock_seconds"] = time.time() - t0
    return out


def block2_size_trend(sizes=SIZES_TREND, ng=NG_TREND):
    """Direction of travel with N, at MATCHED mean degree so the trend reflects the
    degree tail rather than density growing with N (run.py:107-120, Rule N3)."""
    t0 = time.time()
    out = {"sizes": list(sizes), "n_graphs": ng, "design": "matched <k>=10",
           "topo_seed": 0, "classes": {c: {} for c in CLASSES}}
    for N in sizes:
        for ci, cname in enumerate(CLASSES):
            r = measure_class(cname, N, ng, ci, matched=True)
            r["margin_ln"] = math.log(N)
            out["classes"][cname][str(N)] = r
            print(f"[B2 N={N:5d} {cname:16s}] rho={r['rho']['mean']:6.3f}  "
                  f"sqrt(k_max)={r['sqrt_k_max']['mean']:6.2f}  "
                  f"-> {r['verdict_ln']}", flush=True)
    out["wallclock_seconds"] = time.time() - t0
    return out


def block3_lambda_anchor(N=1000, ng=NG_MAIN):
    """Measured lambda_max against both branch predictions.

    The asymptotic conditions may assert nothing at this size; the measurement still
    says which of the two formulas is closer in fact.  Lanczos (k=1, largest
    algebraic) is cross-checked against dense eigvalsh on the first three graphs of
    each class -- verification criterion 5.
    """
    t0 = time.time()
    out = {"N": N, "n_graphs": ng, "design": "unmatched (make_generators)",
           "topo_seed": 0, "classes": {}}
    for ci, cname in enumerate(CLASSES):
        graphs = gen_graphs(cname, N, ng, ci, matched=False, topo_seed=0)
        lam, dt, rk, perron_ok, xerr = [], [], [], True, 0.0
        for gi, G in enumerate(graphs):
            A = nx.to_scipy_sparse_array(G, dtype=float, format="csr")
            l1 = float(eigsh(A, k=1, which="LA", return_eigenvectors=False)[0])
            s = degree_stats(G)
            if gi < 3:      # dense cross-check on a subsample
                ld = float(eigvalsh(nx.to_numpy_array(G))[-1])
                xerr = max(xerr, abs(l1 - ld) / abs(ld))
            # Perron bound: the spectral radius is never below the mean degree.
            if l1 < s["k_mean"] - 1e-9:
                perron_ok = False
            lam.append(l1); dt.append(s["d_tilde"]); rk.append(math.sqrt(s["k_max"]))
        lam, dt, rk = map(np.asarray, (lam, dt, rk))
        out["classes"][cname] = {
            "n_graphs": len(graphs),
            "lambda_max": summarize(lam),
            # signed relative deviation of each branch prediction from the measurement
            "rel_dev_d_tilde": summarize((dt - lam) / lam),
            "rel_dev_sqrt_k_max": summarize((rk - lam) / lam),
            "closer_branch": ("ratio"
                              if np.mean(np.abs(dt - lam)) < np.mean(np.abs(rk - lam))
                              else "sqrt_kmax"),
            "lanczos_vs_dense_max_rel_err": xerr,
            "perron_bound_holds": perron_ok,
        }
        c = out["classes"][cname]
        print(f"[B3 {cname:16s}] lam_max={c['lambda_max']['mean']:8.2f}  "
              f"dev(<k2>/<k>)={c['rel_dev_d_tilde']['mean']:+7.3f}  "
              f"dev(sqrt k_max)={c['rel_dev_sqrt_k_max']['mean']:+7.3f}  "
              f"-> closer: {c['closer_branch']}", flush=True)
    out["wallclock_seconds"] = time.time() - t0
    return out


# ----------------------------- outputs -----------------------------
AGG_COLS = ["block", "addresses", "design", "graph_class", "graph_class_label", "N",
            "n_graphs", "n_eff", "degenerate", "quantity", "estimate", "sd", "min",
            "max", "verdict_ln", "verdict_log10", "margin_ln", "source_file"]


def build_aggregate(res):
    """Tidy/long aggregate.csv -- one row per (block, class, N, quantity) estimate.

    Long rather than wide because the three blocks measure different quantities at
    different sizes; a wide table would be mostly empty cells.  Every figure in
    viz_schema.json therefore filters on `block` and `quantity`.
    """
    rows = []

    def emit(block, design, cname, N, r, quantities, margin):
        for q in quantities:
            s = r[q]
            rows.append({
                "block": block, "addresses": "R-C12", "design": design,
                "graph_class": TAG[cname], "graph_class_label": cname, "N": N,
                "n_graphs": r["n_graphs"], "n_eff": r.get("n_eff", r["n_graphs"]),
                "degenerate": r.get("degenerate", False), "quantity": q,
                "estimate": s["mean"], "sd": s["sd"], "min": s["min"], "max": s["max"],
                "verdict_ln": r.get("verdict_ln", ""),
                "verdict_log10": r.get("verdict_log10", ""),
                "margin_ln": margin, "source_file": "clv_branch.json",
            })

    b1 = res["block1"]
    for cname, r in b1["classes"].items():
        emit("block1_classification", b1["design"], cname, b1["N"], r,
             ["d_tilde", "k_max", "sqrt_k_max", "rho", "k_mean"], b1["margin_ln"])

    b2 = res["block2"]
    for cname, per_N in b2["classes"].items():
        for Ns, r in per_N.items():
            emit("block2_size_trend", b2["design"], cname, int(Ns), r,
                 ["d_tilde", "k_max", "sqrt_k_max", "rho", "k_mean"], r["margin_ln"])

    b3 = res["block3"]
    for cname, r in b3["classes"].items():
        emit("block3_lambda_anchor", b3["design"], cname, b3["N"], r,
             ["lambda_max", "rel_dev_d_tilde", "rel_dev_sqrt_k_max"], math.log(b3["N"]))

    path = os.path.join(RES, "aggregate.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=AGG_COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote results/aggregate.csv ({len(rows)} rows)")

    schema = {
        "_comment": (
            "Plot recipe for aggregate.csv. The dashboard renders faithfully and does "
            "not infer the science, so each figure states its own slice. aggregate.csv "
            "is tidy/long: one row per estimate, so EVERY figure must filter on `block` "
            "and on `quantity`, or it will put incompatible quantities on one axis."),
        "figures": [
            {
                "title": "How far each ensemble sits from the CLV branch boundary (N=1000)",
                "plot_type": "bar", "x_axis": "graph_class", "y_axis": "estimate",
                "z_axis": None, "series": None,
                "filters": {"block": "block1_classification", "quantity": "rho"},
                "log_scale_x": False, "log_scale_y": False,
                "_note": ("R-C12, the headline. rho = (<k^2>/<k>)/sqrt(k_max). The "
                          "ratio branch needs rho > margin_ln (~6.91 at N=1000), the "
                          "sqrt(k_max) branch needs rho < 1/margin_ln (~0.145); "
                          "between them neither is asserted. Read the bars AGAINST the "
                          "margin_ln column, not on their own: the verdict is the "
                          "distance from that boundary, and a bare in/out reading "
                          "would restate the size of the margin rather than a "
                          "property of the ensembles. Linear y -- the boundary is a "
                          "fixed value on this axis and a log scale would hide how "
                          "far away it is."),
            },
            {
                "title": "Direction of travel: rho vs N at matched mean degree",
                "plot_type": "line", "x_axis": "N", "y_axis": "estimate",
                "z_axis": None, "series": "graph_class",
                "filters": {"block": "block2_size_trend", "quantity": "rho"},
                "log_scale_x": True, "log_scale_y": False,
                "_note": ("The block that carries actual information about the "
                          "ensembles: whether each is moving toward a branch or away. "
                          "<k> is matched at 10 across sizes, so the trend is the "
                          "degree tail and not rising density. Log x because the three "
                          "sizes are doublings. Caveman is DEGENERATE here "
                          "(connected_caveman_graph is deterministic, so all draws "
                          "coincide, n_eff=1, sd=0 by construction) -- check the "
                          "`degenerate` column before reading its band as a "
                          "measurement."),
            },
            {
                "title": "Which branch formula is actually closer to the measured lambda_max",
                "plot_type": "bar", "x_axis": "graph_class", "y_axis": "estimate",
                "z_axis": None, "series": "quantity",
                "filters": {"block": "block3_lambda_anchor",
                            "quantity": ["rel_dev_d_tilde", "rel_dev_sqrt_k_max"]},
                "log_scale_x": False, "log_scale_y": False,
                "_note": ("Signed relative deviation (prediction - measured)/measured, "
                          "so zero is exact and the sign says over- or under-shoot. "
                          "The empirical answer the asymptotic cannot give at these "
                          "sizes: whichever bar is nearer zero is the closer formula, "
                          "whether or not either branch's hypotheses are met."),
            },
        ],
    }
    with open(os.path.join(RES, "viz_schema.json"), "w") as f:
        json.dump(schema, f, indent=2)
    print("wrote results/viz_schema.json (3 figures)")


def append_log(entry):
    """Append-only run log. Never rewrites a previous entry."""
    if os.path.exists(LOG):
        doc = json.load(open(LOG))
    else:
        doc = {
            "experiment_id": "2026-08-04_clv_branch_classification",
            "paper_project": "2026-FRC-IPR",
            "opportunity_reference": "opportunities.md #1",
            "mode": "networks",
            "subareas_active": ["networks"],
            "target_venue": "Chaos, Solitons & Fractals (Elsevier)",
            "created_at": datetime.now(timezone.utc).astimezone().isoformat(),
            "provenance_note": (
                "Answers peer-review finding R-C12, delegated to experiment-runner by "
                "address-review wave 9. The attribution half of R-C12 (the missing "
                "ChungLuVu2003 bib entry) was closed in wave 9; this experiment closes "
                "the measurement half -- the second caveat of the opening paragraph of "
                "Sec. 4.3, 'we do not determine it here'. FRESH SEEDED SAMPLE: the "
                "bandwidth-control topologies of Table 3 were drawn before the "
                "2026-08-03 seeding fix and cannot be regenerated (run.py:126-138), so "
                "this is a new draw of the SAME DESIGN, not a measurement of those "
                "graphs."),
            "runs": [],
        }
    # Sequential, assigned here rather than by the caller: the log is append-only, so
    # the position in the list IS the identifier and the two can never disagree.
    entry["run_id"] = f"r{len(doc['runs']) + 1:04d}"
    doc["runs"].append(entry)
    with open(LOG, "w") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)


def capture_env():
    """Write env/system_info.json. Called by every real run, and available on its own
    via --capture-env so the environment can be re-captured without re-running the
    campaign."""
    env = os.path.join(HERE, "env")
    os.makedirs(env, exist_ok=True)
    path = os.path.join(env, "system_info.json")
    with open(path, "w") as f:
        json.dump(system_info(), f, indent=2)
    print(f"wrote env/system_info.json")


def system_info():
    import scipy
    return {
        "captured_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "os": {"platform": platform.platform(), "kernel": platform.release()},
        "cpu": {"model": _cpu_model(), "arch": platform.machine(),
                "logical_cores": os.cpu_count()},
        "memory": {"total_kb": _meminfo()},
        "gpu": {"present": False,
                "note": "No GPU compute; the one eigensolve block is CPU LAPACK/ARPACK."},
        "python": {
            "version": platform.python_version(),
            "venv": os.environ.get("VIRTUAL_ENV", sys.prefix),
            "key_packages": {"numpy": np.__version__, "scipy": scipy.__version__,
                             "networkx": nx.__version__},
        },
        "threading_note": (
            "Blocks run strictly sequentially. The sibling campaign measured 12.6 "
            "s/graph for two concurrent eigensolve campaigns against 2.7 s/graph "
            "sequentially on these 8 cores (2026-08-03 system_info.json)."),
    }


def _cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _meminfo():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


# ----------------------------- driver -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="N=200, 5 graphs/class, all three blocks (<1 min)")
    ap.add_argument("--all", action="store_true", help="the real campaign")
    ap.add_argument("--capture-env", action="store_true",
                    help="write env/system_info.json and exit")
    a = ap.parse_args()
    if a.capture_env:
        capture_env()
        return
    if not (a.smoke or a.all):
        ap.error("choose --smoke, --all or --capture-env")

    capture_env()
    t0 = time.time()
    started = datetime.now(timezone.utc).astimezone().isoformat()

    if a.smoke:
        res = {"block1": block1_classification(N=200, ng=5),
               "block2": block2_size_trend(sizes=(200, 400), ng=5),
               "block3": block3_lambda_anchor(N=200, ng=5)}
    else:
        res = {"block1": block1_classification(),
               "block2": block2_size_trend(),
               "block3": block3_lambda_anchor()}

    res["smoke"] = bool(a.smoke)
    res["generated_at"] = started
    res["margin_note"] = (
        "Branch conditions as main.tex:500 states them: the <k^2>/<k> branch requires "
        "rho > log N, the sqrt(k_max) branch requires rho < 1/log N, and between them "
        "neither is asserted. The exact CLV margin convention (log n vs log^2 n) was "
        "NOT verified from source -- the paper is not in the local repository. rho is "
        "reported so the verdict is re-derivable under any convention; log10 verdicts "
        "accompany the natural-log ones as sensitivity.")
    res["sample_note"] = (
        "FRESH SEEDED DRAW of the bandwidth-control design, not the graphs behind "
        "Table 3, which were drawn unseeded and cannot be regenerated "
        "(run.py:126-138).")

    fname = "clv_branch_smoke.json" if a.smoke else "clv_branch.json"
    with open(os.path.join(RES, fname), "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nwrote results/{fname}")

    if not a.smoke:
        build_aggregate(res)

    wall = time.time() - t0
    append_log({
        "addresses": ["R-C12"],
        "timestamp_start": started,
        "timestamp_end": datetime.now(timezone.utc).astimezone().isoformat(),
        "wallclock_seconds": round(wall, 1),
        "wallclock_source": "measured in-script (time.time around the three blocks)",
        "peak_memory_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "peak_memory_source": "resource.getrusage(RUSAGE_SELF).ru_maxrss, measured",
        "status": "success",
        "seed": BASE_SEED,
        "parameters": {
            "script": "code/clv_branch.py",
            "mode": "smoke" if a.smoke else "full",
            "blocks": ["block1_classification", "block2_size_trend",
                       "block3_lambda_anchor"],
            "n_graphs_main": 5 if a.smoke else NG_MAIN,
            "n_graphs_trend": 5 if a.smoke else NG_TREND,
            "sizes_trend": [200, 400] if a.smoke else list(SIZES_TREND),
            "topo_seed": 0,
            "classes": [TAG[c] for c in CLASSES],
        },
        "outputs": {"results": [f"results/{fname}"] +
                    ([] if a.smoke else ["results/aggregate.csv",
                                         "results/viz_schema.json"])},
    })
    print(f"total wallclock {wall:.1f}s")


if __name__ == "__main__":
    main()
