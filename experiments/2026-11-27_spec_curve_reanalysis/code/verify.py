#!/usr/bin/env python3
"""Verification ladder of plan.md, in dependency order.

  --smoke   V0 input integrity
            V1 S1 point estimates and tolerances reproduce the archive
            V2 S1 iid and clustered intervals reproduce the archive (15 cells)
            V3 polynomial construction is span-preserving (S2, S7, S8)
            -> results/verification_smoke.json  (carries its own run record)

  (default) V4 consistency with the exploratory probe (revision_plan.md)
            V5 bootstrap health (valid-resample counts)
            V6 balanced-panel structure of the W/B test
            V8 aggregate.csv round trip
            -> results/verification.json
            Needs the outputs of spec_curve.py, isolated_predictors.py,
            wb_scaling.py and build_aggregate.py. V7 (SBM reproduction gate) lives in
            modularity_sbm.py, next to the regeneration it checks.

A failure stops the ladder: later steps are meaningless once an earlier one fails.

Run:  ../../../.venv/bin/python verify.py --smoke
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

sys.path.insert(0, os.path.join(C.EXP, "2026-06-20_baseline_partial_control", "code"))
from baseline_control import partial_corr  # noqa: E402  (reference for V1 only)

TOL_POINT = 1e-10
TOL_CI = 1e-9
TOL_SPAN = 1e-8
TOL_PROBE = 1e-3
TOL_JSON = os.path.join(C.EXP, "2026-08-04_triangle_tolerance", "results",
                        "tolerance_T.json")


# ---------------------------------------------------------------------------- smoke
def v0(data, raw):
    problems = []
    if raw.get("W_list") != C.W_LIST:
        problems.append(f"W_list {raw.get('W_list')} != {C.W_LIST}")
    for key, want in (("N", C.N), ("n_graphs", C.NG), ("B_bootstrap", C.B_BOOT),
                      ("seeded", True), ("topo_seed", 0)):
        if raw.get(key) != want:
            problems.append(f"{key} = {raw.get(key)!r}, expected {want!r}")
    for c in C.CLASSES:
        d = data[c]
        for q in ("F", "k", "k2", "T", "B"):
            if d[q].shape != (C.NG,):
                problems.append(f"{c} {q} shape {d[q].shape}")
            if not np.all(np.isfinite(d[q])):
                problems.append(f"{c} {q} non-finite")
        if not np.all(d["B"] > 0):
            problems.append(f"{c} B <= 0")
        for W in C.W_LIST:
            y = d["ipr"][W]
            if y.shape != (C.NG,) or not np.all(np.isfinite(y)) or not np.all(y > 0):
                problems.append(f"{c} W={W} ipr invalid")
    return {"passed": not problems, "problems": problems}


def v1(data, raw):
    with open(TOL_JSON, encoding="utf-8") as f:
        tol_arch = json.load(f)["classes"]
    rows, dev_arch, dev_ref, dev_tol = [], 0.0, 0.0, 0.0
    for c in C.CLASSES:
        d = data[c]
        Z = C.spec_columns("S1", d)
        tol = C.tolerance(d["T"], Z)
        dt = abs(tol - tol_arch[c]["tolerance"])
        dev_tol = max(dev_tol, dt)
        for W in C.W_LIST:
            y = d["ipr"][W]
            r = C.partial_r(d["T"], y, Z)
            r_arch = raw["classes"][c]["perW"][str(W)]["partial_T_ipr_given_k_k2_B"]
            r_ref = partial_corr(d["T"], y, [d["k"], d["k2"], d["B"]])
            da, dr = abs(r - r_arch), abs(r - r_ref)
            dev_arch, dev_ref = max(dev_arch, da), max(dev_ref, dr)
            rows.append({"class": c, "W": W, "r": r, "r_archived": r_arch,
                         "r_partial_corr_raw": r_ref, "dev_archived": da,
                         "dev_partial_corr": dr, "tolerance": tol,
                         "tolerance_archived": tol_arch[c]["tolerance"],
                         "dev_tolerance": dt})
    passed = max(dev_arch, dev_ref, dev_tol) <= TOL_POINT
    return {"passed": passed, "threshold": TOL_POINT,
            "max_dev_r_vs_archive": dev_arch, "max_dev_r_vs_partial_corr": dev_ref,
            "max_dev_tolerance_vs_triangle_tolerance": dev_tol, "cells": rows}


def v2(data, raw):
    rows, dev_i, dev_c, g_problems = [], 0.0, 0.0, []
    for c in C.CLASSES:
        d = data[c]
        labels, G = C.clusters_of(c, d["k"])
        G_arch = raw["classes"][c]["n_clusters"]
        if G != G_arch or G != C.EXPECTED_G[c]:
            g_problems.append(f"{c}: G={G}, archived {G_arch}, expected {C.EXPECTED_G[c]}")
        Z = C.spec_columns("S1", d)
        tol = C.tolerance(d["T"], Z)
        for W in C.W_LIST:
            y = d["ipr"][W]
            cell = C.partial_cell(d["T"], y, Z, labels, G, tol)
            arch = raw["classes"][c]["perW"][str(W)]
            di = max(abs(a - b) for a, b in zip(cell["ci_iid"], arch["ci_iid"]))
            dc = max(abs(a - b) for a, b in zip(cell["ci_clustered"], arch["ci_clustered"]))
            dev_i, dev_c = max(dev_i, di), max(dev_c, dc)
            rows.append({"class": c, "W": W, "G": G,
                         "ci_iid": cell["ci_iid"], "ci_iid_archived": arch["ci_iid"],
                         "ci_clustered": cell["ci_clustered"],
                         "ci_clustered_archived": arch["ci_clustered"],
                         "n_valid_iid": cell["n_valid_iid"],
                         "n_valid_clustered": cell["n_valid_clustered"],
                         "dev_iid": di, "dev_clustered": dc})
    passed = (not g_problems) and max(dev_i, dev_c) <= TOL_CI
    return {"passed": passed, "threshold": TOL_CI, "max_dev_ci_iid": dev_i,
            "max_dev_ci_clustered": dev_c, "cluster_problems": g_problems,
            "cells": rows}


def v3(data):
    rows, worst_res, worst_r, worst_tol = [], 0.0, 0.0, 0.0
    for c in ("Erdős-Rényi", "Barabási-Albert", "SBM", "Watts-Strogatz"):
        d = data[c]
        for s in ("S2", "S7", "S8"):
            Zc, Zr = C.spec_columns(s, d), C.spec_columns(s, d, raw=True)
            Xc, Xr = C.design(Zc), C.design(Zr)
            cond_raw = float(np.linalg.cond(Xr))
            Y = np.column_stack([d["T"]] + [d["ipr"][W] for W in C.W_LIST])
            Ec, Er = C.resid(Y, Xc), C.resid(Y, Xr)
            scale = np.linalg.norm(Ec, axis=0)
            rel = float(np.max(np.linalg.norm(Ec - Er, axis=0) / scale))
            dtol = abs(C.tolerance(d["T"], Zc) - C.tolerance(d["T"], Zr))
            dr = max(abs(C.partial_r(d["T"], d["ipr"][W], Zc)
                         - C.partial_r(d["T"], d["ipr"][W], Zr)) for W in C.W_LIST)
            worst_res, worst_r, worst_tol = (max(worst_res, rel), max(worst_r, dr),
                                             max(worst_tol, dtol))
            rows.append({"class": c, "spec": s, "cond_raw_design": cond_raw,
                         "cond_centred_design": float(np.linalg.cond(Xc)),
                         "max_rel_residual_diff": rel, "max_dev_partial_r": dr,
                         "dev_tolerance": dtol})
    passed = max(worst_res, worst_r, worst_tol) <= TOL_SPAN
    return {"passed": passed, "threshold": TOL_SPAN,
            "max_rel_residual_diff": worst_res, "max_dev_partial_r": worst_r,
            "max_dev_tolerance": worst_tol, "cells": rows,
            "note": "Caveman excluded on the raw side: its raw B^3 design is too "
                    "ill-conditioned to serve as the reference."}


# ----------------------------------------------------------------------------- full
# Exploratory probe, revision_plan.md section "Sondagem exploratoria" (printed to 3
# decimals). Not evidence: V4 only guards against the probe and this campaign
# computing different things.
PROBE_SPEC_SBM = {  # spec -> (W=0.5, W=4, W=20)
    "S1": (0.674, 0.422, 0.110), "S2": (0.672, 0.427, 0.118),
    "S3": (0.415, 0.161, 0.004), "S4": (0.360, 0.048, -0.161),
    "S5": (0.396, 0.056, -0.158), "S6": (0.599, 0.415, 0.169),
    "S7": (0.624, 0.411, 0.111), "S8": (0.623, 0.511, 0.393),
    "S9": (0.507, 0.454, 0.438),
}
PROBE_R2 = {  # class -> predictor -> (W=0.5, W=20)
    "Erdős-Rényi": {"B": (0.738, 0.626), "rho": (0.724, 0.611),
                    "F": (0.731, 0.619), "T": (0.583, 0.465)},
    "Barabási-Albert": {"B": (0.620, 0.817), "rho": (0.639, 0.839),
                        "F": (0.648, 0.847), "T": (0.530, 0.732)},
    "SBM": {"B": (0.851, 0.737), "rho": (0.845, 0.727),
            "F": (0.860, 0.725), "T": (0.353, 0.419)},
    "Caveman": {"B": (0.219, 0.156), "rho": (0.219, 0.156),
                "F": (0.225, 0.161), "T": (0.221, 0.157)},
    "Watts-Strogatz": {"B": (0.638, 0.984), "rho": (0.565, 0.960),
                       "F": (0.735, 0.840), "T": (0.001, 0.130)},
}
PROBE_WB = {  # class -> (R2 free, R2 restricted, -b/a)
    "Erdős-Rényi": (0.738, 0.721, 1.71), "Barabási-Albert": (0.814, 0.786, 2.41),
    "SBM": (0.763, 0.759, 1.64), "Watts-Strogatz": (0.899, 0.894, 1.55),
    "Caveman": (0.307, 0.053, -0.59),
}


def _load(name):
    with open(os.path.join(C.RES, name), encoding="utf-8") as f:
        return json.load(f)


def v4():
    sc, ip, wb = _load("spec_curve.json"), _load("isolated_predictors.json"), \
        _load("wb_scaling.json")
    mism, n_checked = [], 0
    for s, vals in PROBE_SPEC_SBM.items():
        for W, want in zip(C.W_LIST, vals):
            got = sc["classes"]["SBM"]["specs"][s]["perW"][str(W)]["r"]
            n_checked += 1
            if abs(got - want) > TOL_PROBE:
                mism.append({"what": f"spec SBM {s} W={W}", "probe": want, "got": got})
    for c, preds in PROBE_R2.items():
        for p, (w05, w20) in preds.items():
            for W, want in ((0.5, w05), (20.0, w20)):
                got = ip["classes"][c]["perW"][str(W)][p]["R2"]
                n_checked += 1
                if abs(got - want) > TOL_PROBE:
                    mism.append({"what": f"R2 {c} {p} W={W}", "probe": want, "got": got})
    for c, (r2f, r2r, ratio) in PROBE_WB.items():
        rec = wb["classes"][c]["point"]
        for key, want, tol in (("R2_free", r2f, TOL_PROBE), ("R2_restricted", r2r, TOL_PROBE),
                               ("ratio_minus_b_over_a", ratio, 0.01)):
            n_checked += 1
            if abs(rec[key] - want) > tol:
                mism.append({"what": f"W/B {c} {key}", "probe": want, "got": rec[key]})
    return {"passed": not mism, "n_checked": n_checked, "mismatches": mism,
            "note": "ratio compared to +-0.01 (probe printed 2 decimals)"}


def v5():
    """Every n_valid_* counter in every result file (plan.md: 'per cell'). The first
    version scanned spec_curve.json only and passed having seen 270 of 564 counters;
    fixed to walk all four files, and the number examined is reported."""
    flagged, examined = [], []

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                if k.startswith("n_valid") and isinstance(v, int):
                    examined.append(v)
                    if v < 1900:
                        flagged.append(f"{path}/{k}={v}")
                else:
                    walk(v, f"{path}/{k}")

    for name in ("spec_curve.json", "isolated_predictors.json", "wb_scaling.json",
                 "modularity_sbm.json"):
        if os.path.exists(os.path.join(C.RES, name)):
            walk(_load(name), name)
    return {"passed": True, "flag_below": 1900, "n_examined": len(examined),
            "n_below_2000": sum(v < 2000 for v in examined),
            "min_valid": min(examined) if examined else None, "flagged": flagged,
            "note": "V5 never fails; flagged cells are reported in the README."}


def v6(data):
    wb = _load("wb_scaling.json")
    rows, problems = [], []
    logW = np.log(np.asarray(C.W_LIST))
    for c in C.CLASSES:
        d = data[c]
        lb = np.log(d["B"])
        Y = np.column_stack([np.log(d["ipr"][W]) for W in C.W_LIST])  # (120, 3)
        y = Y.ravel()                         # graph-major, W-minor
        lw = np.tile(logW, C.NG)
        lbr = np.repeat(lb, len(C.W_LIST))
        corr = C.pearson(lw, lbr)
        a_means = np.polyfit(logW, Y.mean(axis=0), 1)[0]
        b_means = np.polyfit(lb, Y.mean(axis=1), 1)[0]
        pt = wb["classes"][c]["point"]
        da, db = abs(a_means - pt["a"]), abs(b_means - pt["b"])
        if abs(corr) > 1e-12 or da > 1e-10 or db > 1e-10:
            problems.append(c)
        rows.append({"class": c, "corr_logW_logB": corr, "a_from_W_means": a_means,
                     "b_from_graph_means": b_means, "dev_a": da, "dev_b": db,
                     "var_logW": float(np.var(lw)), "var_logB": float(np.var(lbr))})
    return {"passed": not problems, "problems": problems, "rows": rows}


def v8():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import build_aggregate as BA
    expected = BA.build_rows()
    with open(os.path.join(C.RES, "aggregate.csv"), newline="", encoding="utf-8") as f:
        got = list(csv.DictReader(f))
    problems = []
    if len(got) != len(expected):
        problems.append(f"row count {len(got)} != {len(expected)}")
    for i, (e, g) in enumerate(zip(expected, got)):
        for col in BA.COLUMNS:
            ev, gv = e.get(col, ""), g.get(col, "")
            if ev == "" and gv == "":
                continue
            try:
                ef, gf = float(ev), float(gv)
                if not (np.isnan(ef) and np.isnan(gf)) and \
                        abs(ef - gf) > 1e-12 * max(1.0, abs(ef)):
                    problems.append(f"row {i} {col}: {gv} != {ev}")
            except (TypeError, ValueError):
                if str(ev) != gv:
                    problems.append(f"row {i} {col}: {gv!r} != {ev!r}")
    counts = {}
    for g in got:
        counts[g["block"]] = counts.get(g["block"], 0) + 1
    bad_counts = {b: (counts.get(b, 0), n) for b, n in BA.EXPECTED_ROWS().items()
                  if counts.get(b, 0) != n}
    if bad_counts:
        problems.append(f"block row counts (got, expected): {bad_counts}")
    return {"passed": not problems, "problems": problems[:50],
            "n_problems": len(problems), "rows_per_block": counts}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    t_start, t0 = C.now_iso(), time.time()
    data, sha, raw = C.load_source()
    out = {"experiment_id": C.EXPERIMENT_ID, "source": C.SRC_REL,
           "source_sha256": sha, "source_commit": C.SRC_COMMIT,
           "mode": "smoke" if a.smoke else "full", "steps": {}}
    ladder = ([("V0", lambda: v0(data, raw)), ("V1", lambda: v1(data, raw)),
               ("V2", lambda: v2(data, raw)), ("V3", lambda: v3(data))]
              if a.smoke else
              [("V4", v4), ("V5", v5), ("V6", lambda: v6(data)), ("V8", v8)])
    all_passed = True
    for name, fn in ladder:
        res = fn()
        out["steps"][name] = res
        flag = "PASS" if res["passed"] else "FAIL"
        summary = {k: v for k, v in res.items()
                   if k.startswith("max_dev") or k.startswith("max_rel")
                   or k in ("n_checked", "n_examined", "min_valid", "flagged",
                            "problems", "cluster_problems")}
        print(f"{name}: {flag}  {json.dumps(summary, ensure_ascii=False)}", flush=True)
        if not res["passed"]:
            all_passed = False
            print(f"stopping: {name} failed, later steps are meaningless", flush=True)
            break
    t1 = time.time()
    exit_code = 0 if all_passed else 1
    out["passed"] = all_passed
    out["run_record"] = C.run_record(
        run_id="r0001" if a.smoke else None,
        script="code/verify.py" + (" --smoke" if a.smoke else ""),
        t_start_iso=t_start, t0=t0, t1=t1,
        status="success" if all_passed else "failure", exit_code=exit_code,
        parameters={"steps": [n for n, _ in ladder], "B_bootstrap": C.B_BOOT,
                    "tolerances": {"point": TOL_POINT, "ci": TOL_CI, "span": TOL_SPAN,
                                   "probe": TOL_PROBE}},
        seeds={"iid": C.SEED_IID, "clustered": C.SEED_CLU},
        outputs={"result_files": ["results/verification_smoke.json" if a.smoke
                                  else "results/verification.json"]},
        notes="Stage 2 smoke test" if a.smoke else "post-analysis verification")
    C.write_json("verification_smoke.json" if a.smoke else "verification.json", out)
    print(f"{'ALL PASS' if all_passed else 'FAILED'}  ({t1 - t0:.1f} s)")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
