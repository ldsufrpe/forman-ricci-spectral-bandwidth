#!/usr/bin/env python3
"""Method (3) of plan.md: the diagnostics the paper applies to <F>, applied to <kappa>.
Card R3-1.

Runs in the PROJECT .venv. Imports the pure functions of the 2026-11-27 campaign's
common.py (commit 3885947, sha256 checked by V0) so that every statistic is computed by
the very code that produced Table 5, Table S5 and the modularity results; never calls
its write_json or run_record, which write into that campaign.

Order:
  V7 positive control first: the same code with T in place of <kappa> must reproduce
     spec_curve.json (108 cells, 12 labels) and isolated_predictors.json (60 cells and
     r(<F>, B)) of the four classes to 1e-12, and the S1 condition number the archived
     kappa of bandwidth_seeded.json to 1e-9 relative. If it fails, nothing else runs.
  (a) r(<kappa>, X), X in {<F>, B, <k>, <k2>, <k2>/<k>, T}, and Q in the SBM;
  (b) isolated R^2 and signed r of <kappa> for <IPR> at each W;
  (c) specification curve r(<kappa>, <IPR> | S1..S9), tolerance, VIF = 1/tolerance and
      scaled condition numbers; summary rule; outcome of the table fixed in plan.md;
  (d) SBM sensitivity with T, Q, and both among the controls; R^2 of <kappa> on
      (p_in, p_out) and of its S1 residual on log(p_in/p_out);
  (e) Delta = <kappa> - (2/<k> - 1): descriptive only (P3), no macro.
Seeds 20260620 (iid) and 20260621 (clustered), 2000 resamples, as in the T campaign.

  ../../../.venv/bin/python orc_analysis.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_orc as O  # noqa: E402

sys.path.insert(0, os.path.join(O.EXP, O.SPEC_CAMPAIGN, "code"))
import common as C  # noqa: E402

WEAK, MID, STRONG = C.W_LIST
CORR_X = ["F", "B", "k", "k2", "rho", "T"]
X_LABEL = {"F": "<F>", "B": "B", "k": "<k>", "k2": "<k2>", "rho": "<k2>/<k>", "T": "T",
           "Q": "Q"}
VARIANTS = {"PlusT": ("T",), "PlusQ": ("Q",), "PlusTQ": ("T", "Q")}
ROBUST = ("robust_positive", "robust_negative")


# ---- copied verbatim ----------------------------------------------------------------------
def corr_cell(x, y, labels, G):
    """isolated_predictors.py:33, verbatim. r(x, y) and R^2 = r^2 with both intervals."""
    n = len(x)

    def stat(idx):
        r = C.pearson(x[idx], y[idx])
        return np.array([r, r * r])

    def degenerate(idx):
        return np.ptp(x[idx]) == 0 or np.ptp(y[idx]) == 0

    r = C.pearson(x, y)
    lo_i, hi_i, nv_i = C.boot_ci(stat, n, labels, G, False,
                                 np.random.default_rng(C.SEED_IID), degenerate)
    lo_c, hi_c, nv_c = C.boot_ci(stat, n, labels, G, True,
                                 np.random.default_rng(C.SEED_CLU), degenerate)
    return {"r": r, "R2": r * r,
            "r_ci_iid": [float(lo_i[0]), float(hi_i[0])],
            "r_ci_clustered": [float(lo_c[0]), float(hi_c[0])],
            "R2_ci_iid": [float(lo_i[1]), float(hi_i[1])],
            "R2_ci_clustered": [float(lo_c[1]), float(hi_c[1])],
            "n_valid_iid": nv_i, "n_valid_clustered": nv_c}


def stat_cell(stat, n, labels, G):
    """modularity_sbm.py:110, verbatim."""
    lo_i, hi_i, nv_i = C.boot_ci(stat, n, labels, G, False,
                                 np.random.default_rng(C.SEED_IID))
    lo_c, hi_c, nv_c = C.boot_ci(stat, n, labels, G, True,
                                 np.random.default_rng(C.SEED_CLU))
    return {"estimate": float(stat(np.arange(n))),
            "ci_iid": [float(lo_i[0]), float(hi_i[0])],
            "ci_clustered": [float(lo_c[0]), float(hi_c[0])],
            "n_valid_iid": nv_i, "n_valid_clustered": nv_c}


def vif_and_kappa(cols):
    """rerun_bandwidth_seeded.py:76, verbatim. VIF per predictor and Belsley-Kuh-Welsch
    condition number of [1|cols]."""
    X = np.column_stack(cols).astype(float)
    vifs = []
    for j in range(X.shape[1]):
        y = X[:, j]
        Z = np.column_stack([np.ones(len(y))] + [X[:, m] for m in range(X.shape[1]) if m != j])
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
        resid = y - Z @ beta
        sst = float(((y - y.mean()) ** 2).sum())
        r2 = 1 - float(resid @ resid) / sst if sst > 0 else 1.0
        vifs.append(float(1.0 / (1 - r2)) if r2 < 1 else float("inf"))
    S = np.column_stack([np.ones(len(X))] + [X[:, m] for m in range(X.shape[1])])
    norms = np.linalg.norm(S, axis=0)
    norms[norms == 0] = 1.0
    sv = np.linalg.svd(S / norms, compute_uv=False)
    kappa = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
    return vifs, kappa


# ---- inputs -------------------------------------------------------------------------------
def load_kappa():
    man = O.read_json(os.path.join(O.DATA, "edges_manifest.json"))
    out, per = {}, {}
    for c in O.CLASSES:
        slug = O.SLUG[c]
        rows = sorted(O.read_jsonl(os.path.join(O.RES, f"kappa_{slug}.jsonl")),
                      key=lambda r: r["index"])
        if [r["index"] for r in rows] != list(range(O.NG)):
            raise SystemExit(f"{slug}: kappa missing for some graphs")
        for r in rows:
            g = man["classes"][slug]["graphs"][r["index"]]
            if r["E"] != g["E"] or r["sha256_canonical_edges"] != g["sha256_canonical_edges"]:
                raise SystemExit(f"{slug} g{r['index']}: kappa not aligned with the edge list")
            p = os.path.join(O.EDGE_KAPPA, slug, f"g{r['index']:03d}.npy")
            if O.sha256_bytes(np.load(p).tobytes()) != r["sha256_kappa"]:
                raise SystemExit(f"{slug} g{r['index']}: per-edge file changed")
        out[c] = np.asarray([r["kappa_mean"] for r in rows])
        per[c] = rows
    return out, per


def overlap(a, b):
    if a[0] > b[1]:
        return "above"
    if a[1] < b[0]:
        return "below"
    return "overlap"


# ---- V7 -----------------------------------------------------------------------------------
def positive_control(data, raw):
    sc = O.read_json(os.path.join(O.EXP, O.SPEC_CAMPAIGN, "results", "spec_curve.json"))
    ip = O.read_json(os.path.join(O.EXP, O.SPEC_CAMPAIGN, "results", "isolated_predictors.json"))
    maxdev, n, mism = 0.0, 0, []

    def cmp(a, b, where):
        nonlocal maxdev, n
        a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
        d = float(np.max(np.abs(a - b)))
        maxdev = max(maxdev, d)
        n += a.size
        if not d <= 1e-12:
            mism.append((where, d))

    for c in O.CLASSES:
        d = data[c]
        T = d["T"]
        labels, G = C.clusters_of(c, d["k"])
        arc = sc["classes"][c]
        for s in C.SPEC_IDS:
            Z = C.spec_columns(s, d)
            tol = C.tolerance(T, Z)
            cmp(tol, arc["specs"][s]["tolerance_T"], f"{c} {s} tol")
            for W in C.W_LIST:
                cell = C.partial_cell(T, d["ipr"][W], Z, labels, G, tol)
                a = arc["specs"][s]["perW"][str(W)]
                for key in ("r", "t", "p", "ci_iid", "ci_clustered", "n_valid_iid",
                            "n_valid_clustered"):
                    cmp(cell[key], a[key], f"{c} {s} W={W} {key}")
                if cell["status"] != a["status"]:
                    mism.append((f"{c} {s} W={W} status", 1.0))
                n += 1
        for W in C.W_LIST:
            statuses = [arc["specs"][s]["perW"][str(W)]["status"] for s in C.SPEC_IDS]
            rs = [arc["specs"][s]["perW"][str(W)]["r"] for s in C.SPEC_IDS]
            label, counts, rmin, rmax = C.classify(statuses, rs)
            if label != arc["summary"][str(W)]["label"]:
                mism.append((f"{c} W={W} label", 1.0))
            n += 1
        P = {"F": d["F"], "B": d["B"], "rho": d["k2"] / d["k"], "k": d["k"], "T": T}
        ia = ip["classes"][c]
        fb = corr_cell(d["F"], d["B"], labels, G)
        for key in ("r", "r_ci_iid", "r_ci_clustered"):
            cmp(fb[key], ia["F_vs_B"][key], f"{c} F_vs_B {key}")
        for W in C.W_LIST:
            for p in P:
                cell = corr_cell(P[p], d["ipr"][W], labels, G)
                a = ia["perW"][str(W)][p]
                for key in ("R2", "r", "R2_ci_iid", "R2_ci_clustered", "r_ci_iid",
                            "r_ci_clustered"):
                    cmp(cell[key], a[key], f"{c} W={W} {p} {key}")
        _, kap = vif_and_kappa([d["k"], d["k2"], d["B"]])
        rel = abs(kap - raw["classes"][c]["kappa"]) / raw["classes"][c]["kappa"]
        n += 1
        if not rel <= 1e-9:
            mism.append((f"{c} S1 condition number", rel))
    return {"passed": not mism, "items_examined": n, "max_abs_dev": maxdev,
            "mismatches": mism[:50],
            "what": "T in place of <kappa>: spec_curve.json (108 cells with tolerance, r, t, "
                    "p, both intervals, valid counts, status; 12 labels) and "
                    "isolated_predictors.json (60 cells, r(<F>,B)) of ER, BA, SBM, WS to "
                    "1e-12; S1 condition number against bandwidth_seeded.json kappa to 1e-9 "
                    "relative"}


# ---- outcome table of plan.md ---------------------------------------------------------------
def outcome(label, statuses, class_labels):
    """Outcome code of a (class, W) cell, from the table fixed in plan.md."""
    if label == "null_in_all":
        return "O1"
    if label == "unidentified_in_all":
        return "O2"
    if label in ROBUST:
        strong = any(class_labels[str(w)] in ROBUST for w in (MID, STRONG))
        return "O4" if strong else "O3"
    ident = [s for s in statuses if s != "unidentified"]
    if all(s == "null" for s in ident):
        return "O5a"
    if len(set(ident)) == 1 and ident[0] in ("supports_positive", "supports_negative"):
        return "O5b"
    return "O5c"


def outcome_sbm(label_v, label_base):
    if label_v == "unidentified_in_all":
        return "O6a"
    if label_v == "null_in_all":
        return "O6b"
    if label_v == label_base and label_v in ROBUST:
        return "O6c"
    return "O6d"


# ---- analyses -------------------------------------------------------------------------------
def spec_curve(x, d, labels, G, extra=None):
    """Nine specifications (optionally with extra standardized columns): cells + labels."""
    rec = {"specs": {}, "summary": {}}
    for s in C.SPEC_IDS:
        Z = C.spec_columns(s, d)
        if extra:
            Z = np.column_stack([Z] + [C.zscore(e) for e in extra])
        tol = C.tolerance(x, Z)
        srec = {"q": Z.shape[1], "tolerance": tol, "vif": 1.0 / tol if tol > 0 else float("inf"),
                "perW": {}}
        for W in C.W_LIST:
            srec["perW"][str(W)] = C.partial_cell(x, d["ipr"][W], Z, labels, G, tol)
        rec["specs"][s] = srec
    for W in C.W_LIST:
        statuses = [rec["specs"][s]["perW"][str(W)]["status"] for s in C.SPEC_IDS]
        rs = [rec["specs"][s]["perW"][str(W)]["r"] for s in C.SPEC_IDS]
        label, counts, rmin, rmax = C.classify(statuses, rs)
        rec["summary"][str(W)] = {"label": label, "counts": counts, "r_min": rmin,
                                  "r_max": rmax, "statuses": dict(zip(C.SPEC_IDS, statuses))}
    return rec


def main():
    t_start, t0 = O.now_iso(), time.time()
    data, sha, raw = C.load_source()
    if sha != O.SRC_SHA:
        raise SystemExit("V0: source sha256 changed")
    mod, mod_sha = O.load_modularity()
    kappa, per = load_kappa()
    base = {"experiment_id": O.EXPERIMENT_ID, "addresses": O.ADDRESSES, "source": O.SRC_REL,
            "source_sha256": sha, "B_bootstrap": C.B_BOOT,
            "seeds": {"iid": C.SEED_IID, "clustered": C.SEED_CLU},
            "imported": {"file": O.COMMON_REL, "sha256": O.sha256_file(O.COMMON_PY),
                         "commit": O.SPEC_COMMIT}}

    # ---- V7 first
    tv = time.time()
    pc = positive_control(data, raw)
    pc["wallclock_s"] = round(time.time() - tv, 1)
    O.write_json("positive_control.json", {**base, **pc})
    print(f"[V7] passed={pc['passed']} items={pc['items_examined']} "
          f"max_abs_dev={pc['max_abs_dev']:.1e} ({pc['wallclock_s']} s)", flush=True)
    if not pc["passed"]:
        raise SystemExit("V7 failed: the analysis code does not reproduce the T campaign")

    # ---- per-graph kappa
    kpg = {**base, "alpha": O.ALPHA, "method": "OTD", "library": "GraphRicciCurvature 0.6.1",
           "lly_note": "kappa_LLY = 2 kappa_{1/2} on every edge (Bourne et al., "
                       "arXiv:1704.04398, p. 2); every statistic of this campaign holds for "
                       "Lin-Lu-Yau", "classes": {}}
    for c in O.CLASSES:
        k = kappa[c]
        kpg["classes"][O.SLUG[c]] = {
            "kappa_mean_per_graph": k.tolist(),
            "E_per_graph": [r["E"] for r in per[c]],
            "kappa_sd_per_graph": [r["kappa_sd"] for r in per[c]],
            "kappa_min_per_graph": [r["kappa_min"] for r in per[c]],
            "kappa_max_per_graph": [r["kappa_max"] for r in per[c]],
            "frac_negative_per_graph": [r["frac_negative"] for r in per[c]],
            "summary": {"min": float(k.min()), "mean": float(k.mean()), "max": float(k.max()),
                        "lly_min": float(2 * k.min()), "lly_mean": float(2 * k.mean()),
                        "lly_max": float(2 * k.max())},
            "wallclock_s_total": float(sum(r["wallclock_s"] for r in per[c]))}
    O.write_json("kappa_per_graph.json", kpg)

    # ---- (a) correlations, (b) isolated, (c) curve and identification
    ip = O.read_json(os.path.join(O.EXP, O.SPEC_CAMPAIGN, "results", "isolated_predictors.json"))
    corr = {**base, "item": "(a) correlations of <kappa>", "classes": {}}
    iso = {**base, "item": "(b) isolated R^2 of <kappa>", "classes": {},
           "not_computed": ["paired difference R^2(<kappa>) - R^2(B) (author, P6)"]}
    curve = {**base, "item": "(c) specification curve of <kappa>",
             "tolerance_threshold": C.TOL_MIN, "spec_labels": C.SPEC_LABEL,
             "summary_rule": "inherited verbatim from 2026-11-27 (plan.md, Method 3)",
             "identification_rule": "only the tolerance identifies (plan.md); condition "
                                    "numbers are descriptive", "classes": {}}
    for c in O.CLASSES:
        d = data[c]
        x = kappa[c]
        labels, G = C.clusters_of(c, d["k"])
        X = {"F": d["F"], "B": d["B"], "k": d["k"], "k2": d["k2"], "rho": d["k2"] / d["k"],
             "T": d["T"]}
        if c == "SBM":
            X["Q"] = mod["Q"]
        corr["classes"][c] = {"n_design_points": G, "design_key": C.CLUSTER_KEY[c],
                              "cells": {q: corr_cell(x, v, labels, G) for q, v in X.items()}}
        crec = {"n_design_points": G, "design_key": C.CLUSTER_KEY[c], "perW": {}}
        for W in C.W_LIST:
            cell = corr_cell(x, d["ipr"][W], labels, G)
            a = ip["classes"][c]["perW"][str(W)]
            cell["vs_table5"] = {p: overlap(cell["R2_ci_clustered"], a[p]["R2_ci_clustered"])
                                 for p in ("F", "B", "rho", "k", "T")}
            cell["table5_R2"] = {p: a[p]["R2"] for p in ("F", "B", "rho", "k", "T")}
            crec["perW"][str(W)] = cell
        iso["classes"][c] = crec
        rec = spec_curve(x, d, labels, G)
        for s in C.SPEC_IDS:
            raw_cols = list(C.spec_columns(s, d, raw=True).T)
            _, cond_ctrl = vif_and_kappa(raw_cols)
            _, cond_all = vif_and_kappa(raw_cols + [x])
            rec["specs"][s]["condition_number_controls"] = cond_ctrl
            rec["specs"][s]["condition_number_with_kappa"] = cond_all
        vifs, cond = vif_and_kappa([d["k"], d["k2"], d["B"], x])
        rec["S1_table_A1_analogue"] = {"vif": dict(zip(["k", "k2", "B", "kappa"], vifs)),
                                       "condition_number": cond}
        class_labels = {w: rec["summary"][w]["label"] for w in rec["summary"]}
        for W, sm in rec["summary"].items():
            sm["outcome"] = outcome(sm["label"], list(sm["statuses"].values()), class_labels)
        rec.update(n=len(x), n_design_points=G, design_key=C.CLUSTER_KEY[c])
        curve["classes"][c] = rec
        print(f"[{O.SLUG[c]:3s}] tol(kappa) S1..S9 = " +
              " ".join(f"{rec['specs'][s]['tolerance']:.3f}" for s in C.SPEC_IDS), flush=True)
        for W in C.W_LIST:
            sm = rec["summary"][str(W)]
            print(f"      W={W:g}: {sm['label']} {C.label_counts_str(sm['counts'])} "
                  f"[{sm['r_min']:+.3f}, {sm['r_max']:+.3f}] -> {sm['outcome']}", flush=True)
    curve["outcomes"] = {O.SLUG[c]: {w: curve["classes"][c]["summary"][w]["outcome"]
                                     for w in curve["classes"][c]["summary"]}
                         for c in O.CLASSES}
    O.write_json("kappa_correlations.json", corr)
    O.write_json("isolated_kappa.json", iso)
    O.write_json("spec_curve_kappa.json", curve)

    # ---- (d) SBM sensitivity and generator parameters
    c = "SBM"
    d = data[c]
    x = kappa[c]
    labels, G = C.clusters_of(c, d["k"])
    extras = {"T": d["T"], "Q": mod["Q"]}
    sens = {**base, "item": "(d) SBM sensitivity", "modularity_source": O.MOD_REL,
            "modularity_sha256": mod_sha, "variants": {}}
    base_sum = curve["classes"][c]["summary"]
    for v, cols in VARIANTS.items():
        rec = spec_curve(x, d, labels, G, extra=[extras[q] for q in cols])
        for W, sm in rec["summary"].items():
            sm["outcome_if_base_robust"] = (outcome_sbm(sm["label"], base_sum[W]["label"])
                                            if base_sum[W]["label"] in ROBUST else None)
        rec["controls_added"] = list(cols)
        sens["variants"][v] = rec
        print(f"[SBM {v}] tol S1..S9 = " + " ".join(f"{rec['specs'][s]['tolerance']:.3f}"
                                                   for s in C.SPEC_IDS), flush=True)
        for W in C.W_LIST:
            sm = rec["summary"][str(W)]
            print(f"      W={W:g}: {sm['label']} {C.label_counts_str(sm['counts'])} "
                  f"[{sm['r_min']:+.3f}, {sm['r_max']:+.3f}] -> {sm['outcome_if_base_robust']}",
                  flush=True)
    P = np.column_stack([mod["p_in"], mod["p_out"]])
    logratio = np.log(mod["p_in"] / mod["p_out"])
    Z1 = C.spec_columns("S1", d)

    def stat_res(idx):
        e = C.resid(x[idx], C.design(Z1[idx]))
        return C.r2_on(e, logratio[idx])

    sens["generator_parameters"] = {
        "kappa_on_p_in_p_out": stat_cell(lambda idx: C.r2_on(x[idx], P[idx]), C.NG, labels, G),
        "S1_residual_on_log_ratio": stat_cell(stat_res, C.NG, labels, G)}
    O.write_json("sbm_sensitivity_kappa.json", sens)

    # ---- (e) Delta, descriptive
    ref = O.read_json("reference_checks.json")
    dd = {**base, "item": "(e) Delta = <kappa> - (2/<k> - 1), descriptive only (P3)",
          "classes": {}}
    for c in O.CLASSES:
        pg = ref["V5"]["per_graph"][O.SLUG[c]]
        delta = np.asarray(pg["delta"])
        own = kappa[c] - (2.0 / data[c]["k"] - 1.0)
        labels, G = C.clusters_of(c, data[c]["k"])
        dd["classes"][O.SLUG[c]] = {
            "delta_min": float(delta.min()), "delta_mean": float(delta.mean()),
            "delta_sd": float(delta.std()), "delta_max": float(delta.max()),
            "frac_edges_on_short_cycles_mean": float(np.mean(pg["frac_short"])),
            "edges_outside_short_cycles": int(np.sum(pg["tree_edges"])),
            "max_dev_vs_archived_k": float(np.max(np.abs(delta - own))),
            "r_delta_T": corr_cell(delta, data[c]["T"], labels, G)}
    O.write_json("delta_descriptive.json", dd)

    t1 = time.time()
    rr = O.run_record(
        "code/orc_analysis.py", t_start, t0, t1, "success", 0,
        {"W_list": C.W_LIST, "B_bootstrap": C.B_BOOT, "specs": C.SPEC_IDS,
         "variants": list(VARIANTS)},
        {"iid": C.SEED_IID, "clustered": C.SEED_CLU},
        {"data_files": [O.SRC_REL, O.MOD_REL, O.COMMON_REL, "results/kappa_*.jsonl",
                        "results/reference_checks.json"]},
        {"result_files": ["results/positive_control.json", "results/kappa_per_graph.json",
                          "results/kappa_correlations.json", "results/isolated_kappa.json",
                          "results/spec_curve_kappa.json", "results/sbm_sensitivity_kappa.json",
                          "results/delta_descriptive.json"]})
    O.write_json("run_record_orc_analysis.json", rr)
    print(f"done ({t1 - t0:.1f} s)")


if __name__ == "__main__":
    main()
