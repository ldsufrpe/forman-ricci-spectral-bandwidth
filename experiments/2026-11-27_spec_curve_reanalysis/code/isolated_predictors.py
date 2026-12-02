#!/usr/bin/env python3
"""Item (2) of plan.md: isolated predictors of <IPR>. Card R4-3.

R^2 of <IPR> on one predictor with intercept (= r^2) and the signed r, for the
predictors <F>, B, <k2>/<k>, <k> and T, per class and W, with iid and clustered
percentile intervals (2000 resamples, the source campaign's seeds). Plus r(<F>, B) per
class with its intervals.

Deliberately NOT computed (plan.md, Method 2):
  * the increment of <F> over B (Delta R^2): not identified, the tolerance of <F>
    against B is of order 1e-4 where |r(F, B)| ~ 0.9999;
  * the paired difference R^2(<F>) - R^2(B) (author decision, 2026-11-27).

Run:  ../../../.venv/bin/python isolated_predictors.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

PREDICTORS = ["F", "B", "rho", "k", "T"]
PRED_LABEL = {"F": "<F>", "B": "B", "rho": "<k2>/<k>", "k": "<k>", "T": "T"}


def predictor_arrays(d):
    return {"F": d["F"], "B": d["B"], "rho": d["k2"] / d["k"], "k": d["k"], "T": d["T"]}


def corr_cell(x, y, labels, G):
    """r(x, y) and R^2 = r^2 with both bootstrap intervals (same index streams)."""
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


def main():
    t_start, t0 = C.now_iso(), time.time()
    data, sha, raw = C.load_source()
    out = {"experiment_id": C.EXPERIMENT_ID, "item": "(2) isolated predictors",
           "addresses": ["R4-3"], "source": C.SRC_REL, "source_sha256": sha,
           "predictors": PRED_LABEL, "W_list": C.W_LIST, "B_bootstrap": C.B_BOOT,
           "seeds": {"iid": C.SEED_IID, "clustered": C.SEED_CLU},
           "not_computed": ["Delta R^2 of <F> over B (not identified)",
                            "paired difference R^2(<F>) - R^2(B) (author, 2026-11-27)"],
           "classes": {}}
    for c in C.CLASSES:
        d = data[c]
        labels, G = C.clusters_of(c, d["k"])
        P = predictor_arrays(d)
        crec = {"n": C.NG, "n_design_points": G, "design_key": C.CLUSTER_KEY[c],
                "F_vs_B": corr_cell(d["F"], d["B"], labels, G), "perW": {}}
        crec["F_vs_B"]["archived_corr_F_B"] = raw["classes"][c]["corr_F_B"]
        for W in C.W_LIST:
            y = d["ipr"][W]
            crec["perW"][str(W)] = {p: corr_cell(P[p], y, labels, G) for p in PREDICTORS}
            print(f"[{C.SLUG[c][0]:7s}] W={W:g}  " + "  ".join(
                f"{p}={crec['perW'][str(W)][p]['R2']:.3f}" for p in PREDICTORS),
                flush=True)
        print(f"[{C.SLUG[c][0]:7s}] r(F,B)={crec['F_vs_B']['r']:+.5f}", flush=True)
        out["classes"][c] = crec
    t1 = time.time()
    out["run_record"] = C.run_record(
        run_id=None, script="code/isolated_predictors.py", t_start_iso=t_start,
        t0=t0, t1=t1, status="success", exit_code=0,
        parameters={"predictors": PREDICTORS, "W_list": C.W_LIST,
                    "B_bootstrap": C.B_BOOT},
        seeds={"iid": C.SEED_IID, "clustered": C.SEED_CLU},
        outputs={"result_files": ["results/isolated_predictors.json"]})
    C.write_json("isolated_predictors.json", out)
    print(f"wrote results/isolated_predictors.json ({t1 - t0:.1f} s)")


if __name__ == "__main__":
    main()
