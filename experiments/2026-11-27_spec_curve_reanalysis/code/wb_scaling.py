#!/usr/bin/env python3
"""Item (3) of plan.md: does <IPR> depend on W and B only through W/B? Card R2-3.

Per class, 360 rows (120 graphs x 3 W), y = log<IPR>.
  free        y = c + a log W + b log B
  restricted  y = c' + a' log(W/B)            (W/B exact  <=>  b = -a)
Reported: a, b, c, a', a+b, -b/a, R^2 free, R^2 restricted, Delta R^2, and the
within-W R^2 of each model (critique C1, approved 2026-11-27):

  R^2_within = 1 - sum (y - ybar_W - beta (log B - mean log B))^2 / sum (y - ybar_W)^2

with beta = b (free) or beta = -a' (restricted). The panel is balanced, so log W and
log B are orthogonal after centring: a comes from the per-W means, b from the
across-graph spread, and the restriction costs fit only in the across-graph
direction. Pooled R^2 divides that cost by a variance dominated by the W effect; the
within-W R^2 does not.

Bootstrap units are graphs (iid) or design points (clustered), each carrying its three
W rows, with the source campaign's seeds. Formal criterion: W/B exact iff the clustered
interval of a+b contains zero. No analytic F-test (rows are not independent) and no
practical threshold on Delta R^2 or on the within-W R^2.

Run:  ../../../.venv/bin/python wb_scaling.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

LOGW = np.log(np.asarray(C.W_LIST))
QUANTITIES = ["a", "b", "c", "a_restricted", "a_plus_b", "ratio_minus_b_over_a",
              "R2_free", "R2_restricted", "dR2", "R2_within_free",
              "R2_within_restricted"]


def _r2(y, yhat):
    e = y - yhat
    yc = y - y.mean()
    return 1.0 - float(e @ e) / float(yc @ yc)


def wb_stats(Y, lb):
    """Y: (m, 3) log<IPR>, graph-major; lb: (m,) log B. Returns QUANTITIES in order."""
    m, nw = Y.shape
    y = Y.ravel()
    lw = np.tile(LOGW, m)
    lbr = np.repeat(lb, nw)
    Xf = np.column_stack([np.ones(m * nw), lw, lbr])
    (c, a, b), *_ = np.linalg.lstsq(Xf, y, rcond=None)
    r2f = _r2(y, Xf @ np.array([c, a, b]))
    Xr = np.column_stack([np.ones(m * nw), lw - lbr])
    (cr, ar), *_ = np.linalg.lstsq(Xr, y, rcond=None)
    r2r = _r2(y, Xr @ np.array([cr, ar]))
    yw = (Y - Y.mean(axis=0)).ravel()                 # deviations from per-W means
    lbc = np.repeat(lb - lb.mean(), nw)
    ssw = float(yw @ yw)
    ef, er = yw - b * lbc, yw - (-ar) * lbc
    r2wf = 1.0 - float(ef @ ef) / ssw
    r2wr = 1.0 - float(er @ er) / ssw
    return np.array([a, b, c, ar, a + b, -b / a, r2f, r2r, r2f - r2r, r2wf, r2wr])


def main():
    t_start, t0 = C.now_iso(), time.time()
    data, sha, _ = C.load_source()
    out = {"experiment_id": C.EXPERIMENT_ID, "item": "(3) W/B test",
           "addresses": ["R2-3"], "source": C.SRC_REL, "source_sha256": sha,
           "W_list": C.W_LIST, "B_bootstrap": C.B_BOOT,
           "seeds": {"iid": C.SEED_IID, "clustered": C.SEED_CLU},
           "criterion": "W/B exact iff the clustered 95% interval of a+b contains zero",
           "quantities": QUANTITIES, "classes": {}}
    for c in C.CLASSES:
        d = data[c]
        labels, G = C.clusters_of(c, d["k"])
        Y = np.column_stack([np.log(d["ipr"][W]) for W in C.W_LIST])
        lb = np.log(d["B"])
        point = wb_stats(Y, lb)

        def stat(idx):
            return wb_stats(Y[idx], lb[idx])

        def degenerate(idx):
            return np.ptp(lb[idx]) == 0

        lo_i, hi_i, nv_i = C.boot_ci(stat, C.NG, labels, G, False,
                                     np.random.default_rng(C.SEED_IID), degenerate)
        lo_c, hi_c, nv_c = C.boot_ci(stat, C.NG, labels, G, True,
                                     np.random.default_rng(C.SEED_CLU), degenerate)
        lw_rows = np.tile(LOGW, C.NG)
        lb_rows = np.repeat(lb, len(C.W_LIST))
        rec = {"n_rows": int(Y.size), "n_graphs": C.NG, "n_design_points": G,
               "design_key": C.CLUSTER_KEY[c],
               "point": dict(zip(QUANTITIES, map(float, point))),
               "ci_iid": {q: [float(lo_i[j]), float(hi_i[j])]
                          for j, q in enumerate(QUANTITIES)},
               "ci_clustered": {q: [float(lo_c[j]), float(hi_c[j])]
                                for j, q in enumerate(QUANTITIES)},
               "n_valid_iid": nv_i, "n_valid_clustered": nv_c,
               "var_logW": float(np.var(lw_rows)), "var_logB": float(np.var(lb_rows)),
               "corr_logW_logB": C.pearson(lw_rows, lb_rows)}
        apb = rec["ci_clustered"]["a_plus_b"]
        rec["wb_exact"] = bool(apb[0] <= 0.0 <= apb[1])
        out["classes"][c] = rec
        p = rec["point"]
        print(f"[{C.SLUG[c][0]:7s}] a={p['a']:+.3f} b={p['b']:+.3f} -b/a="
              f"{p['ratio_minus_b_over_a']:.2f}  R2 free={p['R2_free']:.3f} "
              f"restr={p['R2_restricted']:.3f}  within free={p['R2_within_free']:.3f} "
              f"restr={p['R2_within_restricted']:.3f}  a+b CI=[{apb[0]:+.3f},"
              f"{apb[1]:+.3f}] exact={rec['wb_exact']}", flush=True)
    t1 = time.time()
    out["run_record"] = C.run_record(
        run_id=None, script="code/wb_scaling.py", t_start_iso=t_start, t0=t0, t1=t1,
        status="success", exit_code=0,
        parameters={"W_list": C.W_LIST, "B_bootstrap": C.B_BOOT, "model": "log-log"},
        seeds={"iid": C.SEED_IID, "clustered": C.SEED_CLU},
        outputs={"result_files": ["results/wb_scaling.json"]})
    C.write_json("wb_scaling.json", out)
    print(f"wrote results/wb_scaling.json ({t1 - t0:.1f} s)")


if __name__ == "__main__":
    main()
