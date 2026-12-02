#!/usr/bin/env python3
"""Item (1) of plan.md: specification curve of r(T, <IPR> | controls). Cards R2-4, R4-6.

For each class (5), specification (S1-S9, fixed in plan.md before running) and W (3):
partial r, analytic t and p (df = n - q - 2), iid and clustered percentile intervals
(2000 resamples, seeds of the source campaign, identical for every specification), and
the tolerance 1 - R^2(T | spec). Then the summary rule of plan.md per (class, W).

No specification is principal (author decision D2). S1 is the published form and is
labelled so for provenance only.

Run:  ../../../.venv/bin/python spec_curve.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def main():
    t_start, t0 = C.now_iso(), time.time()
    data, sha, _ = C.load_source()
    out = {"experiment_id": C.EXPERIMENT_ID, "item": "(1) specification curve",
           "addresses": ["R2-4", "R4-6"], "source": C.SRC_REL, "source_sha256": sha,
           "N": C.N, "n_graphs": C.NG, "W_list": C.W_LIST, "B_bootstrap": C.B_BOOT,
           "seeds": {"iid": C.SEED_IID, "clustered": C.SEED_CLU},
           "tolerance_threshold": C.TOL_MIN, "spec_labels": C.SPEC_LABEL,
           "summary_rule": "per spec: supports +/- if tolerance >= 0.1 and the clustered "
                           "interval excludes zero on that side; null if tolerance >= 0.1 "
                           "and the interval contains zero; unidentified if tolerance < 0.1. "
                           "Per (class, W): robust_positive/negative if all nine support "
                           "the same sign; null_in_all; unidentified_in_all; otherwise "
                           "specification_dependent.",
           "classes": {}}
    for c in C.CLASSES:
        d = data[c]
        T = d["T"]
        labels, G = C.clusters_of(c, d["k"])
        crec = {"n": len(T), "n_design_points": G, "design_key": C.CLUSTER_KEY[c],
                "specs": {}, "summary": {}}
        for s in C.SPEC_IDS:
            Z = C.spec_columns(s, d)
            tol = C.tolerance(T, Z)
            srec = {"controls": C.SPEC_LABEL[s], "q": Z.shape[1], "tolerance_T": tol,
                    "perW": {}}
            for W in C.W_LIST:
                srec["perW"][str(W)] = C.partial_cell(T, d["ipr"][W], Z, labels, G, tol)
            crec["specs"][s] = srec
            print(f"[{C.SLUG[c][0]:7s}] {s} tol={tol:.4f}  " + "  ".join(
                f"W={W:g}: r={srec['perW'][str(W)]['r']:+.3f} "
                f"[{srec['perW'][str(W)]['ci_clustered'][0]:+.3f},"
                f"{srec['perW'][str(W)]['ci_clustered'][1]:+.3f}]"
                for W in C.W_LIST), flush=True)
        for W in C.W_LIST:
            statuses = [crec["specs"][s]["perW"][str(W)]["status"] for s in C.SPEC_IDS]
            rs = [crec["specs"][s]["perW"][str(W)]["r"] for s in C.SPEC_IDS]
            label, counts, rmin, rmax = C.classify(statuses, rs)
            crec["summary"][str(W)] = {"label": label, "counts": counts,
                                       "r_min": rmin, "r_max": rmax,
                                       "statuses": dict(zip(C.SPEC_IDS, statuses))}
            print(f"[{C.SLUG[c][0]:7s}] W={W:g}: {label}  "
                  f"[{rmin:+.3f}, {rmax:+.3f}]  {C.label_counts_str(counts)}", flush=True)
        out["classes"][c] = crec
    t1 = time.time()
    out["run_record"] = C.run_record(
        run_id=None, script="code/spec_curve.py", t_start_iso=t_start, t0=t0, t1=t1,
        status="success", exit_code=0,
        parameters={"specs": C.SPEC_IDS, "W_list": C.W_LIST, "B_bootstrap": C.B_BOOT},
        seeds={"iid": C.SEED_IID, "clustered": C.SEED_CLU},
        outputs={"result_files": ["results/spec_curve.json"]})
    C.write_json("spec_curve.json", out)
    print(f"wrote results/spec_curve.json ({t1 - t0:.1f} s)")


if __name__ == "__main__":
    main()
