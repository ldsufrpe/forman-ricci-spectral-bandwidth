#!/usr/bin/env python3
"""Smoke test (Stage 2) and the collection of every verification (V0 to V9, V-det).

  ../../../.venv/bin/python verify.py --smoke
      Fresh results/smoke/: graph 0 of each class regenerated and gated (V1), V2 on
      those four graphs, V-lib and V3 (library self-test), WS graph 0 through the
      library, V4 on 20 of its edges and V5 on all of them; then the COST PROBE:
      graph 0 of SBM, BA and ER timed in the library and extrapolated to 120 graphs per
      class. Writes results/verification_smoke.json with its own run record. The
      pre-approved Stage 3 proceeds only if every check passes and the extrapolated
      total is at most 8 h (author, 2026-11-30).

  ../../../.venv/bin/python verify.py
      V0 (inputs), then collects V1 (regen_check.json), V2 (v2_roundtrip.json), V-lib
      and V3 (orc_selftest.json), V4 to V6 (reference_checks.json), V-det (vdet.json),
      V7 (positive_control.json), and runs V8 (bootstrap health) and V9 (aggregate.csv
      round trip). Writes results/verification.json. Every entry carries the number of
      items examined, not only the verdict.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_orc as O  # noqa: E402

CODE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(O.PROJECT, ".venv", "bin", "python")
PY_ORC = os.path.join(O.HERE, "env", ".venv-orc", "bin", "python")
COST_LIMIT_H = 8.0


def sh(args, log):
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.run(args, cwd=CODE, stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


def smoke():
    t_start, t0 = O.now_iso(), time.time()
    sd = os.path.join(O.RES, "smoke")
    if os.path.isdir(sd):
        shutil.rmtree(sd)
    os.makedirs(sd)
    steps = []

    def step(name, args, log):
        ts = time.time()
        rc = sh(args, os.path.join(sd, log))
        steps.append({"step": name, "exit_code": rc, "wallclock_s": round(time.time() - ts, 2),
                      "log": f"results/smoke/{log}"})
        return rc

    smk = ["--root", sd, "--outdir", sd]
    step("V1 regeneration and gate, graph 0 of each class",
         [PY, "regen_graphs.py", "--smoke"], "run_regen_smoke.log")
    step("V-lib and V3", [PY_ORC, "orc_compute.py", "--selftest"] + smk,
         "run_selftest_smoke.log")
    step("V2 round trip, smoke graphs", [PY_ORC, "orc_compute.py", "--roundtrip"] + smk,
         "run_roundtrip_smoke.log")
    step("kappa, WS graph 0", [PY_ORC, "orc_compute.py", "--run", "WS"] + smk,
         "run_orc_WS_smoke.log")
    for s in ("SBM", "BA", "ER"):
        step(f"cost probe, {s} graph 0", [PY_ORC, "orc_compute.py", "--run", s] + smk,
             f"run_orc_{s}_probe.log")
    step("V4 (20 edges of WS graph 0) and V5 (all edges of the four graphs)",
         [PY, "orc_reference.py", "--smoke"], "run_reference_smoke.log")

    regen = O.read_json(os.path.join(sd, "regen_check.json"))
    selft = O.read_json(os.path.join(sd, "orc_selftest.json"))
    v2 = O.read_json(os.path.join(sd, "v2_roundtrip.json"))
    ref = O.read_json(os.path.join(sd, "reference_smoke.json"))
    probe = {}
    for c in O.CLASSES:
        s = O.SLUG[c]
        rows = O.read_jsonl(os.path.join(sd, f"kappa_{s}.jsonl"))
        t = rows[0]["wallclock_s"]
        probe[s] = {"graph0_wallclock_s": t, "graph0_edges": rows[0]["E"],
                    "graph0_kappa_mean": rows[0]["kappa_mean"],
                    "extrapolated_120_graphs_h": t * O.NG / 3600.0}
    total_h = sum(p["extrapolated_120_graphs_h"] for p in probe.values())
    checks = {
        "V1": {"passed": regen["all_reproduce"], "items_examined": regen["items_examined_total"]},
        "V2": {"passed": v2["passed"], "items_examined": v2["items_examined"]},
        "V-lib": {"passed": selft["V-lib"]["passed"],
                  "items_examined": selft["V-lib"]["items_examined"]},
        "V3": {"passed": selft["V3"]["passed"], "items_examined": selft["V3"]["items_examined"],
               "max_abs_dev": selft["V3"]["max_abs_dev"]},
        "V4": {"passed": ref["V4"]["passed"], "items_examined": ref["V4"]["items_examined"],
               "max_abs_dev": ref["V4"]["max_abs_dev"]},
        "V5": {"passed": ref["V5"]["passed"], "items_examined": ref["V5"]["items_examined"],
               "edges_outside_short_cycles": ref["V5"]["edges_outside_short_cycles"],
               "max_abs_dev_outside": ref["V5"]["max_abs_dev_outside"],
               "min_margin_all_edges": ref["V5"]["min_margin_all_edges"]},
        "all_steps_exit_0": all(s["exit_code"] == 0 for s in steps),
    }
    passed = all(v["passed"] for k, v in checks.items() if isinstance(v, dict)) \
        and checks["all_steps_exit_0"]
    out = {"experiment_id": O.EXPERIMENT_ID, "stage": "2 (smoke test and cost probe)",
           "steps": steps, "checks": checks, "cost_probe": probe,
           "cost_extrapolated_total_h": total_h, "cost_limit_h": COST_LIMIT_H,
           "smoke_passed": bool(passed),
           "stage3_preapproved_conditions_met": bool(passed and total_h <= COST_LIMIT_H)}
    t1 = time.time()
    out["run_record"] = O.run_record(
        "code/verify.py --smoke", t_start, t0, t1, "success" if passed else "failure",
        0 if passed else 3,
        {"N": O.N, "graphs": "graph 0 of ER, BA, SBM, WS", "alpha": O.ALPHA, "method": "OTD"},
        {"graph_base_seed": 20260620, "sample": O.SAMPLE_SEED},
        {"data_files": [O.SRC_REL, O.MOD_REL]},
        {"result_files": ["results/verification_smoke.json", "results/smoke/"]},
        notes=f"cost probe extrapolates to {total_h:.3f} h for 480 graphs (limit 8 h)")
    O.write_json("verification_smoke.json", out)
    print(json.dumps(checks, indent=1))
    print(f"cost probe: " + "  ".join(f"{k} {v['graph0_wallclock_s']:.2f} s/graph" for k, v in
                                      probe.items()) + f"  -> {total_h:.3f} h total")
    print(f"smoke_passed={passed}  stage3_conditions_met={out['stage3_preapproved_conditions_met']}")
    sys.exit(0 if out["stage3_preapproved_conditions_met"] else 3)


# ---------------------------------------------------------------- full collection
def walk_valid(obj, path="", out=None):
    if out is None:
        out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.startswith("n_valid") and isinstance(v, int):
                out.append((f"{path}/{k}", v))
            else:
                walk_valid(v, f"{path}/{k}", out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            walk_valid(v, f"{path}[{i}]", out)
    return out


def v0():
    rep = {"bandwidth_seeded.json": O.sha256_file(O.SRC) == O.SRC_SHA,
           "modularity_sbm.json": O.sha256_file(O.MOD_SRC) == O.MOD_SHA,
           "common.py": O.sha256_file(O.COMMON_PY) == O.COMMON_SHA}
    arch, _ = O.load_archive()
    import numpy as np
    finite = all(np.all(np.isfinite(arch[c][q])) and len(arch[c][q]) == O.NG
                 for c in O.CLASSES for q in arch[c])
    rep["four classes, 120 finite values per quantity"] = bool(finite)
    return {"passed": all(rep.values()), "items_examined": len(rep), "checks": rep}


def full():
    t_start, t0 = O.now_iso(), time.time()
    out = {"experiment_id": O.EXPERIMENT_ID, "checks": {}}
    ch = out["checks"]
    ch["V0"] = v0()
    regen = O.read_json("regen_check.json")
    ch["V1"] = {"passed": regen["all_reproduce"], "items_examined": regen["items_examined_total"],
                "per_class": {k: {q: r.get(q) for q in ("n_regenerated", "max_rel_dev_F",
                                                       "max_rel_dev_k", "max_rel_dev_k2",
                                                       "max_rel_dev_T", "max_abs_dev_B",
                                                       "max_rel_dev_Q", "reproduces")}
                              for k, r in regen["classes"].items()}}
    v2 = O.read_json("v2_roundtrip.json")
    ch["V2"] = {"passed": v2["passed"], "items_examined": v2["items_examined"]}
    st = O.read_json("orc_selftest.json")
    ch["V-lib"] = {"passed": st["V-lib"]["passed"], "items_examined": st["V-lib"]["items_examined"],
                   "versions": st["V-lib"]["versions"]}
    ch["V3"] = {k: st["V3"][k] for k in ("passed", "items_examined", "graphs", "max_abs_dev")}
    ref = O.read_json("reference_checks.json")
    ch["V4"] = {k: ref["V4"][k] for k in ("passed", "items_examined", "max_abs_dev")}
    ch["V5"] = {k: ref["V5"][k] for k in ("passed", "items_examined",
                                          "edges_outside_short_cycles", "max_abs_dev_outside",
                                          "min_margin_all_edges", "max_delta_identity_check")}
    ch["V6"] = {"passed": ref["V6"]["passed"],
                "ratio": {k: ref["V6"]["ratio"][k] for k in ("passed", "items_examined",
                                                             "max_abs_dev")},
                "lp_alpha075": {k: ref["V6"]["lp_alpha075"][k] for k in ("passed",
                                                                         "items_examined",
                                                                         "max_abs_dev")}}
    ch["arbitration"] = ref["arbitration"]
    vd = O.read_json("vdet.json")
    ch["V-det"] = {k: vd[k] for k in ("passed", "items_examined", "edges_compared")}
    pc = O.read_json("positive_control.json")
    ch["V7"] = {k: pc[k] for k in ("passed", "items_examined", "max_abs_dev")}
    # V8 bootstrap health
    counters = []
    for name in ("kappa_correlations.json", "isolated_kappa.json", "spec_curve_kappa.json",
                 "sbm_sensitivity_kappa.json", "delta_descriptive.json"):
        counters += [(f"{name}{p}", v) for p, v in walk_valid(O.read_json(name))]
    low = [(p, v) for p, v in counters if v < 1900]
    ch["V8"] = {"passed": True, "items_examined": len(counters),
                "min_valid": min(v for _, v in counters), "flagged_below_1900": low,
                "note": "flags are reported in the README, not failures"}
    # V9 aggregate round trip
    import build_aggregate as BA
    rows = BA.build_rows()
    with open(os.path.join(O.RES, "aggregate.csv"), newline="", encoding="utf-8") as f:
        back = list(csv.DictReader(f))
    same = len(rows) == len(back)
    nmis = 0
    for r, b in zip(rows, back):
        for k in BA.COLUMNS:
            if BA.fmt(r.get(k, "")) != b[k]:
                nmis += 1
    blocks = {}
    for b in back:
        blocks[b["block"]] = blocks.get(b["block"], 0) + 1
    expected = BA.EXPECTED_ROWS
    ch["V9"] = {"passed": bool(same and nmis == 0 and blocks == expected),
                "items_examined": len(back) * len(BA.COLUMNS), "rows": len(back),
                "mismatched_fields": nmis, "rows_per_block": blocks,
                "expected_rows_per_block": expected}
    out["all_passed"] = all(v["passed"] for k, v in ch.items() if isinstance(v, dict)
                            and "passed" in v)
    t1 = time.time()
    out["run_record"] = O.run_record(
        "code/verify.py", t_start, t0, t1, "success", 0, {}, {},
        {"data_files": ["results/*.json", "results/aggregate.csv"]},
        {"result_files": ["results/verification.json"]})
    O.write_json("verification.json", out)
    for k, v in ch.items():
        if isinstance(v, dict) and "passed" in v:
            print(f"{k:6s} passed={v['passed']}  items={v.get('items_examined')}")
    print(f"all_passed={out['all_passed']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    smoke() if a.smoke else full()
