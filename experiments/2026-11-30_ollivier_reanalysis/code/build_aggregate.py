#!/usr/bin/env python3
"""Build results/aggregate.csv and results/viz_schema.json. Card R3-1.

One row per ESTIMATE (long format), in the project's 22-column schema plus the
columns this campaign needs: spec_id, controls, variant, predictor, summary_label,
label_counts, n_valid_resamples (plan.md, Outputs) and outcome (the code O1..O6d of the
table fixed in plan.md; an additive column, recorded as a deviation in the README).
An estimate with two intervals appears twice, once per ci_method (iid_bootstrap,
cluster_bootstrap_design), as in the 2026-11-27 campaign.

Regenerate, never hand-edit:  ../../../.venv/bin/python build_aggregate.py
verify.py (V9) imports build_rows() and compares it with the CSV read back.
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_orc as O  # noqa: E402

COLUMNS = [
    "block", "addresses", "campaign", "graph_class", "graph_class_label",
    "N", "W", "n_graphs", "n_design_points", "design_key", "draw_index",
    "quantity", "estimate", "sd", "ci_low", "ci_high", "ci_method",
    "n_eff", "ci_inflation", "t_stat", "p_value", "source_file",
    "spec_id", "controls", "variant", "predictor", "summary_label", "label_counts",
    "n_valid_resamples", "outcome",
]
CAMPAIGN = "bandwidth_seeded"
METHODS = (("ci_iid", "n_valid_iid", "iid_bootstrap"),
           ("ci_clustered", "n_valid_clustered", "cluster_bootstrap_design"))
SPEC_LABEL = {
    "S1": "{<k>, <k2>, B} (published)", "S2": "{<k>, <k>^2, B}", "S3": "{<k2>/<k>}",
    "S4": "{<k2>/<k>, B}", "S5": "{<k>, <k2>/<k>, B}", "S6": "{B, B^2}",
    "S7": "{<k2>/<k>, (<k2>/<k>)^2, B}", "S8": "{B, B^2, B^3}", "S9": "{1/B^2}"}
X_LABEL = {"F": "<F>", "B": "B", "k": "<k>", "k2": "<k2>", "rho": "<k2>/<k>", "T": "T",
           "Q": "Q"}
VARIANT_CONTROLS = {"PlusT": "+ T", "PlusQ": "+ Q", "PlusTQ": "+ T + Q"}
EXPECTED_ROWS = {"regen_gate": 25, "kappa_summary": 28, "kappa_corr": 50,
                 "isolated_kappa": 48, "spec_curve_kappa": 252,
                 "spec_curve_kappa_summary": 24, "kappa_identification": 128,
                 "sbm_sensitivity": 189, "sbm_sensitivity_summary": 18,
                 "sbm_generator_kappa": 4, "delta_descriptive": 32, "reference_checks": 10}


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    return str(v)


def _base(block, cls_full, source, **kw):
    row = {c: None for c in COLUMNS}
    row.update({"block": block, "addresses": "R3-1", "campaign": CAMPAIGN, "N": O.N,
                "n_graphs": O.NG, "source_file": source})
    if cls_full is not None:
        row.update(graph_class=O.SLUG[cls_full], graph_class_label=O.LABEL[cls_full])
    row.update({k: v for k, v in kw.items() if v is not None})
    return row


def _partial_rows(block, cls, source, cell, **kw):
    out = []
    for ci_key, nv_key, method in METHODS:
        out.append(_base(block, cls, source, quantity="partial_r_kappa_ipr", estimate=cell["r"],
                         ci_low=cell[ci_key][0], ci_high=cell[ci_key][1], ci_method=method,
                         t_stat=cell["t"], p_value=cell["p"], n_valid_resamples=cell[nv_key],
                         summary_label=cell["status"] if method.startswith("cluster") else None,
                         **kw))
    return out


def _corr_rows(block, cls, source, cell, quantities, **kw):
    out = []
    for q in quantities:
        for suffix, nv_key, method in (("ci_iid", "n_valid_iid", "iid_bootstrap"),
                                       ("ci_clustered", "n_valid_clustered",
                                        "cluster_bootstrap_design")):
            out.append(_base(block, cls, source, quantity=q, estimate=cell[q],
                             ci_low=cell[f"{q}_{suffix}"][0], ci_high=cell[f"{q}_{suffix}"][1],
                             ci_method=method, n_valid_resamples=cell[nv_key], **kw))
    return out


def build_rows():
    rows = []
    regen = O.read_json("regen_check.json")
    for slug, r in regen["classes"].items():
        c = O.BY_SLUG[slug]
        qs = ["n_regenerated", "max_rel_dev_F", "max_rel_dev_k", "max_rel_dev_k2",
              "max_rel_dev_T", "max_abs_dev_B"] + (["max_rel_dev_Q"] if slug == "SBM" else [])
        for q in qs:
            rows.append(_base("regen_gate", c, "regen_check.json", quantity=q,
                              estimate=float(r[q]), ci_method="none",
                              summary_label="reproduces" if r["reproduces"]
                              else "does_not_reproduce"))
    kpg = O.read_json("kappa_per_graph.json")
    for slug, r in kpg["classes"].items():
        c = O.BY_SLUG[slug]
        sm = r["summary"]
        for q in ("min", "mean", "max", "lly_min", "lly_mean", "lly_max"):
            rows.append(_base("kappa_summary", c, "kappa_per_graph.json",
                              quantity=("kappa_" + q) if not q.startswith("lly") else q,
                              estimate=sm[q], ci_method="none"))
        rows.append(_base("kappa_summary", c, "kappa_per_graph.json",
                          quantity="wallclock_h", estimate=r["wallclock_s_total"] / 3600.0,
                          ci_method="none"))
    corr = O.read_json("kappa_correlations.json")
    for c, crec in corr["classes"].items():
        kw = dict(n_design_points=crec["n_design_points"], design_key=crec["design_key"])
        for x, cell in crec["cells"].items():
            rows += _corr_rows("kappa_corr", c, "kappa_correlations.json", cell, ["r"],
                               predictor=X_LABEL[x], **kw)
    iso = O.read_json("isolated_kappa.json")
    for c, crec in iso["classes"].items():
        kw = dict(n_design_points=crec["n_design_points"], design_key=crec["design_key"])
        for W, cell in crec["perW"].items():
            rows += _corr_rows("isolated_kappa", c, "isolated_kappa.json", cell, ["R2", "r"],
                               W=W, predictor="<kappa>", **kw)
    curve = O.read_json("spec_curve_kappa.json")
    for c, crec in curve["classes"].items():
        kw = dict(n_design_points=crec["n_design_points"], design_key=crec["design_key"])
        for s, srec in crec["specs"].items():
            rows.append(_base("spec_curve_kappa", c, "spec_curve_kappa.json",
                              quantity="tolerance_kappa", estimate=srec["tolerance"],
                              ci_method="none", spec_id=s, controls=SPEC_LABEL[s], **kw))
            for W, cell in srec["perW"].items():
                rows += _partial_rows("spec_curve_kappa", c, "spec_curve_kappa.json", cell, W=W,
                                      spec_id=s, controls=SPEC_LABEL[s], **kw)
            for q, key in (("vif_kappa", "vif"),
                           ("condition_number_controls", "condition_number_controls"),
                           ("condition_number_with_kappa", "condition_number_with_kappa")):
                rows.append(_base("kappa_identification", c, "spec_curve_kappa.json",
                                  quantity=q, estimate=srec[key], ci_method="none", spec_id=s,
                                  controls=SPEC_LABEL[s], **kw))
        a1 = crec["S1_table_A1_analogue"]
        for v, val in a1["vif"].items():
            rows.append(_base("kappa_identification", c, "spec_curve_kappa.json",
                              quantity=f"vif_{v}_in_S1_plus_kappa", estimate=val,
                              ci_method="none", spec_id="S1", **kw))
        rows.append(_base("kappa_identification", c, "spec_curve_kappa.json",
                          quantity="condition_number_S1_plus_kappa",
                          estimate=a1["condition_number"], ci_method="none", spec_id="S1", **kw))
        for W, sm in crec["summary"].items():
            lc = ";".join(f"{k}={v}" for k, v in sm["counts"].items() if v)
            for q, key in (("r_min_over_specs", "r_min"), ("r_max_over_specs", "r_max")):
                rows.append(_base("spec_curve_kappa_summary", c, "spec_curve_kappa.json",
                                  quantity=q, estimate=sm[key], ci_method="none", W=W,
                                  summary_label=sm["label"], label_counts=lc,
                                  outcome=sm["outcome"], **kw))
    sens = O.read_json("sbm_sensitivity_kappa.json")
    for v, vrec in sens["variants"].items():
        kw = dict(n_design_points=120, design_key="continuous", variant=v)
        for s, srec in vrec["specs"].items():
            ctl = f"{SPEC_LABEL[s]} {VARIANT_CONTROLS[v]}"
            rows.append(_base("sbm_sensitivity", "SBM", "sbm_sensitivity_kappa.json",
                              quantity="tolerance_kappa", estimate=srec["tolerance"],
                              ci_method="none", spec_id=s, controls=ctl, **kw))
            for W, cell in srec["perW"].items():
                rows += _partial_rows("sbm_sensitivity", "SBM", "sbm_sensitivity_kappa.json",
                                      cell, W=W, spec_id=s, controls=ctl, **kw)
        for W, sm in vrec["summary"].items():
            lc = ";".join(f"{k}={val}" for k, val in sm["counts"].items() if val)
            for q, key in (("r_min_over_specs", "r_min"), ("r_max_over_specs", "r_max")):
                rows.append(_base("sbm_sensitivity_summary", "SBM", "sbm_sensitivity_kappa.json",
                                  quantity=q, estimate=sm[key], ci_method="none", W=W,
                                  summary_label=sm["label"], label_counts=lc,
                                  outcome=sm["outcome_if_base_robust"], **kw))
    for q, cell in sens["generator_parameters"].items():
        for ci_key, nv_key, method in METHODS:
            rows.append(_base("sbm_generator_kappa", "SBM", "sbm_sensitivity_kappa.json",
                              quantity=f"R2_{q}", estimate=cell["estimate"],
                              ci_low=cell[ci_key][0], ci_high=cell[ci_key][1],
                              ci_method=method, n_valid_resamples=cell[nv_key],
                              n_design_points=120, design_key="continuous"))
    dd = O.read_json("delta_descriptive.json")
    for slug, r in dd["classes"].items():
        c = O.BY_SLUG[slug]
        for q in ("delta_min", "delta_mean", "delta_sd", "delta_max",
                  "frac_edges_on_short_cycles_mean", "edges_outside_short_cycles"):
            rows.append(_base("delta_descriptive", c, "delta_descriptive.json", quantity=q,
                              estimate=float(r[q]), ci_method="none"))
        rows += _corr_rows("delta_descriptive", c, "delta_descriptive.json", r["r_delta_T"],
                           ["r"], predictor="Delta vs T")
    ref = O.read_json("reference_checks.json")
    st = O.read_json("orc_selftest.json")
    vd = O.read_json("vdet.json")
    checks = [("V3_max_abs_dev", st["V3"]["max_abs_dev"], st["V3"]["items_examined"],
               st["V3"]["passed"]),
              ("V4_max_abs_dev", ref["V4"]["max_abs_dev"], ref["V4"]["items_examined"],
               ref["V4"]["passed"]),
              ("V5_max_abs_dev_outside_short_cycles", ref["V5"]["max_abs_dev_outside"],
               ref["V5"]["edges_outside_short_cycles"], ref["V5"]["passed"]),
              ("V5_min_margin_all_edges", ref["V5"]["min_margin_all_edges"],
               ref["V5"]["items_examined"], ref["V5"]["passed"]),
              ("V6_lly_ratio_max_abs_dev", ref["V6"]["ratio"]["max_abs_dev"],
               ref["V6"]["ratio"]["items_examined"], ref["V6"]["ratio"]["passed"]),
              ("V6_lp_alpha075_max_abs_dev", ref["V6"]["lp_alpha075"]["max_abs_dev"],
               ref["V6"]["lp_alpha075"]["items_examined"], ref["V6"]["lp_alpha075"]["passed"]),
              ("Vdet_graphs_bitwise_equal", float(sum(g["bitwise_equal"] for g in vd["graphs"])),
               vd["items_examined"], vd["passed"]),
              ("Vdet_edges_compared", float(vd["edges_compared"]), vd["items_examined"],
               vd["passed"]),
              ("V-lib_conventions_found", float(sum(c["found"] for c in st["V-lib"]["checks"])),
               st["V-lib"]["items_examined"], st["V-lib"]["passed"]),
              ("V3_graphs", float(st["V3"]["graphs"]), st["V3"]["graphs"], st["V3"]["passed"])]
    for q, val, n, ok in checks:
        rows.append(_base("reference_checks", None, "reference_checks.json", quantity=q,
                          estimate=float(val), n_eff=n, ci_method="none",
                          summary_label="passed" if ok else "failed"))
    return rows


def viz_schema():
    figs = []
    for slug in ("ER", "BA", "SBM", "WS"):
        figs.append({"title": f"Specification curve of r(<kappa>, <IPR> | controls), {slug}",
                     "plot_type": "line", "x_axis": "spec_id", "y_axis": "estimate",
                     "z_axis": None, "series": "W",
                     "filters": {"block": "spec_curve_kappa", "graph_class": slug,
                                 "quantity": "partial_r_kappa_ipr",
                                 "ci_method": "cluster_bootstrap_design"},
                     "log_scale_x": False, "log_scale_y": False})
    figs.append({"title": "Isolated R^2 of <kappa> for <IPR>", "plot_type": "bar",
                 "x_axis": "graph_class", "y_axis": "estimate", "z_axis": None, "series": "W",
                 "filters": {"block": "isolated_kappa", "quantity": "R2",
                             "ci_method": "cluster_bootstrap_design"},
                 "log_scale_x": False, "log_scale_y": False})
    figs.append({"title": "Correlations of <kappa> with structural quantities",
                 "plot_type": "bar", "x_axis": "predictor", "y_axis": "estimate",
                 "z_axis": None, "series": "graph_class",
                 "filters": {"block": "kappa_corr", "ci_method": "cluster_bootstrap_design"},
                 "log_scale_x": False, "log_scale_y": False})
    figs.append({"title": "SBM: r(<kappa>, <IPR> | spec + T, Q) by variant",
                 "plot_type": "line", "x_axis": "spec_id", "y_axis": "estimate",
                 "z_axis": None, "series": "variant",
                 "filters": {"block": "sbm_sensitivity", "quantity": "partial_r_kappa_ipr",
                             "ci_method": "cluster_bootstrap_design"},
                 "log_scale_x": False, "log_scale_y": False})
    return {"figures": figs}


def main():
    import time
    t_start, t0 = O.now_iso(), time.time()
    rows = build_rows()
    path = os.path.join(O.RES, "aggregate.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k)) for k in COLUMNS})
    with open(os.path.join(O.RES, "viz_schema.json"), "w", encoding="utf-8") as f:
        json.dump(viz_schema(), f, indent=2)
    blocks = {}
    for r in rows:
        blocks[r["block"]] = blocks.get(r["block"], 0) + 1
    print(f"wrote results/aggregate.csv ({len(rows)} rows) and results/viz_schema.json")
    print(json.dumps(blocks))
    ok = blocks == EXPECTED_ROWS
    O.write_json("run_record_build_aggregate.json", O.run_record(
        "code/build_aggregate.py", t_start, t0, time.time(), "success" if ok else "failure",
        0 if ok else 3, {"rows": len(rows), "rows_per_block": blocks}, {},
        {"data_files": ["results/*.json"]},
        {"result_files": ["results/aggregate.csv", "results/viz_schema.json"]}))
    if blocks != EXPECTED_ROWS:
        print("ROW COUNTS DIFFER FROM PLAN:", json.dumps(EXPECTED_ROWS))
        sys.exit(3)


if __name__ == "__main__":
    main()
