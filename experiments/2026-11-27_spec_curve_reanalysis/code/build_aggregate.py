#!/usr/bin/env python3
"""Build results/aggregate.csv and results/viz_schema.json for this campaign.

One row per ESTIMATE (tidy/long), in the project's 22-column schema
(design_bootstrap_ci/code/build_aggregate.py, triangle_tolerance) plus six columns this
campaign needs: spec_id, controls, predictor, summary_label, label_counts,
n_valid_resamples. An estimate with two intervals appears twice, once per ci_method
(iid_bootstrap, cluster_bootstrap_design), as in the source campaign.

Blocks and the card each answers:
  spec_curve           R2-4;R4-6  partial r(T,<IPR>|spec) per class, spec, W; tolerance_T
  spec_curve_summary   R2-4;R4-6  label and [r_min, r_max] over the nine specs
  isolated_predictor   R4-3       R2 and r of <IPR> on one predictor
  F_vs_B               R4-3       r(<F>, B) per class
  wb_scaling           R2-3       free vs restricted (W/B) log-log fits
  sbm_regen_check      R4-5       reproduction gate of the SBM graphs
  modularity           R4-5       Q, r(T,Q), both directions over the nine specs,
                                  generator parameters (absent if the gate failed)

Regenerate, never hand-edit:  ../../../.venv/bin/python build_aggregate.py
verify.py (V8) imports build_rows() and compares it with the CSV read back.
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

COLUMNS = [
    "block", "addresses", "campaign", "graph_class", "graph_class_label",
    "N", "W", "n_graphs", "n_design_points", "design_key", "draw_index",
    "quantity", "estimate", "sd", "ci_low", "ci_high", "ci_method",
    "n_eff", "ci_inflation", "t_stat", "p_value", "source_file",
    "spec_id", "controls", "predictor", "summary_label", "label_counts",
    "n_valid_resamples",
]
CAMPAIGN = "bandwidth_seeded"
METHODS = (("ci_iid", "n_valid_iid", "iid_bootstrap"),
           ("ci_clustered", "n_valid_clustered", "cluster_bootstrap_design"))
PRED_LABEL = {"F": "<F>", "B": "B", "rho": "<k2>/<k>", "k": "<k>", "T": "T"}


def _load(name):
    p = os.path.join(C.RES, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _base(block, addresses, cls, source, **kw):
    row = {c: "" for c in COLUMNS}
    slug, label = C.SLUG[cls]
    row.update({"block": block, "addresses": addresses, "campaign": CAMPAIGN,
                "graph_class": slug, "graph_class_label": label, "N": C.N,
                "n_graphs": C.NG, "source_file": source})
    row.update({k: v for k, v in kw.items() if v is not None})
    return row


def _cell_rows(block, addresses, cls, source, quantity, cell, ci_keys=METHODS, **kw):
    """Two rows (iid, clustered) for a cell with r/t/p and both intervals."""
    out = []
    for ci_key, nv_key, method in ci_keys:
        out.append(_base(block, addresses, cls, source, quantity=quantity,
                         estimate=cell["r"], ci_low=cell[ci_key][0],
                         ci_high=cell[ci_key][1], ci_method=method,
                         t_stat=cell.get("t"), p_value=cell.get("p"),
                         n_valid_resamples=cell[nv_key],
                         summary_label=cell.get("status") if method.startswith("cluster")
                         else None, **kw))
    return out


def build_rows():
    rows = []
    sc = _load("spec_curve.json")
    if sc:
        for cls, crec in sc["classes"].items():
            common_kw = dict(n_design_points=crec["n_design_points"],
                             design_key=crec["design_key"])
            for s, srec in crec["specs"].items():
                rows.append(_base("spec_curve", "R2-4;R4-6", cls, "spec_curve.json",
                                  quantity="tolerance_T", estimate=srec["tolerance_T"],
                                  ci_method="none", spec_id=s,
                                  controls=srec["controls"], **common_kw))
                for W, cell in srec["perW"].items():
                    rows += _cell_rows("spec_curve", "R2-4;R4-6", cls, "spec_curve.json",
                                       "partial_r_T_ipr", cell, W=W, spec_id=s,
                                       controls=srec["controls"], **common_kw)
            for W, summ in crec["summary"].items():
                for q, key in (("r_min_over_specs", "r_min"), ("r_max_over_specs", "r_max")):
                    rows.append(_base("spec_curve_summary", "R2-4;R4-6", cls,
                                      "spec_curve.json", quantity=q, estimate=summ[key],
                                      ci_method="none", W=W, summary_label=summ["label"],
                                      label_counts=C.label_counts_str(summ["counts"]),
                                      **common_kw))
    ip = _load("isolated_predictors.json")
    if ip:
        for cls, crec in ip["classes"].items():
            common_kw = dict(n_design_points=crec["n_design_points"],
                             design_key=crec["design_key"])
            fb = crec["F_vs_B"]
            for ci_key, nv_key, method in (("r_ci_iid", "n_valid_iid", "iid_bootstrap"),
                                           ("r_ci_clustered", "n_valid_clustered",
                                            "cluster_bootstrap_design")):
                rows.append(_base("F_vs_B", "R4-3", cls, "isolated_predictors.json",
                                  quantity="r_F_B", estimate=fb["r"],
                                  ci_low=fb[ci_key][0], ci_high=fb[ci_key][1],
                                  ci_method=method, n_valid_resamples=fb[nv_key],
                                  **common_kw))
            for W, preds in crec["perW"].items():
                for p, cell in preds.items():
                    for q in ("R2", "r"):
                        for suffix, nv_key, method in (
                                ("ci_iid", "n_valid_iid", "iid_bootstrap"),
                                ("ci_clustered", "n_valid_clustered",
                                 "cluster_bootstrap_design")):
                            rows.append(_base(
                                "isolated_predictor", "R4-3", cls,
                                "isolated_predictors.json", quantity=q,
                                estimate=cell[q], ci_low=cell[f"{q}_{suffix}"][0],
                                ci_high=cell[f"{q}_{suffix}"][1], ci_method=method,
                                W=W, predictor=PRED_LABEL[p],
                                n_valid_resamples=cell[nv_key], **common_kw))
    wb = _load("wb_scaling.json")
    if wb:
        for cls, rec in wb["classes"].items():
            for q in wb["quantities"]:
                for ci_key, nv_key, method in METHODS:
                    rows.append(_base("wb_scaling", "R2-3", cls, "wb_scaling.json",
                                      quantity=q, estimate=rec["point"][q],
                                      ci_low=rec[ci_key][q][0], ci_high=rec[ci_key][q][1],
                                      ci_method=method, n_valid_resamples=rec[nv_key],
                                      n_design_points=rec["n_design_points"],
                                      design_key=rec["design_key"],
                                      summary_label=("wb_exact" if rec["wb_exact"]
                                                     else "wb_not_exact")
                                      if q == "a_plus_b" and method.startswith("cluster")
                                      else None))
    gate = _load("sbm_regen_check.json")
    if gate:
        for q in ("max_rel_dev_F", "max_rel_dev_k", "max_rel_dev_k2", "max_rel_dev_T",
                  "max_abs_dev_B"):
            if q in gate:
                rows.append(_base("sbm_regen_check", "R4-5", "SBM",
                                  "sbm_regen_check.json", quantity=q, estimate=gate[q],
                                  ci_method="none"))
        rows.append(_base("sbm_regen_check", "R4-5", "SBM", "sbm_regen_check.json",
                          quantity="reproduces", estimate=int(bool(gate["reproduces"])),
                          ci_method="none",
                          summary_label="reproduces" if gate["reproduces"]
                          else "does_not_reproduce"))
    mod = _load("modularity_sbm.json") if gate and gate.get("reproduces") else None
    if mod:
        ck = dict(n_design_points=mod["n_design_points"], design_key=mod["design_key"])
        for q in ("min", "mean", "max"):
            rows.append(_base("modularity", "R4-5", "SBM", "modularity_sbm.json",
                              quantity=f"Q_{q}", estimate=mod["Q_summary"][q],
                              ci_method="none", **ck))
        rows += _cell_rows("modularity", "R4-5", "SBM", "modularity_sbm.json", "r_T_Q",
                           mod["r_T_Q"], **ck)
        for direction, qname, tname in (
                ("T_given_spec_plus_Q", "partial_r_T_ipr_plus_Q", "tolerance_T_plus_Q"),
                ("Q_given_spec_plus_T", "partial_r_Q_ipr_plus_T", "tolerance_Q_plus_T")):
            drec = mod[direction]
            for s, srec in drec["specs"].items():
                rows.append(_base("modularity", "R4-5", "SBM", "modularity_sbm.json",
                                  quantity=tname, estimate=srec["tolerance"],
                                  ci_method="none", spec_id=s, controls=srec["controls"],
                                  **ck))
                for W, cell in srec["perW"].items():
                    rows += _cell_rows("modularity", "R4-5", "SBM", "modularity_sbm.json",
                                       qname, cell, W=W, spec_id=s,
                                       controls=srec["controls"], **ck)
            for W, summ in drec["summary"].items():
                for q, key in (("r_min_over_specs", "r_min"), ("r_max_over_specs", "r_max")):
                    rows.append(_base("modularity", "R4-5", "SBM", "modularity_sbm.json",
                                      quantity=f"{qname}_{q}", estimate=summ[key],
                                      ci_method="none", W=W, summary_label=summ["label"],
                                      label_counts=C.label_counts_str(summ["counts"]),
                                      **ck))
        gp = mod["generator_parameters"]
        for group, qprefix in (("on_p_in_p_out", "R2_on_p_in_p_out"),
                               ("S1_residual_on_log_ratio", "R2_S1_residual_on_log_ratio")):
            for name, cell in gp[group].items():
                for ci_key, nv_key, method in METHODS:
                    rows.append(_base("modularity", "R4-5", "SBM", "modularity_sbm.json",
                                      quantity=f"{qprefix}", estimate=cell["estimate"],
                                      ci_low=cell[ci_key][0], ci_high=cell[ci_key][1],
                                      ci_method=method, predictor=PRED_LABEL.get(name, name),
                                      n_valid_resamples=cell[nv_key], **ck))
    return rows


def EXPECTED_ROWS():
    """Row count per block implied by the stopping criterion of plan.md."""
    nC, nS, nW, nP = len(C.CLASSES), len(C.SPEC_IDS), len(C.W_LIST), 5
    exp = {}
    if _load("spec_curve.json"):
        exp["spec_curve"] = nC * nS * (1 + 2 * nW)
        exp["spec_curve_summary"] = nC * nW * 2
    if _load("isolated_predictors.json"):
        exp["F_vs_B"] = nC * 2
        exp["isolated_predictor"] = nC * nW * nP * 2 * 2
    wb = _load("wb_scaling.json")
    if wb:
        exp["wb_scaling"] = nC * len(wb["quantities"]) * 2
    gate = _load("sbm_regen_check.json")
    if gate:
        exp["sbm_regen_check"] = 1 + sum(q in gate for q in (
            "max_rel_dev_F", "max_rel_dev_k", "max_rel_dev_k2", "max_rel_dev_T",
            "max_abs_dev_B"))
        if gate.get("reproduces") and _load("modularity_sbm.json"):
            exp["modularity"] = 3 + 2 + 2 * (nS * (1 + 2 * nW) + nW * 2) + (5 + 2) * 2
    return exp


def viz_schema():
    figs = []
    for cls in C.CLASSES:
        slug = C.SLUG[cls][0]
        figs.append({"title": f"Specification curve, {slug}: partial r(T, <IPR> | controls)",
                     "plot_type": "scatter", "x_axis": "spec_id", "y_axis": "estimate",
                     "z_axis": None, "series": "W",
                     "filters": {"block": "spec_curve", "graph_class": slug,
                                 "quantity": "partial_r_T_ipr",
                                 "ci_method": "cluster_bootstrap_design"},
                     "log_scale_x": False, "log_scale_y": False})
    for cls in C.CLASSES:
        slug = C.SLUG[cls][0]
        figs.append({"title": f"Isolated predictors, {slug}: R2 of <IPR> on one predictor",
                     "plot_type": "bar", "x_axis": "predictor", "y_axis": "estimate",
                     "z_axis": None, "series": "W",
                     "filters": {"block": "isolated_predictor", "graph_class": slug,
                                 "quantity": "R2",
                                 "ci_method": "cluster_bootstrap_design"},
                     "log_scale_x": False, "log_scale_y": False})
    figs.append({"title": "W/B test: pooled and within-W R2, free vs restricted",
                 "plot_type": "bar", "x_axis": "graph_class", "y_axis": "estimate",
                 "z_axis": None, "series": "quantity",
                 "filters": {"block": "wb_scaling",
                             "quantity": ["R2_free", "R2_restricted", "R2_within_free",
                                          "R2_within_restricted"],
                             "ci_method": "cluster_bootstrap_design"},
                 "log_scale_x": False, "log_scale_y": False})
    if _load("modularity_sbm.json"):
        figs.append({"title": "SBM: partial r with Q (T direction) by specification",
                     "plot_type": "scatter", "x_axis": "spec_id", "y_axis": "estimate",
                     "z_axis": None, "series": "W",
                     "filters": {"block": "modularity",
                                 "quantity": "partial_r_T_ipr_plus_Q",
                                 "ci_method": "cluster_bootstrap_design"},
                     "log_scale_x": False, "log_scale_y": False})
    return {"figures": figs}


def main():
    rows = build_rows()
    path = os.path.join(C.RES, "aggregate.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    C.write_json("viz_schema.json", viz_schema())
    counts = {}
    for r in rows:
        counts[r["block"]] = counts.get(r["block"], 0) + 1
    print(f"wrote results/aggregate.csv ({len(rows)} rows): {counts}")
    exp = EXPECTED_ROWS()
    if counts != exp:
        print(f"WARNING: row counts differ from the stopping criterion: expected {exp}")
        sys.exit(1)


if __name__ == "__main__":
    main()
