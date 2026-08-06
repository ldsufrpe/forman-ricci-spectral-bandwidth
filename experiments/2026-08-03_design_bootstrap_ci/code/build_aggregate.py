#!/usr/bin/env python3
"""
Build results/aggregate.csv — the single tabular data contract for this experiment.

One row per ESTIMATE, tidy/long, so heterogeneous quantities (correlations, VIFs,
dR2, tau) coexist without a wide schema full of holes. The manuscript filters rows;
the SciFlow dashboard reads results/viz_schema.json to know how to plot them.

Regenerate, never hand-edit:  ../../../.venv/bin/python build_aggregate.py

Sources, and which delegated review finding each answers:
  design_bootstrap.json  -> R-B1  clustered bootstrap over design points (Tables 1, 2)
  bandwidth_seeded.json  -> R-B3  CI and p per Table 3 cell
                            R-C5  VIF / condition number per class
  fss_panel.json         -> R-C9  cross-class size panel
  topology_noise.json    -> R-B9  spread across topology draws
  dr2_scaling.json       -> R-B3  dR2_SBM against N (the framing decision)
  campaign_map.json      -> R-B4  documentation only; not tabular, stays out of the CSV

Missing inputs are skipped with a warning, so the script is safe to run mid-campaign;
it prints what it could not find rather than emitting a CSV that looks complete.
"""
import csv
import json
import os
import sys

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

# The data carries display names with diacritics; the CSV carries ASCII slugs so the
# dashboard can filter and LaTeX can \input without encoding surprises. The label is
# kept alongside for captions.
SLUG = {
    "Erdős-Rényi": ("ER", "Erdos-Renyi"),
    "Barabási-Albert": ("BA", "Barabasi-Albert"),
    "SBM": ("SBM", "SBM"),
    "Caveman": ("Caveman", "Caveman"),
    "Watts-Strogatz": ("WS", "Watts-Strogatz"),
}

COLUMNS = [
    "block", "addresses", "campaign", "graph_class", "graph_class_label",
    "N", "W", "n_graphs", "n_design_points", "design_key", "draw_index",
    "quantity", "estimate", "sd", "ci_low", "ci_high", "ci_method",
    "n_eff", "ci_inflation", "t_stat", "p_value", "source_file",
]

# `design_key` is load-bearing when reading n_eff. Where the design is CONTINUOUS
# (ER, SBM: the generator parameter is drawn from a continuum, so every graph is its
# own design point), clustering is a no-op BY CONSTRUCTION and the inflation factor is
# pure bootstrap noise around 1.0 — which is why those rows can show inflation slightly
# below 1 and n_eff slightly above n. Read those as "clustering changes nothing here",
# never as "the clustered CI is tighter". The finding of R-B1 lives in the DISCRETE
# designs (BA 6 generator values, WS 3, Caveman 13/6), where inflation is real.

# design_bootstrap point/CI keys -> canonical quantity names
PC_QUANTITY = {
    "r": "r_F_ipr",
    "rho": "rho_F_ipr",
    "pc": "partial_r_F_ipr_given_k_k2",
    "pcC": "partial_r_F_ipr_given_k_k2_C",
    "dR2": "dR2_triangle",
}

rows = []
missing = []


def add(**kw):
    row = {c: "" for c in COLUMNS}
    row.update({k: v for k, v in kw.items() if v is not None})
    rows.append(row)


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        missing.append(name)
        return None
    with open(p) as f:
        return json.load(f)


def halfwidth(ci):
    return (ci[1] - ci[0]) / 2.0


# --- R-B1: clustered bootstrap over design points -----------------------------
d = load("design_bootstrap.json")
if d:
    for cls, sizes in d["classes"].items():
        slug, label = SLUG.get(cls, (cls, cls))
        for nkey, blk in sizes.items():
            N = int(nkey.lstrip("N"))
            n, ncl = blk["n"], blk["n_clusters"]
            for key, qty in PC_QUANTITY.items():
                if key not in blk["point"]:
                    continue
                iid, clu = blk["ci_iid"][key], blk["ci_clustered"][key]
                hw_i, hw_c = halfwidth(iid), halfwidth(clu)
                # Inflation is the price of honouring the design; n_eff follows from
                # the bootstrap CI scaling as 1/sqrt(n): n_eff = n / inflation^2.
                infl = (hw_c / hw_i) if hw_i > 0 else None
                neff = (n / infl ** 2) if infl else None
                common = dict(block="design_bootstrap", addresses="R-B1",
                              campaign="withinclass_n%d" % N, graph_class=slug,
                              graph_class_label=label, N=N, n_graphs=n,
                              n_design_points=ncl, design_key=blk.get("cluster_key"),
                              quantity=qty,
                              estimate=blk["point"][key], source_file="design_bootstrap.json")
                add(ci_low=iid[0], ci_high=iid[1], ci_method="iid_bootstrap", **common)
                add(ci_low=clu[0], ci_high=clu[1], ci_method="cluster_bootstrap_design",
                    n_eff=neff, ci_inflation=infl, **common)

# --- R-B3 (per-cell CI/p) and R-C5 (collinearity) -----------------------------
d = load("bandwidth_seeded.json")
if d:
    N, ng = d["N"], d["n_graphs"]
    for cls, blk in d["classes"].items():
        slug, label = SLUG.get(cls, (cls, cls))
        base = dict(campaign="bandwidth_control_seeded", graph_class=slug,
                    graph_class_label=label, N=N, n_graphs=blk.get("n", ng),
                    n_design_points=blk.get("n_clusters"), source_file="bandwidth_seeded.json")
        # R-C5: collinearity among the controls {k, k2, B}. Thresholds were declared
        # before application (see thresholds.declared) — that is the whole point of
        # the finding, so the declared limits travel with the rows.
        for vk, qty in (("k", "VIF_k"), ("k2", "VIF_k2"), ("B", "VIF_B")):
            add(block="collinearity", addresses="R-C5", quantity=qty,
                estimate=blk["vif"][vk], **base)
        add(block="collinearity", addresses="R-C5", quantity="condition_number_kappa",
            estimate=blk["kappa"], **base)
        add(block="collinearity", addresses="R-C5", quantity="corr_F_B",
            estimate=blk["corr_F_B"], **base)
        # R-B3 first half: CI and p for every Table 3 cell.
        for wkey, cell in blk.get("perW", {}).items():
            W = float(wkey)
            for qk, qty in (("partial_T_ipr_given_k_k2_B", "partial_r_T_ipr_given_k_k2_B"),
                            ("partial_T_ipr_given_k_k2", "partial_r_T_ipr_given_k_k2")):
                if qk not in cell:
                    continue
                est = cell[qk]
                stats = dict(t_stat=cell.get("t"), p_value=cell.get("p")) \
                    if qk.endswith("_B") else {}
                if "ci_iid" in cell and qk.endswith("_B"):
                    add(block="table3_cell", addresses="R-B3", W=W, quantity=qty,
                        estimate=est, ci_low=cell["ci_iid"][0], ci_high=cell["ci_iid"][1],
                        ci_method="iid_bootstrap", **stats, **base)
                    add(block="table3_cell", addresses="R-B3", W=W, quantity=qty,
                        estimate=est, ci_low=cell["ci_clustered"][0],
                        ci_high=cell["ci_clustered"][1],
                        ci_method="cluster_bootstrap_design", **stats, **base)
                else:
                    add(block="table3_cell", addresses="R-B3", W=W, quantity=qty,
                        estimate=est, ci_method="none", **base)
            if "mean_ipr" in cell:
                add(block="table3_cell", addresses="R-B10", W=W, quantity="mean_ipr",
                    estimate=cell["mean_ipr"], ci_method="none", **base)

# --- R-C9: cross-class size panel ---------------------------------------------
d = load("fss_panel.json")
if d:
    for design, blk in d.get("runs", {}).items():
        src = blk.get("source", "")
        for wkey, sizes in blk.get("W", {}).items():
            W = float(wkey)
            for nkey, cell in sizes.items():
                base = dict(block="fss_panel", addresses="R-C9",
                            campaign="c2_fss/%s" % design, graph_class="cross-class",
                            graph_class_label="cross-class (n=5 classes)",
                            N=int(nkey), W=W, n_graphs=cell.get("n"),
                            n_design_points=cell.get("n"), source_file="fss_panel.json")
                ci = cell.get("ci95") or [None, None]
                add(quantity="pearson_r_crossclass", estimate=cell.get("pearson_r"),
                    ci_low=ci[0], ci_high=ci[1], ci_method="iid_bootstrap", **base)
                add(quantity="spearman_rho_crossclass", estimate=cell.get("spearman_rho"),
                    ci_method="none", **base)
    for cls, ws in d.get("tau_per_class", {}).items():
        slug, label = SLUG.get(cls, (cls, cls))
        for wkey, cell in ws.items():
            ci = cell.get("ci") or [None, None]
            add(block="fss_panel", addresses="R-C9", campaign="c2_fss",
                graph_class=slug, graph_class_label=label, W=float(wkey),
                quantity="tau_ipr_vs_N", estimate=cell.get("tau"),
                ci_low=ci[0], ci_high=ci[1], ci_method="iid_bootstrap",
                source_file="fss_panel.json")

# --- R-B9: spread across topology draws ---------------------------------------
d = load("topology_noise.json")
if d:
    slug, label = SLUG.get(d["class"], (d["class"], d["class"]))
    base = dict(block="topology_noise", addresses="R-B9", graph_class=slug,
                graph_class_label=label, N=d["N"], W=d["W"],
                quantity="partial_r_F_ipr_given_k_k2", source_file="topology_noise.json")
    for i, draw in enumerate(d.get("draws", [])):
        for cfg, cell in draw.items():
            if not isinstance(cell, dict):
                continue
            add(campaign=cfg, draw_index=i, n_graphs=d["n_graphs"],
                estimate=cell.get("partial_F_ipr_given_k_k2"),
                ci_method="none", **base)
    for cfg, s in d.get("summary", {}).items():
        # min/max is the observed RANGE over draws, not a confidence interval —
        # ci_method says so explicitly so nothing downstream mistakes it for one.
        add(campaign=cfg, n_graphs=d["n_graphs"], estimate=s.get("mean"), sd=s.get("sd"),
            ci_low=s.get("min"), ci_high=s.get("max"), ci_method="draw_min_max_range",
            **base)
    for pubk, pubv in (d.get("published") or {}).items():
        add(campaign="published/%s" % pubk, n_graphs=d["n_graphs"], estimate=pubv,
            ci_method="none", **base)

# --- R-B3 second half: dR2 against N ------------------------------------------
d = load("dr2_scaling.json")
if d:
    slug, label = SLUG.get(d["class"], (d["class"], d["class"]))
    for design in ("matched", "unmatched"):
        for cell in d.get(design, []):
            ci = cell.get("ci95") or [None, None]
            base = dict(block="dr2_scaling", addresses="R-B3",
                        campaign="dr2_scaling/%s" % design, graph_class=slug,
                        graph_class_label=label, N=cell.get("N"), W=cell.get("W"),
                        n_graphs=cell.get("n"), n_design_points=cell.get("n"),
                        source_file="dr2_scaling.json")
            add(quantity="dR2_triangle", estimate=cell.get("dR2"),
                ci_low=ci[0], ci_high=ci[1], ci_method="iid_bootstrap",
                t_stat=cell.get("F"), p_value=cell.get("p"), **base)
            for qk, qty in (("R2_base", "R2_base"), ("R2_full", "R2_full"),
                            ("mean_ipr", "mean_ipr"),
                            ("N_times_mean_ipr", "N_times_mean_ipr"),
                            ("k_mean", "k_mean"), ("frc_mean", "frc_mean")):
                if cell.get(qk) is not None:
                    addresses = "R-B10" if qk == "N_times_mean_ipr" else "R-B3"
                    add(quantity=qty, estimate=cell[qk], ci_method="none",
                        addresses=addresses, **{k: v for k, v in base.items()
                                                if k != "addresses"})

# --- emit ---------------------------------------------------------------------
out = os.path.join(RES, "aggregate.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    w.writeheader()
    w.writerows(rows)

print("wrote results/aggregate.csv — %d rows" % len(rows))
by_block = {}
for r in rows:
    by_block[r["block"]] = by_block.get(r["block"], 0) + 1
for b, n in sorted(by_block.items()):
    print("   %-18s %4d" % (b, n))
if missing:
    print("\nINCOMPLETE — these inputs do not exist yet: %s" % ", ".join(missing))
    print("The CSV above covers only what has finished. Re-run when they land.")
    sys.exit(1)
