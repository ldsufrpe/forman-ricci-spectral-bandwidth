#!/usr/bin/env python3
"""Tolerance and variance inflation of the triangle density T against the controls
{<k>, <k^2>, B}, per ensemble.  Re-analysis, not a new campaign: the per-graph vectors
were persisted by experiments/2026-08-03_design_bootstrap_ci and are read as given.

Why this file exists (finding R-S2).  The last two columns of the collinearity table
(manuscript/main.tex, tab:collinearity) were computed ad hoc in an interactive session
on 2026-08-04 and transcribed by hand.  The numbers were right, but no reader, referee
or script could re-derive them: they existed in no result artifact.  In a paper whose
central criticism is provenance that is the worst possible place to keep a number.

The other four columns of that same table (VIF k, VIF k^2, VIF B, kappa) DO have
provenance -- experiments/2026-08-03_design_bootstrap_ci/results/aggregate.csv, block
`collinearity`, addressing R-C5.  This script deliberately does not touch them.  It
does, however, RE-DERIVE them from the same per-graph vectors as verification step 1:
if the copied routine below reproduces the published design VIFs to machine precision,
then two things are proved at once -- the copy is faithful, and `per_graph` really is
the data behind the published columns.  Without that check, columns 6-7 would be
auditable but computed by different code from columns 2-5, which trades one defect for
a subtler one.

Run:  python3 tolerance_T.py
"""

import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(HERE, "results")
SRC = os.path.join(EXP, "2026-08-03_design_bootstrap_ci", "results",
                   "bandwidth_seeded.json")

# Same class order and slugs as build_aggregate.py:33-39, so the rows this script
# writes sort and join with the rows that campaign already wrote.
SLUG = {
    "Erdős-Rényi": ("ER", "Erdos-Renyi"),
    "Barabási-Albert": ("BA", "Barabasi-Albert"),
    "SBM": ("SBM", "SBM"),
    "Caveman": ("Caveman", "Caveman"),
    "Watts-Strogatz": ("WS", "Watts-Strogatz"),
}
ORDER = ["Erdős-Rényi", "Barabási-Albert", "SBM", "Caveman", "Watts-Strogatz"]

COLUMNS = [
    "block", "addresses", "campaign", "graph_class", "graph_class_label",
    "N", "W", "n_graphs", "n_design_points", "design_key", "draw_index",
    "quantity", "estimate", "sd", "ci_low", "ci_high", "ci_method",
    "n_eff", "ci_inflation", "t_stat", "p_value", "source_file",
]

# Below this, 1 - R^2 is not distinguishable from zero at double precision on a
# 120-point regression, and its reciprocal is not a number to print.  Caveman is
# expected to land here: the clique size fixes the degree moments, the triangle
# density and the bandwidth together, so T is a deterministic function of the
# controls up to floating-point noise.
TOL_FLOOR = 1e-12


def vif_and_kappa(cols):
    """VIF per predictor and Belsley-Kuh-Welsch condition number of [1|cols].

    Copied VERBATIM from experiments/2026-08-03_design_bootstrap_ci/code/
    rerun_bandwidth_seeded.py:76-93, which produced the published columns 2-5.
    Copied rather than imported: that module rewrites sys.argv at import time and
    pulls run.py in from a third campaign, so importing it for one pure function
    would drag two campaigns' side effects into a re-analysis.  Verification step 1
    proves the copy has not drifted from its original.
    """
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


def regress(y, cols):
    """OLS of y on [1|cols].  Returns R^2, tolerance = 1 - R^2, and design diagnostics.

    This is the j=0 branch of vif_and_kappa with y supplied from outside, which is
    exactly what `VIF T` means: the variance inflation of T as if it were one more
    predictor in the design.  Keeping the arithmetic identical to the routine above
    is the point -- see the module docstring.
    """
    y = np.asarray(y, dtype=float)
    Z = np.column_stack([np.ones(len(y))] + [np.asarray(c, dtype=float) for c in cols])
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    resid = y - Z @ beta
    sst = float(((y - y.mean()) ** 2).sum())
    if sst <= 0:
        # T is constant across the ensemble: R^2 is undefined, not 1.  Never seen in
        # these five ensembles, but a silent 1.0 here would print as a spurious
        # "perfectly explained" and is worth refusing out loud.
        raise SystemExit("SS_tot(T) = 0: T is constant, tolerance is undefined")
    ssr = float(resid @ resid)
    r2 = 1.0 - ssr / sst
    tol = 1.0 - r2                       # == ssr / sst, kept in this form to mirror
    return {                             # the published definition of tolerance
        "r2": r2,
        "tolerance": tol,
        "ss_res": ssr,
        "ss_tot": sst,
        "n": int(len(y)),
        "rank": int(np.linalg.matrix_rank(Z)),
        "n_predictors_plus_intercept": int(Z.shape[1]),
    }


def vif_from_tolerance(tol):
    """1/tolerance, with the degenerate case named rather than divided through.

    Returns (value, floored).  When `floored` is true the ensemble is collinear to
    the limit of double precision and the value is a LOWER bound on VIF, not an
    estimate of it.
    """
    if tol <= TOL_FLOOR:
        return 1.0 / TOL_FLOOR, True
    return 1.0 / tol, False


def verify_roundtrip(classes):
    """Verification step 1: re-derive the PUBLISHED design VIFs and kappa from the
    same per-graph vectors, and compare against what the source JSON stores.

    A failure here means the per-graph vectors are not the data behind columns 2-5 of
    the table, in which case nothing computed downstream describes that table and the
    run must stop.
    """
    report = []
    worst = 0.0
    for cname in ORDER:
        blk = classes[cname]
        pg = blk["per_graph"]
        vifs, kappa = vif_and_kappa([pg["k"], pg["k2"], pg["B"]])
        pub = blk["vif"]
        got = {"k": vifs[0], "k2": vifs[1], "B": vifs[2], "kappa": kappa}
        exp = {"k": pub["k"], "k2": pub["k2"], "B": pub["B"], "kappa": blk["kappa"]}
        rel = {q: abs(got[q] - exp[q]) / abs(exp[q]) if exp[q] else abs(got[q])
               for q in got}
        worst = max(worst, max(rel.values()))
        report.append({"class": cname, "recomputed": got, "published": exp,
                       "rel_diff": rel})
    return report, worst


def fmt_tol(x):
    """Three fixed decimals, the precision the table already prints."""
    return f"{x:.3f}"


def fmt_vif(x, floored):
    """Display convention for VIF T, matching the table's existing register.

    >= 1e5   scientific with one decimal, as the Caveman design column already does
    >= 100   integer -- a third significant figure on a VIF of 1163 is not meaningful
    <  100   one decimal
    A floored value is a lower bound and is marked as one; printing `3.0x10^5` for a
    quantity that is really "larger than double precision can resolve" would be the
    same species of defect this campaign exists to remove.

    Returned WITHOUT $ delimiters: these strings become macro bodies, and every
    existing \\Bw macro is used as $\\Bw...$ at the call site.  A macro that carried
    its own math mode could not be used inside one.
    """
    if floored:
        return r">10^{12}"
    if x >= 1e5:
        expo = int(np.floor(np.log10(x)))
        mant = x / 10 ** expo
        return rf"{mant:.1f}\times10^{{{expo}}}"
    if x >= 100:
        return f"{x:.0f}"
    return f"{x:.1f}"


def system_info():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        commit = "unknown"
    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "machine": platform.machine(),
        "processor": platform.processor(),
        "git_commit": commit,
    }


def main():
    t0 = time.time()
    if not os.path.exists(SRC):
        raise SystemExit(f"missing {SRC}")
    src = json.load(open(SRC))
    classes = src["classes"]

    # ---- verification 1: the copied routine reproduces the published columns ----
    rt, worst = verify_roundtrip(classes)
    print(f"[1] design round-trip: worst relative difference {worst:.3e}")
    if worst > 1e-9:
        for r in rt:
            print("   ", r["class"], r["rel_diff"])
        raise SystemExit(
            "round-trip FAILED: per_graph does not reproduce the published design "
            "VIFs, so it is not the data behind columns 2-5 of tab:collinearity")

    out = {
        "source": os.path.relpath(SRC, EXP),
        "source_seed": src.get("topo_seed"),
        "N": src["N"],
        "n_graphs": src["n_graphs"],
        "definition": ("tolerance = 1 - R^2 of OLS T ~ 1 + <k> + <k^2> + B, per class; "
                       "VIF_T = 1/tolerance"),
        "tolerance_floor": TOL_FLOOR,
        "design_roundtrip": {"worst_rel_diff": worst, "detail": rt},
        "classes": {},
    }

    print(f"\n{'class':16s} {'n':>4s} {'rank':>5s} {'tolerance':>13s} {'VIF T':>14s}")
    for cname in ORDER:
        blk = classes[cname]
        pg = blk["per_graph"]

        # ---- verification 2: the vectors are what they claim to be ----
        lens = {q: len(pg[q]) for q in ("F", "k", "k2", "T", "B")}
        if len(set(lens.values())) != 1:
            raise SystemExit(f"{cname}: ragged per_graph vectors {lens}")
        for q in ("k", "k2", "T", "B"):
            a = np.asarray(pg[q], dtype=float)
            if not np.isfinite(a).all():
                raise SystemExit(f"{cname}: non-finite values in per_graph[{q}]")

        # ---- verifications 3 and 4: rank, then tolerance in range ----
        r = regress(pg["T"], [pg["k"], pg["k2"], pg["B"]])
        if not (-1e-9 <= r["tolerance"] <= 1.0 + 1e-9):
            raise SystemExit(f"{cname}: tolerance {r['tolerance']!r} outside [0,1]")
        vif, floored = vif_from_tolerance(r["tolerance"])
        deficient = r["rank"] < r["n_predictors_plus_intercept"]

        out["classes"][cname] = {
            **r,
            "vif_T": vif,
            "tolerance_floored": floored,
            "rank_deficient": deficient,
            "display_tolerance": fmt_tol(r["tolerance"]),
            "display_vif_T": fmt_vif(vif, floored),
        }
        flag = "  RANK-DEFICIENT" if deficient else ("  FLOORED" if floored else "")
        print(f"{cname:16s} {r['n']:>4d} {r['rank']:>5d} {r['tolerance']:>13.6e} "
              f"{vif:>14.6e}{flag}")

    out["wallclock_s"] = time.time() - t0
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "tolerance_T.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nwrote results/tolerance_T.json")

    write_aggregate(out)
    write_viz_schema()
    with open(os.path.join(HERE, "env", "system_info.json"), "w") as f:
        json.dump(system_info(), f, indent=2)


def write_aggregate(out):
    """Same COLUMNS and the same `collinearity` block name as the campaign that
    published columns 2-5, so one query over both files returns the whole table."""
    import csv
    rows = []
    for cname in ORDER:
        slug, label = SLUG[cname]
        c = out["classes"][cname]
        base = dict(block="collinearity", addresses="R-S2",
                    campaign="bandwidth_control_seeded", graph_class=slug,
                    graph_class_label=label, N=out["N"], n_graphs=c["n"],
                    source_file="tolerance_T.json")
        for qty, val in (("tolerance_T_given_k_k2_B", c["tolerance"]),
                         ("VIF_T", c["vif_T"]),
                         ("R2_T_given_k_k2_B", c["r2"])):
            row = {k: "" for k in COLUMNS}
            row.update(base)
            row.update(quantity=qty, estimate=val)
            rows.append(row)
    path = os.path.join(RES, "aggregate.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote results/aggregate.csv ({len(rows)} rows)")


def write_viz_schema():
    schema = {
        "_comment": ("Plot recipe for aggregate.csv. The dashboard renders faithfully "
                     "and does not infer the science, so each figure states its own "
                     "slice. aggregate.csv is tidy/long: one row per estimate, so "
                     "every figure must filter on `quantity` or it will put a "
                     "tolerance and a variance inflation factor on one axis."),
        "figures": [
            {
                "title": "Tolerance of the triangle density against its controls",
                "plot_type": "bar",
                "x_axis": "graph_class",
                "y_axis": "estimate",
                "z_axis": None,
                "series": None,
                "filters": {"block": "collinearity",
                            "quantity": "tolerance_T_given_k_k2_B"},
                "log_scale_x": False,
                "log_scale_y": True,
                "_note": ("R-S2. Tolerance = 1 - R^2 of T on {<k>,<k^2>,B}. Read it "
                          "against 1/10 = 0.1, the tolerance implied by the VIF > 10 "
                          "threshold declared before the diagnostics were computed: "
                          "only the stochastic block model clears it. Log y is "
                          "load-bearing -- Caveman sits near double-precision zero "
                          "and on a linear axis four of the five bars vanish into "
                          "the baseline, which would read as agreement rather than "
                          "as five orders of magnitude of spread."),
            },
            {
                "title": "Variance inflation of the triangle density",
                "plot_type": "bar",
                "x_axis": "graph_class",
                "y_axis": "estimate",
                "z_axis": None,
                "series": None,
                "filters": {"block": "collinearity", "quantity": "VIF_T"},
                "log_scale_x": False,
                "log_scale_y": True,
                "_note": ("The reciprocal of the figure above, plotted separately "
                          "because the threshold is stated on this scale: VIF > 10 "
                          "marks the residual uninterpretable. The Caveman bar is a "
                          "LOWER BOUND, not an estimate -- its tolerance is at the "
                          "floor of double precision (see tolerance_floored in "
                          "tolerance_T.json), so the true value is larger by an "
                          "unknown amount and the bar height carries no information "
                          "beyond 'off the scale'."),
            },
        ],
    }
    path = os.path.join(RES, "viz_schema.json")
    with open(path, "w") as f:
        json.dump(schema, f, indent=2)
    print("wrote results/viz_schema.json")


if __name__ == "__main__":
    main()
