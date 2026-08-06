#!/usr/bin/env python3
"""Single source of truth for the bandwidth-control numbers used in the manuscript.
Reads the bandwidth_control result JSONs and emits manuscript/bw_macros.tex.
Mirrors the pattern of c_stats_macros.py and the baseline's stats_ci_macros.py.

The decisive quantity is partial_T_ipr_given_k_k2_B: the correlation between the
triangle density T and the IPR once the degree moments AND the measured adjacency
bandwidth B are controlled for.  It answers whether curvature carries geometric
information beyond the spectral scaling it is collinear with.

Run:  python bw_macros.py
"""
import json
import math
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "manuscript", "bw_macros.tex"))

# Chung--Lu--Vu branch classification (R-C12) lives in its own experiment, but its
# macros are consumed by the SAME paragraph of Sec. 4.3 as the bandwidth numbers, so
# they are emitted from here to keep bw_macros.tex a single source of truth for that
# section. Two files writing macros into one section is how a stale value survives.
CLV = os.path.abspath(os.path.join(
    HERE, "..", "2026-08-04_clv_branch_classification", "results", "clv_branch.json"))

# Tolerance and variance inflation of the triangle density (R-S2).  Same reasoning as
# CLV above: the numbers land in the SAME table as the bandwidth collinearity block, so
# they are emitted from here rather than from a second emitter writing into the same
# file.  Distinct \Coll prefix, because these come from the SEEDED re-analysis sample
# (bandwidth_seeded.json) -- neither the archived unseeded \Bw graphs nor the fresh
# \Clv draw.  Three samples in one section is exactly how a number loses its address.
COLL = os.path.abspath(os.path.join(
    HERE, "..", "2026-08-04_triangle_tolerance", "results", "tolerance_T.json"))

ORDER = ["Erdős-Rényi", "Barabási-Albert", "SBM", "Caveman", "Watts-Strogatz"]
TAG = {"Erdős-Rényi": "ER", "Barabási-Albert": "BA", "SBM": "SBM",
       "Caveman": "Cav", "Watts-Strogatz": "WS"}
# W -> (filename, macro suffix)
SWEEP = [(0.5, "bandwidth_control.json", "weak"),
         (4.0, "bandwidth_control_W4.json", "mid"),
         (20.0, "bandwidth_control_W20.json", "strong")]


def sgn(x, d=2):
    """Signed fixed-point, with -0.00 normalised to +0.00."""
    return f"{float(x) + 0.0:+.{d}f}".replace("-0.00", "+0.00")


# corr(<F>, B) needs five decimals, not two: ER, BA and SBM all round to -1.00
# at two, and Caveman to +1.00, so four distinct coefficients print as one number
# and the near-unit ones read as exact unity.  Five is the least precision that
# separates every class (the fourth decimal still gives Caveman +1.0000).
CORR_D = 5


def floor_at(x, d):
    """Round down at d decimals.  For a quantity the text uses as a LOWER bound:
    symmetric rounding of 0.876053 gives 0.88, which is above the value it bounds."""
    return f"{math.floor(float(x) * 10 ** d) / 10 ** d:.{d}f}"


def ceil_at(x, d):
    """Round up at d decimals, for a quantity used as an UPPER bound."""
    return f"{math.ceil(float(x) * 10 ** d) / 10 ** d:.{d}f}"


def clv_macros():
    """Macros for the Chung--Lu--Vu branch classification (finding R-C12).

    The manuscript states the result in two branches separated by a factor log N:
    lambda_max ~ <k^2>/<k> requires rho > log N, lambda_max ~ sqrt(k_max) requires
    rho < 1/log N, with rho = (<k^2>/<k>)/sqrt(k_max), and between them lies a window
    in which NEITHER is asserted.  This emits rho per ensemble and the verdicts.

    rho itself is the primary macro, deliberately.  The exact CLV margin convention
    (log n vs log^2 n) could not be verified against the paper -- it is not in the
    local repository -- so the classification uses the margin as Sec. 4.3 states it,
    and quoting rho lets a reader re-derive any verdict under another convention.
    That matters here rather than hypothetically: under log10 instead of natural log,
    ER, SBM and Caveman all flip to the ratio branch for a majority of draws.

    These numbers come from a FRESH SEEDED DRAW of the bandwidth-control design, not
    from the graphs behind Table 3, whose topologies predate the 2026-08-03 seeding
    fix and cannot be regenerated (run.py:126-138).  Hence the separate \\Clv prefix:
    a reader must not be able to mistake them for the \\Bw sample.
    """
    if not os.path.exists(CLV):
        raise SystemExit(f"missing {CLV} -- run "
                         f"experiments/2026-08-04_clv_branch_classification/code/"
                         f"clv_branch.py --all first")
    d = json.load(open(CLV))
    b1, b2, b3 = d["block1"], d["block2"], d["block3"]
    m = {"ClvN": str(b1["N"]), "ClvNg": str(b1["n_graphs"]),
         "ClvMargin": f"{b1['margin_ln']:.2f}"}

    # ---- block 1: the classification at the paper's own design ----
    rho_mean, window_classes = {}, []
    for c, r in b1["classes"].items():
        t = TAG[c]
        m[f"ClvRatio{t}"] = f"{r['rho']['mean']:.2f}"
        m[f"ClvDtilde{t}"] = f"{r['d_tilde']['mean']:.1f}"
        m[f"ClvKmax{t}"] = f"{r['k_max']['mean']:.0f}"
        rho_mean[t] = float(r["rho"]["mean"])
        counts = r["verdict_counts_ln"]
        if set(counts) == {"window"}:            # every draw in the window
            window_classes.append(t)
        else:                                    # straddles: quote the count, not a label
            m[f"ClvOnRatio{t}"] = str(counts.get("ratio", 0))
            m[f"ClvRatio{t}min"] = f"{r['rho']['min']:.2f}"
            m[f"ClvRatio{t}max"] = f"{r['rho']['max']:.1f}"
    # Spelled out, not a numeral: this count is only ever read in prose, next to "the
    # five ensembles", and "in 4 of the five" mixes the two conventions in one clause.
    WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    m["ClvNwindow"] = WORD.get(len(window_classes), str(len(window_classes)))
    # Range over the classes that lie ENTIRELY in the window.  Directional rounding,
    # as elsewhere in this file: a stated range must enclose what it reports.
    win = [rho_mean[t] for t in window_classes]
    m["ClvRatioWinMin"] = floor_at(min(win), 2)
    m["ClvRatioWinMax"] = ceil_at(max(win), 2)

    # ---- block 2: direction of travel, at matched mean degree ----
    ba = b2["classes"]["Barabási-Albert"]
    lo, hi = str(min(b2["sizes"])), str(max(b2["sizes"]))
    m["ClvNtrendlo"], m["ClvNtrendhi"] = lo, hi
    m["ClvBArhoLo"] = f"{ba[lo]['rho']['mean']:.2f}"
    m["ClvBArhoHi"] = f"{ba[hi]['rho']['mean']:.2f}"
    m["ClvBAdtHi"] = f"{ba[hi]['d_tilde']['mean']:.1f}"
    m["ClvBAsqkmHi"] = f"{ba[hi]['sqrt_k_max']['mean']:.1f}"

    # ---- block 3: what the measurement says where the asymptotic says nothing ----
    dev_dt = {TAG[c]: abs(r["rel_dev_d_tilde"]["mean"]) * 100
              for c, r in b3["classes"].items()}
    dev_sq = {TAG[c]: abs(r["rel_dev_sqrt_k_max"]["mean"]) * 100
              for c, r in b3["classes"].items()}
    for t, v in dev_dt.items():
        m[f"ClvLamdev{t}"] = ceil_at(v, 1)
    m["ClvLamdevmax"] = ceil_at(max(dev_dt.values()), 1)      # "to within X%" -> upper
    m["ClvLamdevSqkmmin"] = floor_at(min(dev_sq.values()), 0)  # "off by X% or more"
    # Degree heterogeneity, which is what makes BA the informative case: on a regular
    # graph <k^2>/<k> = <k> = lambda_max identically, so agreement in the near-regular
    # ensembles largely restates regularity and carries little evidential weight.
    hb = b1["classes"]["Barabási-Albert"]
    m["ClvBAhet"] = f"{hb['k_max']['mean'] / hb['k_mean']['mean']:.1f}"

    # Bounds must enclose what they bound (same guard as the bandwidth block).
    if not (float(m["ClvRatioWinMin"]) <= min(win) <= max(win)
            <= float(m["ClvRatioWinMax"])):
        raise SystemExit(f"CLV bound violation: window rho range {min(win)!r}..."
                         f"{max(win)!r} outside [{m['ClvRatioWinMin']}, "
                         f"{m['ClvRatioWinMax']}]")
    if float(m["ClvLamdevmax"]) < max(dev_dt.values()):
        raise SystemExit("CLV bound violation: ClvLamdevmax is below the measured max")
    if float(m["ClvLamdevSqkmmin"]) > min(dev_sq.values()):
        raise SystemExit("CLV bound violation: ClvLamdevSqkmmin is above the measured min")
    return m


def coll_macros():
    """Tolerance and VIF of the triangle density T against the controls (finding R-S2).

    These are the last two columns of the collinearity table.  They were transcribed by
    hand from an interactive session until 2026-08-04 and existed in no result file; the
    campaign experiments/2026-08-04_triangle_tolerance recomputes them from the
    per-graph vectors that produced the FIRST four columns of that same table, so the
    whole row now has one provenance.

    The formatting decisions live in the campaign's tolerance_T.py (fmt_tol/fmt_vif) and
    are read from the JSON rather than re-derived here.  That is deliberate: the display
    convention for a VIF that spans 2.6 to 3e5 is part of the analysis -- it decides
    where a third significant figure stops being meaningful -- so it belongs next to the
    computation, not in the emitter.  This function's job is to check, not to round.
    """
    if not os.path.exists(COLL):
        raise SystemExit(f"missing {COLL} -- run "
                         f"experiments/2026-08-04_triangle_tolerance/code/"
                         f"tolerance_T.py first")
    d = json.load(open(COLL))
    m = {}
    for c, r in d["classes"].items():
        t = TAG[c]
        m[f"CollTol{t}"] = r["display_tolerance"]
        m[f"CollVifT{t}"] = r["display_vif_T"]

        # The two columns are reciprocals, and the table prints them side by side, so a
        # reader can check one against the other by eye.  Verify that the ROUNDED pair
        # is still consistent to the precision printed -- rounding 8.6e-4 to 0.001 and
        # 1162.7 to 1163 must not produce a row that fails its own arithmetic.
        tol, vif = r["tolerance"], r["vif_T"]
        if abs(tol * vif - 1.0) > 1e-9 and not r["tolerance_floored"]:
            raise SystemExit(f"Coll bound violation: {t} tolerance*VIF = {tol * vif!r}, "
                             f"not 1 -- the two columns are not reciprocals")
        # A floored value is a lower bound; it must be printed as one, never as a number.
        if r["tolerance_floored"] and "<" not in m[f"CollVifT{t}"] \
                and ">" not in m[f"CollVifT{t}"]:
            raise SystemExit(f"Coll bound violation: {t} VIF is at the precision floor "
                             f"but prints as the estimate {m[f'CollVifT{t}']!r}")
    if len(m) != 10:
        raise SystemExit(f"expected 10 \\Coll macros, built {len(m)}")
    return m


def main():
    m = {}
    # raw floats per class, one entry per W.  The bounds below are derived from
    # these and never from the formatted strings in m.
    corr_raw = {}

    for W, fname, suf in SWEEP:
        path = os.path.join(RES, fname)
        if not os.path.exists(path):
            raise SystemExit(f"missing {path} -- run run_bandwidth_control.py first")
        d = json.load(open(path))
        if abs(float(d["W0"]) - W) > 1e-9:
            raise SystemExit(f"{fname}: expected W0={W}, found {d['W0']}")

        m[f"BwW{suf}"] = f"{W:g}"
        m[f"BwN{suf}"] = str(d["N"])
        m[f"BwNg{suf}"] = str(d["n_graphs"])

        for c in ORDER:
            if c not in d["classes"]:
                continue
            v, t = d["classes"][c], TAG[c]
            # collinearity of mean curvature with the measured bandwidth
            m[f"BwcorrFB{t}{suf}"] = sgn(v["corr_F_B"], CORR_D)
            corr_raw.setdefault(t, []).append(float(v["corr_F_B"]))
            # triangle signal beyond degree only, and beyond degree AND bandwidth
            m[f"BwTdeg{t}{suf}"] = sgn(v["partial_T_ipr_given_k_k2"])
            m[f"BwTdegB{t}{suf}"] = sgn(v["partial_T_ipr_given_k_k2_B"])
            # curvature itself, raw and under the two controls
            m[f"BwrawF{t}{suf}"] = sgn(v["raw_r_F_ipr"])
            m[f"BwFdegB{t}{suf}"] = sgn(v["partial_F_ipr_given_k_k2_B"])
            m[f"BwBmean{t}{suf}"] = f"{v['B_mean']:.1f}"

    # The curvature-bandwidth collinearity is structural: both quantities are
    # properties of the graph, so it barely moves with W.  Quote the weakest
    # case (|r| smallest over all classes and all W) as the conservative bound.
    #
    # These come from the raw floats, never from the formatted strings above.
    # Reading the strings back is what printed absmin as 0.88 while the measured
    # minimum was 0.87605 -- a bound tighter than the measurement, asserted in
    # four places in the manuscript.  The rounding is directional for the same
    # reason: a lower bound floors, an upper bound ceils.
    flat = [abs(c) for cs in corr_raw.values() for c in cs]
    lo, hi = min(flat), max(flat)
    # absmin reads in the abstract, where three decimals carry the point and
    # five would not; absmax matches the table precision.
    m["BwcorrFBabsmin"] = floor_at(lo, 3)
    m["BwcorrFBabsmax"] = ceil_at(hi, CORR_D)
    # Largest movement of |r| across the three disorder strengths, over all
    # classes.  The ensembles are redrawn at each W, so this bounds how much the
    # redraw moves a coefficient -- the claim that replaces the old "unchanged
    # to this precision", which held only while the precision was two decimals.
    m["BwcorrFBspreadmax"] = ceil_at(max(max(cs) - min(cs) for cs in corr_raw.values()), 3)

    if not float(m["BwcorrFBabsmin"]) <= lo <= hi <= float(m["BwcorrFBabsmax"]):
        raise SystemExit(
            f"bound violation: absmin={m['BwcorrFBabsmin']} min|r|={lo!r} "
            f"max|r|={hi!r} absmax={m['BwcorrFBabsmax']} -- the quoted bounds must "
            f"enclose the measured range"
        )

    m.update(clv_macros())
    m.update(coll_macros())

    lines = ["% Auto-generated by experiments/2026-06-21_localization_physics/code/bw_macros.py",
             "% Bandwidth-control numbers (single source of truth). Do not edit by hand.",
             "% Suffixes: weak = W 0.5, mid = W 4, strong = W 20.",
             "% \\Bw*  : bandwidth control, N=1000, archived UNSEEDED topologies.",
             "% \\Clv* : Chung--Lu--Vu branch classification (R-C12), a FRESH SEEDED draw",
             "%          of the same design -- a different sample, not the same graphs.",
             "%          Source: experiments/2026-08-04_clv_branch_classification/.",
             "% \\Coll*: tolerance and VIF of the triangle density T against the controls",
             "%          (R-S2), from the SEEDED re-analysis -- the same graphs that give",
             "%          the design VIFs in that table, and a third sample distinct from",
             "%          both \\Bw and \\Clv.",
             "%          Source: experiments/2026-08-04_triangle_tolerance/.", ""]
    for k in sorted(m):
        lines.append(rf"\newcommand{{\{k}}}{{{m[k]}}}")
    open(OUT, "w").write("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({len(m)} macros)")

    print("\n  r(T, IPR | <k>, <k^2>, B)  --  the decisive table")
    print(f"  {'class':16s} {'W=0.5':>8s} {'W=4':>8s} {'W=20':>8s}   {'corr(F,B) @ W=0.5':>18s}")
    for c in ORDER:
        t = TAG[c]
        row = "  ".join(f"{m.get(f'BwTdegB{t}{s}', 'n/a'):>6s}" for _, _, s in SWEEP)
        print(f"  {c:16s} {row}   {m.get(f'BwcorrFB{t}weak', 'n/a'):>18s}")


if __name__ == "__main__":
    main()
