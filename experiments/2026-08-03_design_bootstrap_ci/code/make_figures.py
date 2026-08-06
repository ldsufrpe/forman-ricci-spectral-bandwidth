#!/usr/bin/env python3
"""
Manuscript-bound figures for the 2026-08-03 design/bootstrap campaign.

TWO figures, deliberately, not one per result:

  dr2_vs_n              R-B3 asks for it by name ("uma figura dR2_SBM contra N com
                        banda de erro"). It is the figure that decides the paper's
                        framing.
  topology_draw_spread  R-B9's claim is that the +0.44 vs +0.60 disagreement between
                        two campaigns is topology resampling, not contradiction. That
                        claim is far more convincing shown than asserted.

The other results (CI inflation per class, VIF/kappa per class) stay as TABLE rows fed
by results/aggregate.csv. They are per-class scalars and Tables 1-3 already exist;
plotting them would duplicate the tables rather than add anything.

STYLE — deliberate departure from references/figures_style.md, do not "fix" it:
the skill's canonical block is plt.style.use(['science','ieee']), but this manuscript
fixed its own convention first, in manuscript/make_paper_figures.py:48-58, with the
reason in the code: 'NOT ieee (that is the tiny/cramped look)'. It also pins one colour
per graph class. A new figure in the skill's style, sitting next to the paper's existing
figures in the same PDF, would read as a different document. Consistency inside the
manuscript wins; the palette is Okabe-Ito either way, so nothing colourblind-unsafe is
introduced. Source of truth for these constants: manuscript/make_paper_figures.py.

Run after topology_noise.py and dr2_scaling.py have produced their JSONs:
    python make_figures.py   (see ../../../requirements.txt for the environment)
"""
import json
import os
import shutil
import subprocess
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (registers the 'science' style)
from cycler import cycler

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figures")
# Reproducibility-release layout: workspace's manuscript/ has no counterpart here;
# the delivered figure lands in the release's top-level figures/ instead (adapted
# from "manuscript" for this export -- see README.md, "Reproducing the paper figures").
MS = os.path.join(HERE, "..", "..", "..", "figures")
EID = "2026-08-03_design_bootstrap_ci"

# Mirrors manuscript/make_paper_figures.py:37-38 — keep in sync by hand if the paper
# changes its palette. Okabe-Ito, colourblind-safe.
OK = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7"}


def style(figsize=(3.50, 2.625)):
    """Default is the CSF single-column size, 3.50 x 2.625 in (figures_style.md), which
    is right for experiment-local figures. MANUSCRIPT-BOUND figures must override it
    with a native width near 7 in: the paper submits single-column and includes every
    figure at width=\\linewidth, so a 3.5 in figure has to be blown up on the page and
    its labels come out about a third larger than the rest of the set (R-TA2).
    Everything else follows manuscript/make_paper_figures.py:63-73."""
    plt.style.use(["science"])  # NOT 'ieee' — see module docstring
    matplotlib.rcParams.update({
        "figure.figsize": figsize, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05, "text.usetex": True,
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "legend.fontsize": 9, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "lines.markersize": 5,
        "axes.prop_cycle": cycler(color=[OK["blue"], OK["orange"], OK["green"],
                                         OK["verm"], OK["purple"]]),
    })


def save(fig, stem, manuscript_name=None):
    """Write the experiment-local artifact, and optionally the manuscript-bound copy.

    manuscript_name is the DELIVERED filename, and its index must be the number the
    compiled paper prints (naming contract of
    experiments/2026-08-04_figure_numbering_sizing). Emitting it here rather than
    copying by hand is the point: a hand copy is what let the delivered name drift from
    the printed number in the first place (R-B21).
    """
    pdf = os.path.join(FIG, f"{stem}.pdf")
    fig.savefig(pdf)
    # The paper's own script also emits a PNG companion; mirror that, but do not fail
    # the run if pdftocairo is unavailable — the PDF is the manuscript artifact.
    try:
        subprocess.run(["pdftocairo", "-png", "-r", "200", "-singlefile", pdf,
                        os.path.join(FIG, stem)], check=True)
        extra = "{pdf,png}"
    except (OSError, subprocess.CalledProcessError):
        extra = "pdf only (pdftocairo unavailable)"
    plt.close(fig)
    print(f"  -> {stem}.{extra}")

    if manuscript_name:
        dest = os.path.join(MS, f"{manuscript_name}.pdf")
        shutil.copyfile(pdf, dest)
        png = os.path.join(FIG, f"{stem}.png")
        if os.path.exists(png):
            shutil.copyfile(png, os.path.join(MS, f"{manuscript_name}.png"))
        print(f"  -> figures/{manuscript_name}.pdf (delivered name)")


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        print(f"MISSING: results/{name} — run the campaign that produces it first.")
        return None
    with open(p) as f:
        return json.load(f)


manifest = {}


# --- Figure 1 — dR2 of the triangle term against N (R-B3) ---------------------
def fig_dr2_vs_n():
    d = load("dr2_scaling.json")
    if d is None:
        return False
    # Manuscript-bound (Figure 6) — see style() docstring. figsize is NOT the delivered
    # size: bbox_inches="tight" crops to content, and this figure has narrow tick labels,
    # so it loses ~0.95 in. 7.9 lands at ~6.97 in native, matching Figures 4 and 5.
    style((7.9, 3.2))
    fig, ax = plt.subplots()

    series = [("matched", "degree-matched", OK["blue"], "o", "-"),
              ("unmatched", "unmatched", OK["orange"], "s", "--")]
    any_nonpositive = False
    min_lo = float("inf")
    for key, label, colour, marker, ls in series:
        cells = sorted(d.get(key, []), key=lambda c: c["N"])
        if not cells:
            continue
        N = np.array([c["N"] for c in cells], dtype=float)
        y = np.array([c["dR2"] for c in cells], dtype=float)
        lo = np.array([c["ci95"][0] for c in cells], dtype=float)
        hi = np.array([c["ci95"][1] for c in cells], dtype=float)
        if np.any(lo <= 0):
            any_nonpositive = True
        min_lo = min(min_lo, float(np.min(lo)))
        ax.plot(N, y, marker=marker, linestyle=ls, color=colour, label=label)
        ax.fill_between(N, lo, hi, color=colour, alpha=0.18, linewidth=0)

    # The meaningful reference here is zero, not a prior value: the question R-B3 asks
    # is whether the band still excludes zero as N grows. NOTE the archived 0.213 ->
    # 0.023 decay quoted in the review note is at W=0.5; this campaign runs at W=20, so
    # those numbers must NOT be drawn on these axes.
    ax.axhline(0.0, color=OK["black"], linewidth=0.8, linestyle=":", zorder=1)

    ax.set_xscale("log")
    ax.set_xlabel(r"Graph size $N$")
    ax.set_ylabel(r"$\Delta R^2$ (triangle term)")
    ax.set_xticks([c["N"] for c in sorted(d.get("matched", []), key=lambda c: c["N"])])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    # A log axis also emits LABELLED minor ticks (6x10^2, 3x10^3). Against the explicit
    # major ticks above they collide into unreadable strings ("5006x10^2"). Silence the
    # minor labels; keep the minor tick marks themselves for the log grid.
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc="upper right")
    ax.grid(True, which="both", linewidth=0.3, alpha=0.4)
    save(fig, f"{EID}_dr2_vs_n", manuscript_name="figure_4_dr2_scaling")

    manifest["dr2_vs_n"] = {
        "delivered_as": "figures/figure_4_dr2_scaling.pdf (main text, Figure 4)",
        "elements": [
            {"artist": "line + filled circles", "encodes": "dR2 of the triangle term, degree-matched design (primary)",
             "visual": f"solid line, circle markers, {OK['blue']} (Okabe-Ito blue)", "panel": "all"},
            {"artist": "shaded band around the degree-matched line", "encodes": "95% bootstrap CI of dR2",
             "visual": f"{OK['blue']} fill, alpha 0.18, no edge", "panel": "all"},
            {"artist": "dashed line + square markers", "encodes": "dR2, unmatched design (comparison with the archive)",
             "visual": f"dashed line, square markers, {OK['orange']} (Okabe-Ito orange)", "panel": "all"},
            {"artist": "shaded band around the unmatched line", "encodes": "95% bootstrap CI of dR2",
             "visual": f"{OK['orange']} fill, alpha 0.18, no edge", "panel": "all"},
            {"artist": "horizontal reference line", "encodes": "dR2 = 0, the no-effect level",
             "visual": "black dotted, 0.8 pt", "panel": "all"},
        ],
        "axes": {"x": "graph size N (dimensionless)", "y": "dR2, incremental coefficient of determination of the triangle term (dimensionless)",
                 "xscale": "log", "yscale": "linear"},
        "params": {"graph_class": d.get("class"), "W": d.get("W"),
                   "B_bootstrap": d.get("B_bootstrap"),
                   "n_graphs_by_N": {str(c["N"]): c["n"] for c in d.get("matched", [])},
                   "primary_design": d.get("primary")},
        "reference_lines": ["dR2 = 0 (black dotted) — the level the CI band must exclude for the effect to hold"],
        "normalization": "none; dR2 is already a variance ratio",
        "yscale_note": (
            "linear, not log: at least one CI lower bound is <= 0, so log is impossible"
            if any_nonpositive else
            "linear, not log. Every CI lower bound is strictly positive (smallest "
            f"{min_lo:.2g}), so a log axis is technically possible, and it was rejected on "
            "purpose: it would place a bound of order 1e-5 an unbounded distance from "
            "zero, reading as strong evidence of a positive effect. For a variance ratio "
            "that bound is numerically indistinguishable from zero, and the question the "
            "figure answers is exactly whether dR2 differs from zero."),
    }
    return True


# --- Figure 2 — spread across topology draws (R-B9) ---------------------------
def fig_topology_spread():
    d = load("topology_noise.json")
    if d is None:
        return False
    style()
    fig, ax = plt.subplots()

    draws = d.get("draws", [])
    # Each draw dict also carries scalar bookkeeping keys (e.g. topo_seed) alongside the
    # per-configuration results. Keep only the dict-valued ones, or the scalar becomes a
    # phantom series: an empty plot call that still claims a legend entry and a colour.
    cfgs = [k for k, v in (draws[0].items() if draws else []) if isinstance(v, dict)]
    colours = [OK["blue"], OK["orange"], OK["green"], OK["verm"], OK["purple"]]
    markers = ["o", "s", "^", "D", "v"]
    for i, cfg in enumerate(cfgs):
        y = [dr[cfg].get("partial_F_ipr_given_k_k2") for dr in draws
             if isinstance(dr.get(cfg), dict)]
        ax.plot(range(len(y)), y, marker=markers[i % len(markers)], linestyle="none",
                color=colours[i % len(colours)], label=cfg.replace("_", r"\_"))

    # The two published values are the whole point of the comparison: if the draw
    # scatter covers the interval between them, the campaigns never disagreed.
    pub = d.get("published") or {}
    for j, (name, val) in enumerate(sorted(pub.items(), key=lambda kv: kv[1])):
        ax.axhline(val, color=OK["black"], linewidth=0.8,
                   linestyle="--" if j == 0 else "-.",
                   label=f"published {val:+.3f}")

    ax.set_xlabel("Independent topology draw")
    ax.set_ylabel(r"$r(\langle F\rangle,\langle \mathrm{IPR}\rangle \mid \langle k\rangle,\langle k^2\rangle)$")
    # Six entries over a full-width scatter leave no empty corner: loc="best" put the box
    # on top of the points. figures_style.md forbids relying on it for manuscript figures.
    # Park the legend below the axes instead; bbox_inches="tight" keeps it in the crop.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=7,
              frameon=False, handletextpad=0.4, columnspacing=1.2)
    ax.grid(True, which="both", linewidth=0.3, alpha=0.4)
    save(fig, f"{EID}_topology_draw_spread")

    manifest["topology_draw_spread"] = {
        "elements": [
            {"artist": f"scatter, one series per campaign configuration ({len(cfgs)} series)",
             "encodes": "partial correlation r(F,IPR | k,k2) recomputed on each independent topology draw",
             "visual": "Okabe-Ito blue/orange/green/vermillion in order, markers o/s/^/D, no connecting line",
             "panel": "all"},
        ] + [
            {"artist": "horizontal reference line", "encodes": f"published value, {name}",
             "visual": "black dashed" if j == 0 else "black dash-dot", "panel": "all"}
            for j, (name, val) in enumerate(sorted(pub.items(), key=lambda kv: kv[1]))
        ],
        "axes": {"x": "index of the independent topology draw (dimensionless, arbitrary order)",
                 "y": "partial correlation r(<F>,<IPR> | <k>,<k2>) (dimensionless, in [-1,1])",
                 "xscale": "linear", "yscale": "linear"},
        "params": {"graph_class": d.get("class"), "N": d.get("N"), "W": d.get("W"),
                   "R_draws": d.get("R_draws"), "n_graphs": d.get("n_graphs"),
                   "published_values": pub},
        "reference_lines": [f"published {name} = {val:+.4f} ({'dashed' if j == 0 else 'dash-dot'})"
                            for j, (name, val) in enumerate(sorted(pub.items(), key=lambda kv: kv[1]))],
        "normalization": "none",
    }
    return True


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    ok = [fig_dr2_vs_n(), fig_topology_spread()]
    if not all(ok):
        print("\nINCOMPLETE — some inputs are missing; no manifest written.")
        sys.exit(1)
    with open(os.path.join(FIG, "figure_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"  -> figure_manifest.json ({len(manifest)} figures)")
