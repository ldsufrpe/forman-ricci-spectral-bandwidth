#!/usr/bin/env python3
"""The one Supplementary-bound figure of this campaign: the specification curve.

5 rows (classes) x 3 columns (W). In each panel: x = S1..S9 (the nine control
specifications fixed in plan.md), y = partial r(T, <IPR> | controls) with its clustered
95% bootstrap interval; filled marker if the tolerance of T is >= 0.1, open marker if
< 0.1 (residual not identified by the paper's threshold); dotted zero line; shared y
range [-1, 1]. S1 is the published specification; it is NOT highlighted, because no
specification is principal (author decision D2).

The isolated predictors and the W/B test stay as tables (results/aggregate.csv); LaTeX
tables and macros are built later (S4), not here.

STYLE follows manuscript/make_paper_figures.py (science style, not ieee; usetex; one
Okabe-Ito colour per class) rather than the skill's default block, so the figure reads
as part of the same document. Native width 7.0 in, the manuscript's convention for
figures included at width=\\linewidth (review note R-TA2).

Writes figures/<EID>_spec_curve.{pdf,png} and figures/figure_manifest.json.
Run after spec_curve.py:  ../../../.venv/bin/python make_figures.py
"""
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scienceplots  # noqa: E402,F401
from cycler import cycler  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DESCRIPTOR = "spec_curve"
STEM = f"{C.EXPERIMENT_ID}_{DESCRIPTOR}"
FIGSIZE = (7.0, 7.6)

# manuscript/make_paper_figures.py:37-44
OK = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7"}
CLASS_COLOR = {"Erdős-Rényi": OK["blue"], "Barabási-Albert": OK["orange"],
               "SBM": OK["green"], "Caveman": OK["verm"], "Watts-Strogatz": OK["purple"]}
CLASS_SHORT = {"Erdős-Rényi": "ER", "Barabási-Albert": "BA", "SBM": "SBM",
               "Caveman": "Caveman", "Watts-Strogatz": "WS"}


def style():
    plt.style.use(["science"])  # NOT 'ieee', as in manuscript/make_paper_figures.py
    matplotlib.rcParams.update({
        "figure.figsize": FIGSIZE, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05, "text.usetex": True,
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "legend.fontsize": 9, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "lines.markersize": 5,
        "axes.prop_cycle": cycler(color=[OK["blue"], OK["orange"], OK["green"],
                                         OK["verm"], OK["purple"]]),
    })


def main():
    with open(os.path.join(C.RES, "spec_curve.json"), encoding="utf-8") as f:
        sc = json.load(f)
    style()
    fig, axes = plt.subplots(len(C.CLASSES), len(C.W_LIST), sharex=True, sharey=True)
    x = np.arange(1, len(C.SPEC_IDS) + 1)
    for i, cls in enumerate(C.CLASSES):
        crec = sc["classes"][cls]
        col = CLASS_COLOR[cls]
        for j, W in enumerate(C.W_LIST):
            ax = axes[i, j]
            ax.axhline(0.0, color=OK["black"], linestyle=":", linewidth=0.8, zorder=1)
            for xi, s in zip(x, C.SPEC_IDS):
                cell = crec["specs"][s]["perW"][str(W)]
                tol = crec["specs"][s]["tolerance_T"]
                lo, hi = cell["ci_clustered"]
                r = cell["r"]
                filled = tol >= C.TOL_MIN
                ax.errorbar(xi, r, yerr=[[r - lo], [hi - r]], fmt="none", ecolor=col,
                            elinewidth=0.9, capsize=1.8, zorder=2)
                ax.plot(xi, r, marker="o", linestyle="none", markersize=4.5,
                        markeredgecolor=col, markeredgewidth=0.9,
                        markerfacecolor=col if filled else "white", zorder=3)
            ax.set_ylim(-1.05, 1.05)
            ax.set_xlim(0.4, len(C.SPEC_IDS) + 0.6)
            ax.set_xticks(x)
            ax.set_xticklabels([s for s in C.SPEC_IDS], rotation=90)
            ax.minorticks_off()
            if i == 0:
                ax.set_title(rf"$W = {W:g}$")
            if j == 0:
                ax.set_ylabel(CLASS_SHORT[cls])
    fig.supylabel(r"partial $r(T, \langle\mathrm{IPR}\rangle \mid \mathrm{controls})$",
                  x=0.0)
    fig.supxlabel("control specification", y=0.0)
    fig.tight_layout()
    os.makedirs(C.FIG, exist_ok=True)
    pdf = os.path.join(C.FIG, STEM + ".pdf")
    fig.savefig(pdf)
    plt.close(fig)
    # PNG companion rasterized from the PDF, as design_bootstrap_ci/code/make_figures.py
    # does: with text.usetex, matplotlib's own PNG path needs dvipng, absent on this
    # host (first run failed on it, logged). The PDF is the manuscript artifact.
    try:
        subprocess.run(["pdftocairo", "-png", "-r", "200", "-singlefile", pdf,
                        os.path.join(C.FIG, STEM)], check=True)
    except (OSError, subprocess.CalledProcessError):
        print("PNG companion not written (pdftocairo unavailable); PDF only")

    manifest = {DESCRIPTOR: {
        "panels": [f"row {i + 1}: {CLASS_SHORT[c]}; columns: W = 0.5, 4, 20 (left to right)"
                   for i, c in enumerate(C.CLASSES)],
        "elements": [
            {"artist": "circle marker, one per specification per panel (9 per panel)",
             "encodes": "partial r(T, <IPR> | controls) for that specification, class and W",
             "visual": "colour per class (ER #0072B2, BA #E69F00, SBM #009E73, "
                       "Caveman #D55E00, WS #CC79A7); filled if tolerance of T >= 0.1, "
                       "white face if tolerance < 0.1",
             "panel": "all"},
            {"artist": "vertical error bar with caps on each marker",
             "encodes": "clustered 95% percentile bootstrap interval, 2000 resamples "
                        "(design points: ER 120, BA 6, SBM 120, Caveman 13, WS 3)",
             "visual": "same colour as the marker, 0.9 pt",
             "panel": "all"},
            {"artist": "horizontal reference line",
             "encodes": "r = 0",
             "visual": "black dotted, 0.8 pt",
             "panel": "all"},
            {"artist": "column titles", "encodes": "disorder strength W = 0.5, 4, 20",
             "visual": "text above the top row", "panel": "top row"},
            {"artist": "row labels (y-axis label of the left column)",
             "encodes": "graph class: ER, BA, SBM, Caveman, WS",
             "visual": "text", "panel": "left column"},
            {"artist": "x tick labels S1..S9",
             "encodes": "control specification ids; S1 = published {<k>, <k2>, B}; "
                        "S2 {<k>, <k>^2, B}; S3 {<k2>/<k>}; S4 {<k2>/<k>, B}; "
                        "S5 {<k>, <k2>/<k>, B}; S6 {B, B^2}; "
                        "S7 {<k2>/<k>, (<k2>/<k>)^2, B}; S8 {B, B^2, B^3}; S9 {1/B^2}",
             "visual": "rotated 90 degrees, bottom row only (shared x)", "panel": "bottom row"},
        ],
        "axes": {"x": "control specification (categorical, S1..S9)",
                 "y": "partial correlation r(T, <IPR> | controls) (dimensionless)",
                 "xscale": "categorical", "yscale": "linear"},
        "params": {"N": C.N, "n_graphs_per_class": C.NG, "W": C.W_LIST,
                   "B_bootstrap": C.B_BOOT, "seed_clustered": C.SEED_CLU,
                   "tolerance_threshold": C.TOL_MIN, "y_range": [-1.05, 1.05],
                   "figsize_in": list(FIGSIZE)},
        "reference_lines": ["r = 0 (black dotted)"],
        "normalization": "none; partial correlations are dimensionless",
        "highlight_note": "S1 (published) is deliberately not highlighted: no "
                          "specification is principal (D2)",
    }}
    with open(os.path.join(C.FIG, "figure_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"wrote {os.path.relpath(pdf, C.HERE)} and figures/figure_manifest.json")


if __name__ == "__main__":
    main()
