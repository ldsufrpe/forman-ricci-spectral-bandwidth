#!/usr/bin/env python3
"""
Build the FINAL paper figures in one consistent HYBRID style:
big + vivid + large fonts (the readable "recodigo" feel) BUT vectorial PDF,
no baked-in "Figure N:" title, Okabe-Ito colorblind-safe palette.

Source of truth assembled from three experiments:
  correlation, transitions   <- experiments/2026-03-03_frc_ipr_localization
  degree control             <- experiments/2026-06-20_baseline_partial_control
  bandwidth, disorder ladder <- experiments/2026-06-21_localization_physics

NAMING CONTRACT (experiments/2026-08-04_figure_numbering_sizing): the index in each
delivered filename is the number the compiled document PRINTS, and main-text figures
(figure_N_) never share an index with supplementary ones (figure_SN_). Renaming a
figure here without moving its \\includegraphics in main.tex/supplementary.tex breaks that
contract, which is the defect review note R-B21 raised.

Outputs (figures/, drop-in):
  figure_1_correlation.{pdf,png}        -> main text, Figure 1
  figure_2_disorder_crossover.{pdf,png} -> main text, Figure 2
  figure_3_bandwidth.{pdf,png}          -> main text, Figure 3
  figure_S1_transitions.{pdf,png}       -> supplementary, Figure S1
  figure_S5_degree_control.{pdf,png}    -> supplementary, Figure S5
The concept figure is built by make_figure1.py and now ships as supplementary Figure S4.
Figure 4 (dR^2 scaling) is built by experiments/2026-08-03_design_bootstrap_ci.

RENUMBERED 2026-08-04 (bandwidth reframing): the concept and degree-control figures
moved to the Supplementary Material, so the four surviving main-text figures shifted
down and the two movers took S4/S5, which leaves S1-S3 in place.

SIZING: manuscript-bound figures are built at a native width near 7 in, so that at
width=\\linewidth every figure in the set renders its labels at the same scale. The
font sizes in style() are identical for every figure, so native width is the only
lever on apparent label size. Do not ship a figure at ~3.5 in and compensate with
width=0.62\\linewidth: that magnifies its labels by about a third (review note R-TA2).

Run: python make_paper_figures.py   (see ../requirements.txt for the environment)
"""
import json
import os
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401
from cycler import cycler
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..", "experiments")
R_CORR = os.path.join(EXP, "2026-03-03_frc_ipr_localization", "results")
R_CTRL = os.path.join(EXP, "2026-06-20_baseline_partial_control", "results")
R_BW = os.path.join(EXP, "2026-06-21_localization_physics", "results")

OK = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7"}

CLASS_COLOR = {
    "Erdős-Rényi": OK["blue"], "Barabási-Albert": OK["orange"], "SBM": OK["green"],
    "Caveman": OK["verm"], "Watts-Strogatz": OK["purple"],
}
CLASS_SHORT = {"Erdős-Rényi": "ER", "Barabási-Albert": "BA", "SBM": "SBM",
               "Caveman": "Caveman", "Watts-Strogatz": "WS"}


def style(figsize):
    plt.style.use(["science"])  # NOT 'ieee' (that is the tiny/cramped look)
    matplotlib.rcParams.update({
        "figure.figsize": figsize, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05, "text.usetex": True,
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "legend.fontsize": 9, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "lines.markersize": 5,
        "axes.prop_cycle": cycler(color=[OK["blue"], OK["orange"], OK["green"],
                                         OK["verm"], OK["purple"]]),
    })


def save(fig, stem):
    pdf = os.path.join(HERE, f"{stem}.pdf")
    fig.savefig(pdf)
    subprocess.run(["pdftocairo", "-png", "-r", "200", "-singlefile", pdf,
                    os.path.join(HERE, stem)], check=True)
    plt.close(fig)
    print(f"  -> {stem}.{{pdf,png}}")


def jload(d, name):
    with open(os.path.join(d, name)) as f:
        return json.load(f)


# ---------------------------------------------------------------- Fig 2
def fig2():
    # Source: the SAME seeded within-class N=1000 run as Table 1 (so the per-panel
    # r/rho match the table exactly). frc_mean/ipr are per-realization arrays.
    style((7.2, 4.8))
    order = ["Erdős-Rényi", "Barabási-Albert", "SBM", "Caveman", "Watts-Strogatz"]
    corr = {}
    for cls in order:
        j = jload(R_CTRL, f"withinclass_{cls}_n1000.json")
        corr[cls] = {"frc": j["data"]["frc_mean"], "ipr": j["data"]["ipr"],
                     "r": j["analysis"]["pearson_frc_ipr"],
                     "rho": j["analysis"]["spearman_frc_ipr"]}
    fig, axes = plt.subplots(2, 3)
    ax = axes.flatten()
    for i, cls in enumerate(order):
        d = corr[cls]
        frc = np.array(d["frc"]); ipr = np.array(d["ipr"])
        r = d["r"]; rho = d["rho"]
        ax[i].scatter(frc, ipr, s=14, alpha=0.4, c=CLASS_COLOR[cls],
                      edgecolors="none", rasterized=True)
        ax[i].set_title(rf"{CLASS_SHORT[cls]}: $r={r:+.2f}$, $\rho={rho:+.2f}$")
        ax[i].set_xlabel(r"$\langle F\rangle$")
        ax[i].set_ylabel(r"$\langle\mathrm{IPR}\rangle$")
    fig.delaxes(ax[5])  # panel (f) summary removed (redundant with Table 1 r/rho)
    fig.tight_layout()
    save(fig, "figure_1_correlation")


# ------------------------------------------------ Fig S1 (supplementary: transitions)
def fig3():
    style((7.2, 3.1))
    ws100 = jload(R_CORR, "ws_results_n_nodes_100_realizations_1000.json")
    ws1000 = jload(R_CORR, "ws_results_n_nodes_1000_realizations_1000.json")
    d100 = jload(R_CORR, "disorder_results_n_nodes_100_realizations_1000.json")
    d1000 = jload(R_CORR, "disorder_results_n_nodes_1000_realizations_1000.json")
    fig, (axa, axb) = plt.subplots(1, 2)

    # (a) WS transition
    axa.axvspan(-0.02, 0.05, color=OK["sky"], alpha=0.12)
    axa.axhline(0, color="k", lw=0.7, ls="--", alpha=0.5)
    axa.plot([d["p_rewire"] for d in ws100], [d["r"] for d in ws100],
             "o-", color=OK["purple"], lw=2, ms=6, label=r"$N=100$")
    axa.plot([d["p_rewire"] for d in ws1000], [d["r"] for d in ws1000],
             "s-", color=OK["verm"], lw=2, ms=6, label=r"$N=1000$")
    axa.set_xlabel(r"Rewiring probability $p$")
    axa.set_ylabel(r"$r(\langle F\rangle,\langle\mathrm{IPR}\rangle)$")
    axa.set_title(r"(a) Watts--Strogatz: regular $\to$ small-world")
    axa.legend(loc="lower right")

    # (b) disorder
    axb.axhline(0, color="k", lw=0.7, ls="--", alpha=0.5)
    for dat, n, mk, ls in [(d100, "100", "o", "-"), (d1000, "1000", "s", "--")]:
        axb.semilogx([e["W"] for e in dat["Erdős-Rényi"]],
                     [e["r"] for e in dat["Erdős-Rényi"]], mk + ls,
                     color=OK["blue"], lw=1.8, ms=6, label=rf"ER, $N={n}$")
        axb.semilogx([e["W"] for e in dat["Caveman"]],
                     [e["r"] for e in dat["Caveman"]], mk + ls,
                     color=OK["verm"], lw=1.8, ms=6, label=rf"Caveman, $N={n}$")
    axb.set_xlabel(r"Disorder strength $W$")
    axb.set_ylabel(r"$r(\langle F\rangle,\langle\mathrm{IPR}\rangle)$")
    axb.set_title(r"(b) Disorder dependence")
    axb.set_ylim(-0.92, 1.10)
    axb.legend(loc="lower left", ncol=1, fontsize=7, labelspacing=0.25,
               handlelength=1.4, borderpad=0.3, framealpha=0.9)
    fig.tight_layout()
    save(fig, "figure_S1_transitions")


# --------------------------------- Fig 3 (main text: consolidated degree control)
def fig_degree_control():
    """Merge the old predictor-bar figure + the old partial-collapse figure (dR^2) into
    one 3-panel degree-control figure. Drops the old scatter panel (redundant with the
    correlation figure). The two superseded generators were removed on 2026-08-04; they
    were shipping figure_4_comparison and figure_5_partial_control, which no .tex on the
    build path included and which collided with this figure on index 4."""
    style((7.2, 2.6))
    a100 = jload(R_CTRL, "mixA_n100.json")
    a1000 = jload(R_CTRL, "mixA_n1000.json")
    s = {m: jload(R_CTRL, f"mix{m}_n1000.json")["analysis"] for m in ("A", "B")}
    fig, (axb, axp, axr) = plt.subplots(1, 3, gridspec_kw={"width_ratios": [1.0, 1.15, 0.8]})

    # (a) which predictor tracks localization?
    preds = ["frc_vs_ipr", "degree_vs_ipr", "clustering_vs_ipr"]
    labels = [r"$\langle F\rangle$", r"$\langle k\rangle$", r"$\langle C\rangle$"]
    r100 = [a100["analysis"]["pearson"][p] for p in preds]
    r1000 = [a1000["analysis"]["pearson"][p] for p in preds]
    x = np.arange(3); w = 0.38
    for off, rr, c, lab in [(-w/2, r100, OK["sky"], r"$N=100$"),
                            (w/2, r1000, OK["blue"], r"$N=1000$")]:
        axb.bar(x + off, rr, w, color=c, label=lab)
    axb.axhline(0, color="k", lw=0.8)
    axb.set_xticks(x); axb.set_xticklabels(labels)
    axb.set_ylabel(r"Pearson $r$ with $\langle\mathrm{IPR}\rangle$")
    axb.set_title(r"(a) which predictor?")
    axb.set_ylim(-0.85, 0.72); axb.legend(loc="upper right", fontsize=7, frameon=True)

    # (b) partial-correlation collapse
    mlab = ["Mix A", "Mix B"]
    x2 = np.arange(2); w2 = 0.26
    raw = [s[m]["pearson"]["frc_vs_ipr"] for m in ("A", "B")]
    pk = [s[m]["partial_frc_ipr_given_k_k2"] for m in ("A", "B")]
    pkc = [s[m]["partial_frc_ipr_given_k_k2_C"] for m in ("A", "B")]
    axp.bar(x2 - w2, raw, w2, color=OK["orange"], label=r"raw")
    axp.bar(x2, pk, w2, color=OK["blue"], label=r"$\mid k,k^2$")
    axp.bar(x2 + w2, pkc, w2, color=OK["green"], label=r"$\mid k,k^2,C$")
    axp.axhline(0, color="k", lw=0.7)
    axp.set_xticks(x2); axp.set_xticklabels(mlab)
    axp.set_ylabel(r"corr.\ with $\langle\mathrm{IPR}\rangle$")
    axp.set_title(r"(b) after removing degree"); axp.legend(loc="lower left", fontsize=6.5)

    # (c) triangle dR^2
    dR2 = [s[m]["triangle_added_value"]["dR2"] for m in ("A", "B")]
    axr.bar(x2, dR2, 0.5, color=[OK["verm"], OK["green"]])
    for i, v in enumerate(dR2):
        axr.annotate(rf"$+{v:.2f}$", (i, v), ha="center", va="bottom", fontsize=8)
    axr.set_xticks(x2); axr.set_xticklabels(mlab)
    axr.set_ylabel(r"$\Delta R^2$ (triangle)")
    axr.set_title(r"(c) triangle beyond degree"); axr.set_ylim(0, max(dR2) * 1.28)
    fig.tight_layout()
    save(fig, "figure_S5_degree_control")


# ------------------------------------------------- Fig 5 (main text: bandwidth)
def fig_bandwidth():
    """The bandwidth control: (a) <F> and the measured adjacency bandwidth B are the
    same structural axis; (b) the triangle signal that survives a joint control on
    degree AND bandwidth, against disorder."""
    style((7.2, 3.1))
    files = [(0.5, "bandwidth_control.json"), (4.0, "bandwidth_control_W4.json"),
             (20.0, "bandwidth_control_W20.json")]
    data = {W: jload(R_BW, f) for W, f in files}
    classes = [c for c in CLASS_COLOR if c in data[0.5]["classes"]]
    fig, (axa, axb) = plt.subplots(1, 2)

    # (a) curvature-bandwidth collinearity, one bar per class (structural: use W=0.5)
    corr = [data[0.5]["classes"][c]["corr_F_B"] for c in classes]
    x = np.arange(len(classes))
    axa.bar(x, corr, 0.55, color=[CLASS_COLOR[c] for c in classes])
    for i, v in enumerate(corr):
        axa.annotate(rf"${v:+.2f}$", (i, v), ha="center",
                     va="bottom" if v > 0 else "top", fontsize=8.5)
    axa.axhline(0, color="k", lw=0.8)
    axa.set_xticks(x)
    axa.set_xticklabels([CLASS_SHORT[c] for c in classes], rotation=20, ha="right")
    axa.set_ylabel(r"$r(\langle F\rangle, B)$")
    axa.set_title(r"(a) collinearity of $\langle F\rangle$ with $B$")
    axa.set_ylim(-1.35, 1.35)

    # (b) triangle signal beyond degree AND bandwidth, vs disorder
    Ws = [W for W, _ in files]
    for c in classes:
        y = [data[W]["classes"][c]["partial_T_ipr_given_k_k2_B"] for W in Ws]
        axb.plot(Ws, y, marker="o", color=CLASS_COLOR[c], label=CLASS_SHORT[c])
    axb.axhline(0, color="k", lw=0.8, ls="--")  # caption says "dashed": keep in sync
    axb.set_xscale("log")
    axb.set_xticks(Ws); axb.set_xticklabels([f"{w:g}" for w in Ws])
    axb.set_xlabel(r"disorder strength $W$")
    axb.set_ylabel(r"$r(T,\mathrm{IPR}\mid \langle k\rangle,\langle k^2\rangle,B)$")
    axb.set_title(r"(b) triangle signal beyond $\langle k\rangle,\langle k^2\rangle,B$")
    axb.set_ylim(-1.15, 1.15)
    axb.legend(loc="lower left", fontsize=7.5, ncol=2)
    fig.tight_layout()
    save(fig, "figure_3_bandwidth")


# --------------------------------------- Fig 4 (main text: disorder crossover)
def fig_disorder_crossover():
    """Within-class degree-controlled signal against disorder, one line per class.

    This is panel (a) of the supplementary figure_S2 promoted on its own. Panel (b)
    of that figure carries the cross-class rho(<F>,tau) claim the paper withdraws,
    so it stays in the Supplementary Material and is deliberately not reproduced here.

    Built at the same native width as the rest of the set (see SIZING in the module
    docstring). It was previously built at 3.5 in and included at 0.62\\linewidth,
    which magnified its labels about a third beyond every other figure (R-TA2).
    """
    style((7.2, 3.2))
    d = jload(R_BW, "c1_disorder_partial.json")
    Ws = [float(w) for w in d["W_list"]]
    fig, ax = plt.subplots()
    for c in CLASS_COLOR:
        if c not in d["classes"]:
            continue
        per = d["classes"][c]["perW"]
        # keys are str(float): "1.0", not "1" -- do not reformat with :g
        y = [per[str(w)]["partial_r_given_k_k2"] for w in Ws if str(w) in per]
        x = [w for w in Ws if str(w) in per]
        ax.plot(x, y, marker="o", color=CLASS_COLOR[c], label=CLASS_SHORT[c])
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel(r"disorder strength $W$")
    ax.set_ylabel(r"$r(\langle F\rangle,\langle\mathrm{IPR}\rangle \mid \langle k\rangle,\langle k^2\rangle)$")
    ax.set_ylim(-1.15, 1.15)
    ax.legend(loc="lower left", fontsize=7.5, ncol=2)
    fig.tight_layout()
    save(fig, "figure_2_disorder_crossover")


if __name__ == "__main__":
    print("Building paper figures (hybrid style) into figures/ ...")
    fig2(); fig3(); fig_degree_control(); fig_bandwidth(); fig_disorder_crossover()
    print("done.")
