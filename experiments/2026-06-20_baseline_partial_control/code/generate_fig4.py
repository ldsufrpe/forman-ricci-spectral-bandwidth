#!/usr/bin/env python3
"""
Manuscript figures for the baseline + partial-correlation control experiment.
Styled per experiment-runner references/figures_style.md:
  - scienceplots ['science','ieee'] + Okabe-Ito categorical palette
  - double-column AIP/APS sizing (proxy for Chaos / J. Complex Networks)
  - PDF vectorial; dense scatter rasterized to keep file size down

Outputs (figures/):
  2026-06-20_baseline_4panel.pdf   - Mix A: FRC / clustering / DEGREE / FRC-clustering vs IPR (rebuilds Fig 4, gap G1)
  2026-06-20_partial_control.pdf   - Mix A vs Mix B: partial r and triangle ΔR² (the decisive control, task #2)

Run after baseline_control.py has written results/mix{A,B}_n{N}.json:
  python generate_fig4.py --n 1000
"""
import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401  (registers the 'science' style)
from cycler import cycler
from scipy.stats import pearsonr

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
EXPID = "2026-06-20"

OKABE = ["#000000", "#E69F00", "#56B4E9", "#009E73",
         "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]


def apply_style(figsize):
    plt.style.use(["science", "ieee"])
    matplotlib.rcParams.update({
        "figure.figsize": figsize,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "savefig.format": "pdf",
        "text.usetex": True,
        "font.size": 9,
        "axes.prop_cycle": cycler(color=OKABE),
    })


def load(mix, N):
    with open(os.path.join(RES, f"mix{mix}_n{N}.json")) as f:
        return json.load(f)


def save_both(fig, stem):
    """PDF (vectorial, manuscript) + PNG preview for the SciFlow dashboard.

    PNG is made by converting the PDF with pdftocairo, NOT fig.savefig(png):
    with text.usetex=True matplotlib needs dvipng for raster output, which is
    not installed here. pdftocairo (poppler) rasterizes the finished PDF.
    """
    import subprocess
    pdf = os.path.join(FIG, f"{stem}.pdf")
    fig.savefig(pdf)
    subprocess.run(["pdftocairo", "-png", "-r", "200", "-singlefile",
                    pdf, os.path.join(FIG, stem)], check=True)
    print(f"  -> {os.path.relpath(pdf, HERE)}  (+ .png preview via pdftocairo)")


def _scatter(ax, x, y, xlabel, ylabel, color, tag):
    x = np.asarray(x); y = np.asarray(y)
    r = pearsonr(x, y)[0]
    ax.scatter(x, y, s=6, alpha=0.30, c=color, edgecolors="none", rasterized=True)
    z = np.polyfit(x, y, 1)
    xf = np.linspace(x.min(), x.max(), 100)
    ax.plot(xf, np.polyval(z, xf), "--", color="0.15", lw=0.9)
    ax.set_title(rf"{tag}\ \ $r={r:+.3f}$")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def fig_baseline(N):
    """4-panel baseline (Mix A) WITH degree, no embedded suptitle."""
    apply_style((7.0, 5.25))  # double-column, 4:3
    d = load("A", N)["data"]
    frc = d["frc_mean"]; C = d["clustering"]; deg = d["k_mean"]; ipr = d["ipr"]
    fig, ax = plt.subplots(2, 2)
    _scatter(ax[0, 0], frc, ipr, r"Mean Forman--Ricci curvature $\langle F\rangle$",
             r"Mean IPR", OKABE[5], "(a)")
    _scatter(ax[0, 1], C, ipr, r"Average clustering $\langle C\rangle$",
             r"Mean IPR", OKABE[3], "(b)")
    _scatter(ax[1, 0], deg, ipr, r"Average degree $\langle k\rangle$",
             r"Mean IPR", OKABE[6], "(c)")
    _scatter(ax[1, 1], frc, C, r"Mean Forman--Ricci curvature $\langle F\rangle$",
             r"Average clustering $\langle C\rangle$", OKABE[7], "(d)")
    fig.tight_layout()
    save_both(fig, f"{EXPID}_baseline_4panel")
    plt.close(fig)


def fig_partial_control(N):
    """Decisive control: partial r (after removing degree) and triangle ΔR²."""
    apply_style((7.0, 3.0))  # double-column, short
    s = {m: load(m, N)["analysis"] for m in ("A", "B")}
    labels = ["Mix A\n(ER+BA+SBM)", "Mix B\n(ER+WS+Caveman)"]
    xp = np.arange(2); w = 0.26
    fig, ax = plt.subplots(1, 2)

    raw = [s[m]["pearson"]["frc_vs_ipr"] for m in ("A", "B")]
    pk = [s[m]["partial_frc_ipr_given_k_k2"] for m in ("A", "B")]
    pkc = [s[m]["partial_frc_ipr_given_k_k2_C"] for m in ("A", "B")]
    ax[0].bar(xp - w, raw, w, color=OKABE[1], label=r"raw $r(F,\mathrm{IPR})$")
    ax[0].bar(xp, pk, w, color=OKABE[5], label=r"partial $\mid k,k^2$")
    ax[0].bar(xp + w, pkc, w, color=OKABE[3], label=r"partial $\mid k,k^2,C$")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xticks(xp); ax[0].set_xticklabels(labels)
    ax[0].set_ylabel(r"correlation with $\langle\mathrm{IPR}\rangle$")
    ax[0].set_title(r"(a) FRC content after removing degree")
    ax[0].legend(loc="upper left", fontsize=7)

    dR2 = [s[m]["triangle_added_value"]["dR2"] for m in ("A", "B")]
    ax[1].bar(xp, dR2, 0.5, color=[OKABE[6], OKABE[3]])
    for i, v in enumerate(dR2):
        ax[1].text(i, v, rf"$+{v:.2f}$", ha="center", va="bottom", fontsize=8)
    ax[1].set_xticks(xp); ax[1].set_xticklabels(labels)
    ax[1].set_ylabel(r"$\Delta R^2$ of triangle term")
    ax[1].set_title(r"(b) Triangle value beyond degree")
    fig.tight_layout()
    save_both(fig, f"{EXPID}_partial_control")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    fig_baseline(a.n)
    fig_partial_control(a.n)
