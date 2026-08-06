#!/usr/bin/env python3
"""Manuscript figures for experiment C (two-regime localization story).

Produces the TWO figures the paper needs (plan Part D), reading the CORRECT
(degree-matched / strong-disorder) result JSONs:

  figure_S2_predictive_vs_disorder.pdf  (headline) — curvature's predictive power
      switches on with disorder: (a) within-class partial r(<F>,IPR | k,k^2) vs W
      [c1_disorder_partial.json]; (b) cross-class rho/r(<F>,tau) vs W rising
      0.30 -> 0.90 [c2_fss_strong.json].

  figure_S3_localization_scaling.pdf — the real localization physics:
      (a) FSS exponent tau(W) per class [c2_fss_strong.json], Caveman localized
      (tau~0) vs random classes drifting toward the critical regime;
      (b) mobility edge IPR(E) profile [c3_spectral.json].

Also writes figures/figure_manifest.json. Canonical Okabe-Ito / science style.

NAMING: both figures are bound to the SUPPLEMENTARY document, which numbers its floats
S1, S2, S3, so they carry an S prefix. Main-text figures are figure_N_ with no prefix.
Keeping the two series apart is what stops a supplementary figure and a main-text one
from claiming the same index, which is the defect review note R-B21 raised; renamed
from figure_6_/figure_7_ on 2026-08-04 (experiments/2026-08-04_figure_numbering_sizing).
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
import scienceplots  # noqa: F401

USETEX = [True]   # flipped to False on a LaTeX failure


def _apply_style():
    plt.style.use(["science"])
    matplotlib.rcParams.update({
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
        "savefig.format": "pdf", "text.usetex": USETEX[0],
        "axes.prop_cycle": matplotlib.cycler(color=[
            "#000000", "#E69F00", "#56B4E9", "#009E73",
            "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]),
    })


_apply_style()
OKABE = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442",
         "#0072B2", "#D55E00", "#CC79A7"]
# fixed per-class colour/marker so the two figures are consistent
STYLE = {
    "Erdős-Rényi":     ("#0072B2", "o", "ER"),
    "Barabási-Albert": ("#E69F00", "s", "BA"),
    "SBM":             ("#009E73", "^", "SBM"),
    "Caveman":         ("#D55E00", "D", "Caveman"),
    "Watts-Strogatz":  ("#CC79A7", "v", "WS"),
}
ORDER = ["Erdős-Rényi", "Barabási-Albert", "SBM", "Caveman", "Watts-Strogatz"]

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
manifest = {}


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


# ---------- Figure 6 (headline): predictive power vs disorder ----------
def fig_predictive():
    c1 = load("c1_disorder_partial.json")
    c2 = load("c2_fss_strong.json")
    if not c1 or not c2:
        print("missing c1/c2_strong"); return
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 2.8))

    # (a) within-class partial r vs W
    for c in ORDER:
        if c not in c1["classes"]:
            continue
        per = c1["classes"][c]["perW"]
        W = np.array(sorted(float(w) for w in per))
        pr = np.array([per[str(w)]["partial_r_given_k_k2"] for w in W])
        col, mk, lab = STYLE[c]
        axa.plot(W, pr, marker=mk, color=col, ms=3.2, lw=1.0, label=lab)
    axa.axhline(0, color="0.5", lw=0.6, ls=":")
    axa.set_xscale("log")
    axa.set_xlabel(r"disorder $W$")
    axa.set_ylabel(r"partial $r(\langle F\rangle,\langle\mathrm{IPR}\rangle\mid\langle k\rangle,\langle k^2\rangle)$")
    axa.set_title(r"(a) within ensemble ($N=1000$)")
    axa.legend(fontsize=5.5, ncol=2, loc="lower left")
    axa.grid(True, which="both", lw=0.3, alpha=0.4)

    # (b) cross-class rho/r(<F>,tau) vs W
    classes = list(c2["classes"].keys())
    Ws = [float(w) for w in c2["W_list"]]
    F = np.array([np.mean(c2["classes"][c][str(w)]["frc_mean"])
                  for c, w in zip(classes, [Ws[0]] * len(classes))])
    rho, rr = [], []
    for w in Ws:
        tau = np.array([c2["classes"][c][str(w)]["tau"] for c in classes])
        rho.append(spearmanr(F, tau)[0])
        rr.append(pearsonr(F, tau)[0])
    axb.plot(Ws, rho, "o-", color="#000000", ms=3.5, lw=1.2, label=r"Spearman $\rho$")
    axb.plot(Ws, rr, "s--", color="#D55E00", ms=3.5, lw=1.2, label=r"Pearson $r$")
    axb.set_xlabel(r"disorder $W$")
    axb.set_ylabel(r"cross-class corr. of $\langle F\rangle$ with $\tau$")
    axb.set_title(r"(b) across ensembles")
    axb.set_ylim(0, 1.0)
    axb.legend(fontsize=6, loc="lower right")
    axb.grid(True, which="both", lw=0.3, alpha=0.4)

    out = os.path.join(FIG, "figure_S2_predictive_vs_disorder.pdf")
    fig.savefig(out); plt.close(fig)
    manifest["figure_S2_predictive_vs_disorder"] = {
        "file": "figure_S2_predictive_vs_disorder.pdf",
        "panel_a": "within-ensemble partial correlation r(<F>,<IPR>|<k>,<k^2>) vs disorder W, "
                   "one line per class (N=1000, c1_disorder_partial.json); dotted grey line at 0. "
                   "BA rises, Caveman inverts, ER stays ~0, SBM/WS robust.",
        "panel_b": "cross-class Spearman rho (black o-solid) and Pearson r (vermilion s-dashed) "
                   "between <F> and the FSS exponent tau, vs W (c2_fss_strong.json). Rises "
                   "0.30->0.90 (rho) / 0.75->0.95 (r): predictive power turns on with disorder. "
                   "<k>=10 matched, so not a mean-degree effect.",
        "series_colors": {STYLE[c][2]: STYLE[c][0] for c in ORDER},
        "x_axis": "disorder strength W", "y_axis": "partial / cross-class correlation",
    }
    print("wrote", out)


# ---------- Figure 7: finite-size scaling (raw data + exponent) ----------
def fig_localization():
    c2 = load("c2_fss_strong.json")
    if not c2:
        print("missing c2_strong"); return
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    Ws = [float(w) for w in c2["W_list"]]
    Wmax = str(Ws[-1])

    # (a) raw FSS data: <IPR> vs N (log-log) at the strongest disorder, tau in legend
    for c in ORDER:
        if c not in c2["classes"]:
            continue
        rec = c2["classes"][c][Wmax]
        N = np.array(rec["N"], float); ipr = np.array(rec["mean_ipr"], float)
        tau = rec["tau"]
        col, mk, lab = STYLE[c]
        axa.loglog(N, ipr, marker=mk, color=col, ms=3.5, lw=1.0,
                   label=rf"{lab} ($\tau={tau:+.2f}$)")
    axa.set_xlabel(r"size $N$")
    axa.set_ylabel(r"$\langle\mathrm{IPR}\rangle$")
    axa.set_title(rf"(a) finite-size scaling ($W={Ws[-1]:g}$)")
    axa.set_xticks([500, 1000, 2000, 4000])
    axa.set_xticklabels(["500", "1000", "2000", "4000"])
    axa.tick_params(axis="x", which="minor", bottom=False)
    axa.legend(fontsize=5.2, loc="lower left")
    axa.grid(True, which="both", lw=0.3, alpha=0.4)

    # (b) tau(W) per class
    for c in ORDER:
        if c not in c2["classes"]:
            continue
        tau = [c2["classes"][c][str(w)]["tau"] for w in Ws]
        col, mk, lab = STYLE[c]
        axb.plot(Ws, tau, marker=mk, color=col, ms=3.5, lw=1.1, label=lab)
    axb.axhline(0.0, color="0.4", lw=0.6, ls=":")
    axb.axhline(-1.0, color="0.4", lw=0.6, ls=":")
    axb.text(Ws[-1], 0.03, "localized", fontsize=5.5, ha="right", va="bottom", color="0.4")
    axb.text(Ws[0], -0.97, "delocalized", fontsize=5.5, ha="left", va="bottom", color="0.4")
    axb.set_xlabel(r"disorder $W$")
    axb.set_ylabel(r"FSS exponent $\tau$\,($\langle\mathrm{IPR}\rangle\propto N^{\tau}$)")
    axb.set_title(r"(b) exponent vs disorder")
    axb.legend(fontsize=5.5, ncol=2, loc="center left")
    axb.grid(True, which="both", lw=0.3, alpha=0.4)

    out = os.path.join(FIG, "figure_S3_localization_scaling.pdf")
    fig.savefig(out); plt.close(fig)
    manifest["figure_S3_localization_scaling"] = {
        "file": "figure_S3_localization_scaling.pdf",
        "panel_a": f"raw finite-size scaling: log-log <IPR> vs N at W={Ws[-1]:g} per class "
                   "(c2_fss_strong.json), fitted exponent tau in legend. Caveman flat (tau~0, "
                   "localized); random classes decay with slope ~-0.5 (critical).",
        "panel_b": "FSS exponent tau vs disorder W per class. Dotted lines tau=0 (localized) and "
                   "tau=-1 (delocalized). Caveman ~0 throughout (structural); ER/SBM/WS/BA rise "
                   "from -1 toward the critical regime ~-0.5 (partial Anderson transition; <k>=10).",
        "series_colors": {STYLE[c][2]: STYLE[c][0] for c in ORDER},
        "x_axis": "size N (a) / disorder W (b)", "y_axis": "<IPR> (a) / tau (b)",
    }
    print("wrote", out)


def main():
    for fn in (fig_predictive, fig_localization):
        try:
            fn()
        except RuntimeError as e:
            if USETEX[0] and ("latex" in str(e).lower() or "dvipng" in str(e).lower()
                              or "tex" in str(e).lower()):
                print("LaTeX unavailable -> retrying without usetex:", str(e)[:80])
                USETEX[0] = False
                _apply_style()
                fn()
            else:
                raise
    json.dump(manifest, open(os.path.join(FIG, "figure_manifest.json"), "w"), indent=2)
    print("wrote figure_manifest.json")


if __name__ == "__main__":
    main()
