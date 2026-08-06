#!/usr/bin/env python3
"""
MOCKUP of a redesigned Figure 4 that actually communicates:
  (a) bar chart  -> states the comparative claim (FRC vs degree vs clustering)
  (b) ONE annotated scatter, colored by network class -> shows what a point IS
      and turns the mysterious bands into degree/class families.

Hybrid style: big, vivid, large fonts (the recodigo "pretty" feel) BUT vectorial
PDF, no baked-in title, Okabe-Ito colorblind-safe. Reads mixA_n{100,1000}.json.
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

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")

OK = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9",
      "green": "#009E73", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7"}

# pretty + publication-grade: 'science' WITHOUT 'ieee' (ieee = the tiny/cramped look)
plt.style.use(["science"])
matplotlib.rcParams.update({
    "figure.figsize": (7.2, 3.3),
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    "text.usetex": True,
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.prop_cycle": cycler(color=[OK["blue"], OK["orange"], OK["green"]]),
})

a100 = json.load(open(os.path.join(RES, "mixA_n100.json")))
a1000 = json.load(open(os.path.join(RES, "mixA_n1000.json")))

fig, (axb, axs) = plt.subplots(1, 2, figsize=(7.2, 3.3),
                               gridspec_kw={"width_ratios": [1.0, 1.15]})

# ---- (a) comparative bar chart: the CLAIM ----
preds = ["frc_vs_ipr", "degree_vs_ipr", "clustering_vs_ipr"]
labels = [r"$\langle F\rangle$", r"$\langle k\rangle$", r"$\langle C\rangle$"]
r100 = [a100["analysis"]["pearson"][p] for p in preds]
r1000 = [a1000["analysis"]["pearson"][p] for p in preds]
x = np.arange(3); w = 0.38
b1 = axb.bar(x - w/2, r100, w, label=r"$N=100$", color=OK["sky"])
b2 = axb.bar(x + w/2, r1000, w, label=r"$N=1000$", color=OK["blue"])
axb.axhline(0, color="k", lw=0.8)
for bars in (b1, b2):
    for rect in bars:
        h = rect.get_height()
        axb.annotate(f"{h:+.2f}", (rect.get_x() + rect.get_width()/2, h),
                     ha="center", va="bottom" if h >= 0 else "top", fontsize=8)
axb.set_xticks(x); axb.set_xticklabels(labels)
axb.set_ylabel(r"Pearson $r$ with $\langle\mathrm{IPR}\rangle$")
axb.set_title(r"(a) Which predictor tracks localization?")
axb.set_ylim(-0.85, 0.7)
axb.legend(loc="lower left", frameon=True)

# ---- (b) ONE annotated scatter, colored by network class: the ILLUSTRATION ----
d = a1000["data"]
frc = np.array(d["frc_mean"]); ipr = np.array(d["ipr"]); cls = np.array(d["cls"])
cmap = {"ER": OK["blue"], "BA": OK["orange"], "SBM": OK["green"]}
for c in ["ER", "BA", "SBM"]:
    m = cls == c
    axs.scatter(frc[m], ipr[m], s=20, alpha=0.45, c=cmap[c],
                edgecolors="none", rasterized=True, label=c)
axs.set_xlabel(r"Mean Forman--Ricci curvature $\langle F\rangle$")
axs.set_ylabel(r"Mean IPR $\langle\mathrm{IPR}\rangle$")
axs.set_title(r"(b) Each point $=$ one network ($N=1000$)")
axs.legend(loc="upper left", title="class", frameon=True)
axs.annotate(r"each family sits at its own $\langle F\rangle$",
             xy=(0.97, 0.04), xycoords="axes fraction", ha="right",
             fontsize=8, color="0.35")

fig.tight_layout()
pdf = os.path.join(FIG, "MOCKUP_fig4_redesign.pdf")
fig.savefig(pdf)
subprocess.run(["pdftocairo", "-png", "-r", "200", "-singlefile", pdf,
                os.path.join(FIG, "MOCKUP_fig4_redesign")], check=True)
plt.close(fig)
print("wrote figures/MOCKUP_fig4_redesign.{pdf,png}")
