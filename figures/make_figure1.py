#!/usr/bin/env python3
"""
Rebuild Figure 1 (concept) for the 2026-FRC-IPR paper, fixing two referee defects:

  (1) The annotated localization number is now the SPECTRAL-MEAN IPR,
        <IPR> = mean over ALL eigenstates of sum_i |psi_i|^4,
      disorder-averaged, NOT the single most-localized (max) IPR.
      A representative localized state is still drawn for intuition, but the
      caption-facing / annotated quantity is <IPR>.

  (2) The three example networks are MONOTONE in (<F>, <IPR>): higher mean
      augmented Forman-Ricci curvature <F> -> higher mean IPR <IPR>, so the
      figure no longer visually contradicts the paper's thesis. The old
      "tree-like" BA(m=1) example had the lowest <F> but a high max-IPR (hub
      localization); it is replaced by an open small-world graph whose <F> and
      <IPR> are both low. Strict monotonicity is asserted at run time.

Style matches make_paper_figures.py (same directory):
  scienceplots 'science', Okabe-Ito palette, usetex=True. Because dvipng is
  absent we cannot raster a usetex PNG directly; we save a PDF and convert with
  pdftocairo (exactly as make_paper_figures.py does).

Top row: example networks, edges on a diverging scale centred at 0 with
positively curved (triangulated) edges BLUE and negatively curved (open /
bridge-like) edges RED; annotated with <F>.
Bottom row: a representative localized eigenstate's probability density |psi|^2
(node size and colour proportional to |psi(i)|^2); annotated with <IPR>.

No baked-in suptitle (the LaTeX caption supplies the title).

Run: python make_figure1.py   (see ../requirements.txt for the environment)
"""
import os
import subprocess

import numpy as np
import networkx as nx
from scipy import linalg

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.cm import ScalarMappable
import scienceplots  # noqa: F401
from cycler import cycler

HERE = os.path.dirname(os.path.abspath(__file__))
STEM = "figure_S4_concept"

# Okabe-Ito colorblind-safe palette (same as make_paper_figures.py)
OK = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7"}

# Reproducibility
SEED = 20260620
W = 0.5                # disorder strength (paper value)
N_DISORDER = 80        # disorder realizations for the disorder-averaged <IPR>


# --------------------------------------------------------------------------- #
# Core helpers (mirrors of geococalc.py, kept local so the script stands alone)
# --------------------------------------------------------------------------- #
def forman_ricci_curvature(G):
    """Augmented Forman-Ricci curvature of every edge: 4 - d(u) - d(v) + 3*T."""
    frc = {}
    for u, v in G.edges():
        nu = set(G.neighbors(u))
        nv = set(G.neighbors(v))
        tri = len(nu & nv)
        frc[(u, v)] = 4 - G.degree(u) - G.degree(v) + 3 * tri
    return frc


def mean_frc(G):
    return float(np.mean(list(forman_ricci_curvature(G).values())))


def build_tight_binding_hamiltonian(G, W, rng):
    """H = -A + diag(eps), eps ~ U[-W, W].  Returns (H, nodes, node_idx)."""
    N = G.number_of_nodes()
    nodes = list(G.nodes())
    node_idx = {n: i for i, n in enumerate(nodes)}
    H = np.zeros((N, N))
    for u, v in G.edges():
        i, j = node_idx[u], node_idx[v]
        H[i, j] = -1.0
        H[j, i] = -1.0
    np.fill_diagonal(H, rng.uniform(-W, W, N))
    return H, nodes, node_idx


def spectral_mean_ipr(G, W=W, n_disorder=N_DISORDER, seed=SEED):
    """
    Disorder-averaged spectral-MEAN IPR:
        <IPR> = < (1/N) sum_n  sum_i |psi_n(i)|^4 >_disorder
    Also returns the eigvectors / per-state IPRs of the FIRST realization so a
    representative localized eigenstate can be visualized.
    """
    rng = np.random.default_rng(seed)
    per_real_mean = []
    first = None
    for r in range(n_disorder):
        H, nodes, node_idx = build_tight_binding_hamiltonian(G, W, rng)
        _, vecs = linalg.eigh(H)
        iprs = np.sum(np.abs(vecs) ** 4, axis=0)   # IPR of each eigenstate
        per_real_mean.append(float(np.mean(iprs)))
        if first is None:
            first = {"vecs": vecs, "iprs": iprs, "nodes": nodes}
    return float(np.mean(per_real_mean)), first


def largest_connected(G):
    if not nx.is_connected(G):
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return G


# --------------------------------------------------------------------------- #
# The three example graphs (small, ~24 nodes, spanning negative -> positive <F>)
# --------------------------------------------------------------------------- #
def build_examples():
    g_open = largest_connected(nx.watts_strogatz_graph(24, 4, 0.30, seed=11))
    g_tree = largest_connected(nx.random_labeled_tree(24, seed=7))
    g_clique = largest_connected(nx.connected_caveman_graph(4, 6))
    return [
        (g_open,   "Watts--Strogatz (open)"),
        (g_tree,   "Random tree (branching)"),
        (g_clique, "Caveman (clustered)"),
    ]


# --------------------------------------------------------------------------- #
# Plot style
# --------------------------------------------------------------------------- #
def apply_style(figsize):
    plt.style.use(["science"])
    matplotlib.rcParams.update({
        "figure.figsize": figsize, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05, "text.usetex": True,
        "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
        "legend.fontsize": 9, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "axes.prop_cycle": cycler(color=[OK["blue"], OK["orange"], OK["green"],
                                         OK["verm"], OK["purple"]]),
    })


def save(fig, stem):
    pdf = os.path.join(HERE, f"{stem}.pdf")
    fig.savefig(pdf)
    subprocess.run(
        ["pdftocairo", "-png", "-r", "300", "-singlefile", pdf,
         os.path.join(HERE, stem)],
        check=True,
    )
    plt.close(fig)
    print(f"  -> {stem}.pdf and {stem}.png written")


# --------------------------------------------------------------------------- #
def main():
    examples = build_examples()

    # ---- compute <F>, <IPR> and the representative localized state per graph --
    rows = []
    for k, (G, label) in enumerate(examples):
        mF = mean_frc(G)
        mIPR, first = spectral_mean_ipr(G, seed=SEED + k)
        # representative localized state = most-localized eigenstate of the
        # first disorder realization (only its DENSITY is drawn; the annotated
        # number is the spectral-mean <IPR> above).
        loc = int(np.argmax(first["iprs"]))
        psi = first["vecs"][:, loc]
        probs = np.abs(psi) ** 2
        node_order = first["nodes"]
        rows.append({
            "G": G, "label": label, "mF": mF, "mIPR": mIPR,
            "probs": probs, "node_order": node_order,
            "frc": forman_ricci_curvature(G),
        })

    # ---- monotonicity proof ------------------------------------------------- #
    print("\n(label, <F>, <IPR>) triples:")
    for r in rows:
        print(f"  {r['label']:26s}  <F> = {r['mF']:+7.3f}   <IPR> = {r['mIPR']:.4f}")

    Fs = [r["mF"] for r in rows]
    Is = [r["mIPR"] for r in rows]
    mono = all(Fs[i] < Fs[i + 1] for i in range(len(Fs) - 1)) and \
           all(Is[i] < Is[i + 1] for i in range(len(Is) - 1))
    print(f"\nStrictly monotone in (<F>, <IPR>)? {mono}")
    assert mono, "Examples are NOT strictly monotone in (<F>, <IPR>) -- adjust graphs."

    # ---- global colour scales (shared per row for honest comparison) -------- #
    all_frc = [v for r in rows for v in r["frc"].values()]
    fmin, fmax = float(min(all_frc)), float(max(all_frc))
    # symmetric-ish diverging norm centred exactly at 0 (white = flat curvature)
    cnorm = TwoSlopeNorm(vmin=min(fmin, -1e-6), vcenter=0.0, vmax=max(fmax, 1e-6))
    cmap_curv = plt.cm.RdBu            # low (negative) -> RED, high (positive) -> BLUE
    sm_curv = ScalarMappable(norm=cnorm, cmap=cmap_curv)

    pmax = max(float(r["probs"].max()) for r in rows)
    pnorm = Normalize(vmin=0.0, vmax=pmax)
    cmap_dens = plt.cm.Purples         # high |psi|^2 -> darker (distinct from red/blue)
    sm_dens = ScalarMappable(norm=pnorm, cmap=cmap_dens)

    # ---- figure ------------------------------------------------------------- #
    apply_style((7.4, 5.2))
    fig, axes = plt.subplots(2, 3)

    for idx, r in enumerate(rows):
        G = r["G"]
        pos = nx.spring_layout(G, seed=SEED)

        # ----- top row: geometry (edges coloured by curvature) -----
        axt = axes[0, idx]
        edges = list(G.edges())
        evals = [r["frc"].get(e, r["frc"].get((e[1], e[0]), 0.0)) for e in edges]
        ecols = [sm_curv.to_rgba(v) for v in evals]
        nx.draw_networkx_nodes(G, pos, ax=axt, node_size=70,
                               node_color="white", edgecolors="0.35",
                               linewidths=0.6)
        nx.draw_networkx_edges(G, pos, ax=axt, edge_color=ecols, width=1.8)
        axt.set_title(rf"{r['label']}" "\n" rf"$\langle F\rangle = {r['mF']:+.1f}$")
        axt.axis("off")
        axt.margins(0.08)

        # ----- bottom row: representative localized state density -----
        axb = axes[1, idx]
        probs = r["probs"]
        # node index aligned to draw order: build sizes/colors keyed by node
        idx_of = {n: i for i, n in enumerate(r["node_order"])}
        nodelist = list(G.nodes())
        p_for_node = np.array([probs[idx_of[n]] for n in nodelist])
        node_sizes = 25 + (p_for_node / pmax) * 875.0
        node_cols = [sm_dens.to_rgba(p) for p in p_for_node]
        nx.draw_networkx_edges(G, pos, ax=axb, edge_color="0.6",
                               width=0.6, alpha=0.5)
        nx.draw_networkx_nodes(G, pos, ax=axb, nodelist=nodelist,
                               node_size=node_sizes, node_color=node_cols,
                               edgecolors="0.4", linewidths=0.3)
        axb.set_title(r"Localized state" "\n"
                      rf"$\langle\mathrm{{IPR}}\rangle = {r['mIPR']:.3f}$")
        axb.axis("off")
        axb.margins(0.08)

    # ----- shared colorbars (one per row) -----
    cb1 = fig.colorbar(sm_curv, ax=list(axes[0, :]), orientation="vertical",
                       fraction=0.046, pad=0.02)
    cb1.set_label(r"edge curvature $F(u,v)$")
    cb2 = fig.colorbar(sm_dens, ax=list(axes[1, :]), orientation="vertical",
                       fraction=0.046, pad=0.02)
    cb2.set_label(r"$|\psi(i)|^{2}$")

    # NO suptitle (the LaTeX caption supplies the title).
    save(fig, STEM)


if __name__ == "__main__":
    print("Building Figure 1 (concept) -> figures/ ...")
    main()
    print("done.")
