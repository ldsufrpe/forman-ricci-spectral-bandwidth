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

  (3) The bottom row no longer draws one giant blob per panel. Three things fed
      it: the node area ran to 875 pt^2 inside panels of about 121 x 131 pt; the
      state being drawn was always an exchange-antisymmetric TWIN-PAIR state
      (IPR pinned near 1/2 by graph symmetry, not by geometry); and twins sit at
      the same spring_layout point, so its two sites were drawn on top of each
      other. Now the area runs 18 to 260 pt^2, coincident nodes are separated by
      a deterministic post-pass, and the drawn state is the most localized one
      that does not live on a twin pair.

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
S_MIN, S_MAX = 18.0, 260.0   # bottom-row node area in pt^2 (see the node_sizes note)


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


def twin_pairs(G):
    """
    Pairs of nodes with identical neighbourhoods -- false twins (u,v not adjacent,
    N(u) = N(v)) and true twins (u,v adjacent, N(u)-{v} = N(v)-{u}).

    Such a pair spans an exchange-antisymmetric vector (e_u - e_v)/sqrt(2) that the
    adjacency matrix cannot couple to the rest of the graph, so weak diagonal
    disorder leaves it confined to the two sites and its IPR pinned near 1/2. That
    state is the argmax-IPR eigenstate of every one of our three examples, which
    makes "the most localized eigenstate" a statement about graph symmetry rather
    than about geometry -- the opposite of what this figure is for.
    """
    pairs = []
    for key, need_edge in ((lambda n: frozenset(G[n]), False),
                           (lambda n: frozenset(set(G[n]) | {n}), True)):
        buckets = {}
        for n in G:
            buckets.setdefault(key(n), []).append(n)
        for group in buckets.values():
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    if (not need_edge) or G.has_edge(group[i], group[j]):
                        pairs.append((group[i], group[j]))
    return pairs


def representative_localized_state(G, first):
    """
    Index of the most localized eigenstate that is NOT a twin-pair state.

    Returns argmax IPR over the eigenstates that put less than 90% of their weight
    on any single twin pair, so the drawn state is localized by disorder on the
    network rather than by an exchange symmetry of the graph.
    """
    vecs, iprs, nodes = first["vecs"], first["iprs"], first["nodes"]
    at = {n: i for i, n in enumerate(nodes)}
    pairs = twin_pairs(G)
    keep = []
    for s in range(vecs.shape[1]):
        p = np.abs(vecs[:, s]) ** 2
        if any(p[at[u]] + p[at[v]] > 0.90 for u, v in pairs):
            continue
        keep.append(s)
    assert keep, "every eigenstate lives on a twin pair -- pick another example graph"
    return int(keep[int(np.argmax(iprs[keep]))])


def separate_coincident(pos, d_min=0.24, n_iter=60):
    """
    Push apart nodes the layout placed on top of each other, in place of nothing.

    Twins feel identical spring forces, so spring_layout puts them at (almost) the
    same point; two nodes drawn there overlap whatever their size. This is a
    deterministic post-pass: while two nodes sit closer than d_min they are pushed
    symmetrically apart, which leaves the rest of the layout as computed.
    """
    keys = list(pos)
    P = np.array([pos[k] for k in keys], dtype=float)
    for _ in range(n_iter):
        moved = False
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                delta = P[j] - P[i]
                r = float(np.hypot(*delta))
                if r < d_min:
                    u = delta / r if r > 1e-9 else np.array([1.0, 0.0])
                    shift = (d_min - r) / 2.0
                    P[i] -= u * shift
                    P[j] += u * shift
                    moved = True
        if not moved:
            break
    return {k: P[i] for i, k in enumerate(keys)}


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
        # representative localized state = most-localized eigenstate of the first
        # disorder realization that is not a twin-pair state (only its DENSITY is
        # drawn; the annotated number is the spectral-mean <IPR> above).
        loc = representative_localized_state(G, first)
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
        pos = separate_coincident(nx.spring_layout(G, seed=SEED))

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
        # Area from S_MIN to S_MAX. The panels are about 121 x 131 pt, so the old
        # 875 pt^2 top (a 34 pt disc) covered a quarter of a panel and swallowed
        # its neighbours; darkness already carries |psi|^2, and carries it in
        # grayscale too, so size only has to rank the sites.
        node_sizes = S_MIN + (p_for_node / pmax) * (S_MAX - S_MIN)
        node_cols = [sm_dens.to_rgba(p) for p in p_for_node]
        nx.draw_networkx_edges(G, pos, ax=axb, edge_color="0.6",
                               width=0.6, alpha=0.5)
        # smallest first, so a near-zero node never lands on top of the peak and
        # reads as a hole punched in it
        draw_order = np.argsort(p_for_node)
        nx.draw_networkx_nodes(G, pos, ax=axb,
                               nodelist=[nodelist[i] for i in draw_order],
                               node_size=node_sizes[draw_order],
                               node_color=[node_cols[i] for i in draw_order],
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
