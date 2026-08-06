#!/usr/bin/env python3
"""
Generate publication figures for article2.tex from JSON data.

Outputs (exact filenames expected by LaTeX):
  figure_2_correlation.png  - FRC-IPR scatter, N=100 only, 2x3 layout
  figure_3_transitions.png  - Phase transitions, N=100 vs N=1000 overlay
  figure_4_comparison.png   - FRC vs Clustering, N=100 only, 1x3 layout

figure_1_concept.png is NOT regenerated (conceptual, already exists).

Usage:
  python generate_paper_figures.py --data-dir /path/to/jsons --output-dir /path/to/output
"""

import numpy as np
import json
import os
import argparse
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# STYLE
# ============================================================
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

COLORS = {
    'Erdős-Rényi': '#1f77b4',
    'Barabási-Albert': '#ff7f0e',
    'SBM': '#2ca02c',
    'Caveman': '#d62728',
    'Watts-Strogatz': '#9467bd',
}
CLASSES = ['Erdős-Rényi', 'Barabási-Albert', 'SBM', 'Caveman', 'Watts-Strogatz']
SHORT = ['Erdős-\nRényi', 'Barabási-\nAlbert', 'SBM', 'Caveman', 'Watts-\nStrogatz']

C_N100 = '#7b2d8e'   # purple (matches original fig 3 style)
C_N1000 = '#d62728'   # red


# ============================================================
# DATA LOADING
# ============================================================

def load_json(data_dir, prefix, n_nodes, n_realizations):
    fname = f"{prefix}_n_nodes_{n_nodes}_realizations_{n_realizations}.json"
    path = os.path.join(data_dir, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required file not found: {path}")
    with open(path) as f:
        return json.load(f)


# ============================================================
# FIGURE 2: FRC-IPR SCATTER (N=1000, 2x3 with summary)
#
# Caption: "Correlation between mean FRC and mean IPR for five
# network classes at N=1000 ... Disorder strength W=0.5."
# ============================================================

def plot_figure2(data_dir, output_dir, n1000, n_real):
    corr = load_json(data_dir, 'correlation_results', n1000, n_real)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle('Figure 2: FRC Predicts Degree of Localization',
                 fontsize=15, fontweight='bold', y=0.98)

    axes_flat = axes.flatten()

    for idx, cls in enumerate(CLASSES):
        ax = axes_flat[idx]
        d = corr[cls]
        frc = np.array(d['frc'])
        ipr = np.array(d['ipr'])
        r_val = d['r']

        ax.scatter(frc, ipr, alpha=0.25, s=12, c=COLORS[cls], edgecolors='none')

        # Linear fit
        z = np.polyfit(frc, ipr, 1)
        x_fit = np.linspace(frc.min(), frc.max(), 100)
        ax.plot(x_fit, np.polyval(z, x_fit), 'k--', linewidth=2, alpha=0.7)

        ax.set_title(f'{cls}\nr = {r_val:.3f}', fontsize=12)
        ax.set_xlabel('Mean FRC')
        ax.set_ylabel('Mean IPR')

    # Panel (f): Summary bar chart
    ax = axes_flat[5]
    r_vals = [corr[c]['r'] for c in CLASSES]
    bars = ax.bar(range(len(CLASSES)), r_vals,
                  color=[COLORS[c] for c in CLASSES], alpha=0.85)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(SHORT, fontsize=9, ha='center')
    ax.set_ylabel('Correlation r')
    ax.set_title('Summary: FRC-IPR Correlation', fontsize=12)
    ax.axhline(y=0, color='k', linewidth=0.5)
    ax.set_ylim(-1.0, 1.0)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(output_dir, 'figure_2_correlation.png')
    plt.savefig(out)
    plt.savefig(out.replace('.png', '.pdf'))
    plt.close()
    print(f"  -> {out}")


# ============================================================
# FIGURE 3: PHASE TRANSITIONS (N=100 vs N=1000 overlay)
#
# Caption: "(a) WS transition ... amplifies with system size.
# (b) Disorder dependence ... topology-dependent finite-size effects."
# ============================================================

def plot_figure3(data_dir, output_dir, n100, n1000, n_real):
    ws_100 = load_json(data_dir, 'ws_results', n100, n_real)
    ws_1000 = load_json(data_dir, 'ws_results', n1000, n_real)
    dis_100 = load_json(data_dir, 'disorder_results', n100, n_real)
    dis_1000 = load_json(data_dir, 'disorder_results', n1000, n_real)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Figure 3: Phase Transitions in FRC-Localization Relationship',
                 fontsize=15, fontweight='bold', y=1.0)

    # --- (a) Watts-Strogatz ---
    ax = axes[0]

    p_100 = [d['p_rewire'] for d in ws_100]
    r_100 = [d['r'] for d in ws_100]
    p_1000 = [d['p_rewire'] for d in ws_1000]
    r_1000 = [d['r'] for d in ws_1000]

    # Shaded regions
    ax.axhspan(-1.1, 0, xmin=0, xmax=0.05/1.0, alpha=0.0)  # placeholder
    ax.fill_between([0, 0.05], [-1.1, -1.1], [1.1, 1.1],
                    alpha=0.08, color='blue', label='Regular regime')
    ax.fill_between([0.05, 1.0], [-1.1, -1.1], [1.1, 1.1],
                    alpha=0.06, color='green', label='Small-world regime')

    ax.plot(p_100, r_100, 'o-', color=C_N100, linewidth=2.5, markersize=9,
            label=f'N = {n100}', zorder=5)
    ax.plot(p_1000, r_1000, 's-', color=C_N1000, linewidth=2.5, markersize=9,
            label=f'N = {n1000}', zorder=5)

    # Amplification shading between curves
    ax.fill_between(p_100, r_100, r_1000, alpha=0.08, color='orange')

    ax.axhline(y=0, color='k', linewidth=0.8, linestyle='--', alpha=0.4)
    ax.axvline(x=0.05, color='red', linewidth=1.2, linestyle=':', alpha=0.6,
               label='Transition point')

    ax.set_xlabel('Rewiring probability p', fontsize=12)
    ax.set_ylabel('Correlation r (FRC-IPR)', fontsize=12)
    ax.set_title(r'(a) Watts-Strogatz: Regular $\rightarrow$ Small-World', fontsize=13)
    ax.legend(loc='lower right', fontsize=9)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlim(-0.02, 1.02)

    # --- (b) Disorder ---
    ax = axes[1]

    # ER
    W_er100 = [d['W'] for d in dis_100['Erdős-Rényi']]
    r_er100 = [d['r'] for d in dis_100['Erdős-Rényi']]
    W_er1000 = [d['W'] for d in dis_1000['Erdős-Rényi']]
    r_er1000 = [d['r'] for d in dis_1000['Erdős-Rényi']]

    # Caveman
    W_cv100 = [d['W'] for d in dis_100['Caveman']]
    r_cv100 = [d['r'] for d in dis_100['Caveman']]
    W_cv1000 = [d['W'] for d in dis_1000['Caveman']]
    r_cv1000 = [d['r'] for d in dis_1000['Caveman']]

    ax.semilogx(W_er100, r_er100, 'o-', color='#1f77b4', linewidth=2.5,
                markersize=9, label=f'ER, N={n100}')
    ax.semilogx(W_er1000, r_er1000, 'o--', color='#1f77b4', linewidth=2,
                markersize=8, markerfacecolor='white', markeredgewidth=1.5,
                label=f'ER, N={n1000}', alpha=0.7)

    ax.semilogx(W_cv100, r_cv100, 's-', color='#ff7f0e', linewidth=2.5,
                markersize=9, label=f'Caveman, N={n100}')
    ax.semilogx(W_cv1000, r_cv1000, 's--', color='#ff7f0e', linewidth=2,
                markersize=8, markerfacecolor='white', markeredgewidth=1.5,
                label=f'Caveman, N={n1000}', alpha=0.7)

    ax.axhline(y=0, color='k', linewidth=0.8, linestyle='--', alpha=0.4)

    ax.set_xlabel('Disorder strength W', fontsize=12)
    ax.set_ylabel('Correlation r (FRC-IPR)', fontsize=12)
    ax.set_title('(b) Effect of Disorder Strength', fontsize=13)
    ax.legend(loc='lower left', fontsize=9)
    ax.set_ylim(-0.75, 1.05)

    plt.tight_layout()
    out = os.path.join(output_dir, 'figure_3_transitions.png')
    plt.savefig(out)
    plt.savefig(out.replace('.png', '.pdf'))
    plt.close()
    print(f"  -> {out}")


# ============================================================
# FIGURE 4: FRC vs CLUSTERING (N=1000, 1x3)
#
# Caption: "Comparison of FRC and clustering coefficient as
# predictors of localization at N=1000."
# ============================================================

def plot_figure4(data_dir, output_dir, n1000, n_real):
    comp = load_json(data_dir, 'comparison_results', n1000, n_real)

    frc = np.array(comp['frc'])
    cc = np.array(comp['clustering'])
    ipr = np.array(comp['ipr'])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Figure 4: FRC Captures Different Information Than Clustering',
                 fontsize=15, fontweight='bold', y=1.02)

    panels = [
        (frc, ipr, 'Mean Forman-Ricci Curvature', 'Mean IPR',
         'steelblue', '(a) FRC vs IPR'),
        (cc, ipr, 'Average Clustering Coefficient', 'Mean IPR',
         'forestgreen', '(b) Clustering vs IPR'),
        (frc, cc, 'Mean Forman-Ricci Curvature', 'Average Clustering Coefficient',
         'mediumorchid', '(c) FRC vs Clustering'),
    ]

    for ax, (xdata, ydata, xlabel, ylabel, color, title) in zip(axes, panels):
        r_val, _ = pearsonr(xdata, ydata)

        ax.scatter(xdata, ydata, alpha=0.25, s=15, c=color, edgecolors='none')

        # Linear fit
        z = np.polyfit(xdata, ydata, 1)
        x_fit = np.linspace(xdata.min(), xdata.max(), 100)
        ax.plot(x_fit, np.polyval(z, x_fit), 'r--', linewidth=2.5, alpha=0.8)

        ax.set_title(f'{title}\nr = {r_val:+.3f}', fontsize=12)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    plt.tight_layout()
    out = os.path.join(output_dir, 'figure_4_comparison.png')
    plt.savefig(out)
    plt.savefig(out.replace('.png', '.pdf'))
    plt.close()
    print(f"  -> {out}")


# ============================================================
# MAIN
# ============================================================

def main():
    p = argparse.ArgumentParser(
        description='Generate paper figures from JSON data files.')
    p.add_argument('--data-dir', default='.',
                   help='Directory containing JSON data files')
    p.add_argument('--output-dir', default='.',
                   help='Output directory for figures')
    p.add_argument('--n100', type=int, default=100,
                   help='Small system size (default: 100)')
    p.add_argument('--n1000', type=int, default=1000,
                   help='Large system size (default: 1000)')
    p.add_argument('--realizations', type=int, default=1000,
                   help='Number of realizations (default: 1000)')
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    dd = args.data_dir

    print("=" * 60)
    print("GENERATING PAPER FIGURES")
    print(f"  Data dir:  {dd}")
    print(f"  Output:    {args.output_dir}")
    print(f"  Sizes:     N={args.n100}, N={args.n1000}")
    print(f"  Realiz.:   {args.realizations}")
    print("=" * 60)

    print("\n[1/3] Figure 2: FRC-IPR scatter (N=1000)")
    plot_figure2(dd, args.output_dir, args.n1000, args.realizations)

    print("\n[2/3] Figure 3: Phase transitions (N=100 vs N=1000)")
    plot_figure3(dd, args.output_dir, args.n100, args.n1000, args.realizations)

    print("\n[3/3] Figure 4: FRC vs Clustering (N=1000)")
    plot_figure4(dd, args.output_dir, args.n1000, args.realizations)

    print("\nNOTE: figure_1_concept.png is not regenerated (conceptual figure).")
    print("Done.")


if __name__ == '__main__':
    main()