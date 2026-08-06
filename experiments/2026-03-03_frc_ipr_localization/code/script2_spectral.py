#!/usr/bin/env python3
"""
Script 2: Spectral Robustness Analysis.

Replicates Table 2 (spectral region correlations) for any system size.
Uses the SAME network generators and physics as Geocalc_n100.py / Geocalc_n1000.py
to ensure reproducibility.

Output: spectral_robustness_n{N}.json + formatted LaTeX table.

Usage:
  python script2_spectral.py --n-nodes 1000 --realizations 1000 --W 0.5
  python script2_spectral.py --n-nodes 100  --realizations 1000 --W 0.5
"""

import numpy as np
import networkx as nx
from scipy import linalg
from scipy.stats import pearsonr
import json
import os
import argparse
from time import time
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# CORE FUNCTIONS (identical to Geocalc scripts)
# ============================================================

def factor_pairs(k):
    """Factor pairs for Caveman graph generation."""
    pairs = []
    for n in range(2, int(k**0.5) + 1):
        if k % n == 0:
            m = k // n
            pairs.append((n, m))
            if n != m:
                pairs.append((m, n))
    return pairs


def forman_ricci_curvature(G):
    """Compute Forman-Ricci Curvature for all edges."""
    frc = {}
    for u, v in G.edges():
        neighbors_u = set(G.neighbors(u))
        neighbors_v = set(G.neighbors(v))
        triangles = len(neighbors_u & neighbors_v)
        frc[(u, v)] = 4 - G.degree(u) - G.degree(v) + 3 * triangles
    return frc


def get_mean_frc(G):
    """Compute mean FRC for a graph."""
    frc = forman_ricci_curvature(G)
    if len(frc) == 0:
        return 0.0
    return np.mean(list(frc.values()))


def build_tight_binding_hamiltonian(G, W):
    """Construct tight-binding Hamiltonian with Anderson disorder."""
    N = G.number_of_nodes()
    nodes = list(G.nodes())
    node_idx = {n: i for i, n in enumerate(nodes)}
    H = np.zeros((N, N))
    for u, v in G.edges():
        i, j = node_idx[u], node_idx[v]
        H[i, j] = -1.0
        H[j, i] = -1.0
    np.fill_diagonal(H, np.random.uniform(-W, W, N))
    return H


def create_sbm(n_communities, nodes_per_community, p_in, p_out):
    """Create Stochastic Block Model network."""
    sizes = [nodes_per_community] * n_communities
    probs = np.full((n_communities, n_communities), p_out)
    np.fill_diagonal(probs, p_in)
    return nx.stochastic_block_model(sizes, probs)


# ============================================================
# NETWORK GENERATORS (same parametrization as Geocalc scripts)
# ============================================================

def make_generators(n_nodes):
    """
    Return network generators with the SAME parameter ranges
    as the original Geocalc scripts.
    """
    pairs = factor_pairs(n_nodes)

    if n_nodes <= 100:
        # N=100 parametrization (from Geocalc_n100.py)
        generators = {
            'Erdős-Rényi': lambda: nx.erdos_renyi_graph(
                n_nodes, np.random.uniform(0.05, 0.3)),
            'Barabási-Albert': lambda: nx.barabasi_albert_graph(
                n_nodes, np.random.randint(2, 8)),
            'SBM': lambda: create_sbm(
                4, n_nodes // 4,
                np.random.uniform(0.3, 0.7),
                np.random.uniform(0.02, 0.15)),
            'Caveman': lambda: nx.connected_caveman_graph(
                *pairs[np.random.randint(len(pairs))]),
            'Watts-Strogatz': lambda: nx.watts_strogatz_graph(
                n_nodes, np.random.randint(4, 10),
                np.random.uniform(0.1, 0.5)),
        }
    else:
        # N=1000 parametrization (from Geocalc_n1000.py)
        generators = {
            'Erdős-Rényi': lambda: nx.erdos_renyi_graph(
                n_nodes, np.random.uniform(0.005, 0.030)),
            'Barabási-Albert': lambda: nx.barabasi_albert_graph(
                n_nodes, np.random.randint(2, 8)),
            'SBM': lambda: create_sbm(
                4, n_nodes // 4,
                np.random.uniform(0.03, 0.07),
                np.random.uniform(0.002, 0.015)),
            'Caveman': lambda: nx.connected_caveman_graph(
                *pairs[np.random.randint(len(pairs))]),
            'Watts-Strogatz': lambda: nx.watts_strogatz_graph(
                n_nodes, np.random.randint(4, 10),
                np.random.uniform(0.1, 0.5)),
        }

    return generators


# ============================================================
# SPECTRAL IPR COMPUTATION
# ============================================================

def compute_spectral_iprs(H):
    """
    Compute IPR metrics across different spectral regions.

    Returns dict with:
      mean_ipr   : average over all eigenstates
      max_ipr    : maximum IPR
      center_ipr : average IPR of 10% states nearest to E=0
      edge_ipr   : average IPR of 10% states at each spectral edge
      e_zero_ipr : average IPR of 5 states closest to E=0
    """
    N = H.shape[0]
    eigvals, eigvecs = linalg.eigh(H)
    ipr_all = np.sum(eigvecs**4, axis=0)

    n_center = max(1, int(N * 0.10))
    n_edge = max(1, int(N * 0.10))

    # Sort by energy
    sort_idx = np.argsort(eigvals)
    sorted_ipr = ipr_all[sort_idx]

    # Center: states nearest to E=0
    center_idx = np.argsort(np.abs(eigvals))[:n_center]

    # Edge: states at both spectral extremes
    edge_idx = np.concatenate([sort_idx[:n_edge], sort_idx[-n_edge:]])

    # Near E=0: 5 closest states
    near_zero_idx = np.argsort(np.abs(eigvals))[:5]

    return {
        'mean_ipr':   float(np.mean(ipr_all)),
        'max_ipr':    float(np.max(ipr_all)),
        'center_ipr': float(np.mean(ipr_all[center_idx])),
        'edge_ipr':   float(np.mean(ipr_all[edge_idx])),
        'e_zero_ipr': float(np.mean(ipr_all[near_zero_idx])),
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def run_spectral_analysis(n_nodes, n_realizations, W, n_disorder=5):
    """
    For each network class, generate n_realizations networks,
    average over n_disorder disorder realizations per network,
    then correlate FRC with each spectral IPR metric.
    """
    generators = make_generators(n_nodes)
    min_nodes = 30 if n_nodes <= 100 else 300
    results = {}

    for cls_name, gen_func in generators.items():
        print(f"\n  {cls_name}...")
        frc_list = []
        spectral_data = {k: [] for k in
                         ['mean_ipr', 'max_ipr', 'center_ipr', 'edge_ipr', 'e_zero_ipr']}

        count = 0
        attempts = 0
        max_attempts = n_realizations * 10

        while count < n_realizations and attempts < max_attempts:
            attempts += 1
            try:
                G = gen_func()
                if not nx.is_connected(G):
                    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
                if G.number_of_nodes() < min_nodes:
                    continue

                frc = get_mean_frc(G)

                # Average spectral metrics over n_disorder realizations
                specs = {k: [] for k in spectral_data}
                for _ in range(n_disorder):
                    H = build_tight_binding_hamiltonian(G, W)
                    s = compute_spectral_iprs(H)
                    for k in specs:
                        specs[k].append(s[k])

                frc_list.append(frc)
                for k in spectral_data:
                    spectral_data[k].append(np.mean(specs[k]))

                count += 1
                if count % 100 == 0:
                    print(f"    {count}/{n_realizations}")

            except Exception as e:
                continue

        if count < n_realizations:
            print(f"    WARNING: only {count}/{n_realizations} succeeded")

        # Compute correlations
        frc_arr = np.array(frc_list)
        cls_results = {}
        for metric, values in spectral_data.items():
            arr = np.array(values)
            if len(frc_arr) > 10:
                r, p = pearsonr(frc_arr, arr)
                cls_results[metric] = {'r': float(r), 'p': float(p), 'n': len(frc_arr)}
            else:
                cls_results[metric] = {'r': float('nan'), 'p': float('nan'), 'n': len(frc_arr)}

        results[cls_name] = cls_results

        # Print summary
        for m, v in cls_results.items():
            sig = '***' if v['p'] < 0.001 else ('**' if v['p'] < 0.01 else ('*' if v['p'] < 0.05 else ''))
            print(f"      {m:15s}: r = {v['r']:+.3f} {sig}")

    return results


# ============================================================
# OUTPUT FORMATTING
# ============================================================

def print_latex_table(results, n_nodes):
    """Print LaTeX-formatted Table 2."""
    metrics = ['mean_ipr', 'max_ipr', 'center_ipr', 'edge_ipr', 'e_zero_ipr']
    col_labels = ['Mean IPR', 'Max IPR', 'Center IPR', 'Edge IPR', r'IPR ($E \approx 0$)']
    class_order = ['Caveman', 'Erdős-Rényi', 'Watts-Strogatz', 'Barabási-Albert', 'SBM']

    print(f"\n{'='*80}")
    print(f"LaTeX TABLE: Spectral Robustness (N = {n_nodes})")
    print(f"{'='*80}")
    print()
    print(r"\begin{tabular}{lccccc}")
    print(r"\toprule")
    header = r"\textbf{Network Class}"
    for cl in col_labels:
        header += f" & \\textbf{{{cl}}}"
    header += r" \\"
    print(header)
    print(r"\midrule")

    for cls in class_order:
        if cls not in results:
            continue
        # LaTeX-safe class name
        cls_tex = cls.replace('ő', r'\H{o}').replace('á', r"\'a").replace('é', r"\'e")
        row = f"{cls_tex:20s}"

        mean_r = abs(results[cls]['mean_ipr']['r'])
        for m in metrics:
            r = results[cls][m]['r']
            p = results[cls][m]['p']
            sig = '^{***}' if p < 0.001 else ('^{**}' if p < 0.01 else ('^{*}' if p < 0.05 else ''))

            # Bold if edge_ipr > mean_ipr
            if m == 'edge_ipr' and abs(r) > mean_r:
                row += f" & $\\mathbf{{{r:+.3f}{sig}}}$"
            else:
                row += f" & ${r:+.3f}{sig}$"
        row += r" \\"
        print(row)

    print(r"\bottomrule")
    print(r"\end{tabular}")


def print_plain_table(results, n_nodes):
    """Print plain-text summary."""
    metrics = ['mean_ipr', 'max_ipr', 'center_ipr', 'edge_ipr', 'e_zero_ipr']
    class_order = ['Caveman', 'Erdős-Rényi', 'Watts-Strogatz', 'Barabási-Albert', 'SBM']

    print(f"\n{'='*80}")
    print(f"PLAIN TABLE: Spectral Robustness (N = {n_nodes})")
    print(f"{'='*80}")
    print(f"{'Network':20s} {'Mean':>10s} {'Max':>10s} {'Center':>10s} {'Edge':>10s} {'E≈0':>10s}")
    print("-" * 75)

    for cls in class_order:
        if cls not in results:
            continue
        vals = []
        for m in metrics:
            r = results[cls][m]['r']
            p = results[cls][m]['p']
            sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else '   '))
            vals.append(f"{r:+.3f}{sig}")
        print(f"{cls:20s} {'  '.join(vals)}")


# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='Spectral robustness analysis for FRC-IPR correlation.')
    parser.add_argument('--n-nodes', type=int, default=1000,
                        help='Number of nodes (default: 1000)')
    parser.add_argument('--realizations', type=int, default=1000,
                        help='Network realizations per class (default: 1000)')
    parser.add_argument('--W', type=float, default=0.5,
                        help='Disorder strength (default: 0.5)')
    parser.add_argument('--n-disorder', type=int, default=5,
                        help='Disorder realizations per network (default: 5)')
    parser.add_argument('--output-dir', default='.',
                        help='Output directory for JSON file')
    args = parser.parse_args()

    print("=" * 60)
    print(f"SPECTRAL ROBUSTNESS ANALYSIS")
    print(f"  N = {args.n_nodes}, realizations = {args.realizations}")
    print(f"  W = {args.W}, disorder_avg = {args.n_disorder}")
    print("=" * 60)

    t0 = time()
    results = run_spectral_analysis(args.n_nodes, args.realizations,
                                    args.W, args.n_disorder)

    # Save
    out_path = os.path.join(args.output_dir,
                            f'spectral_robustness_n{args.n_nodes}_r{args.realizations}.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")

    # Print tables
    print_plain_table(results, args.n_nodes)
    print_latex_table(results, args.n_nodes)

    elapsed = (time() - t0) / 60
    print(f"\nTotal time: {elapsed:.1f} minutes")


if __name__ == '__main__':
    main()
