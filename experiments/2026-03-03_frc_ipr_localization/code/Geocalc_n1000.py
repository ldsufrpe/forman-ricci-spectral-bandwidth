
import numpy as np
import networkx as nx
from scipy import linalg
from scipy.stats import pearsonr, spearmanr
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')
import json

# Set style for publication-quality figures
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'figure.figsize': (8, 6),
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# =============================================================================
# SECTION 1: CORE FUNCTIONS
# =============================================================================


def factor_pairs(k):
    pairs = []
    for n in range(2, int(k**0.5) + 1):
        if k % n == 0:
            m = k // n
            pairs.append((n, m))
            if n != m:
                pairs.append((m, n))
    return pairs
    


def forman_ricci_curvature(G):
    """
    Compute Forman-Ricci Curvature for all edges in a graph.
    
    The Forman-Ricci curvature is a discrete analog of Ricci curvature from
    differential geometry. For an edge (u,v), it measures the "curvature"
    based on the local connectivity structure.
    
    Formula: F(u,v) = 4 - deg(u) - deg(v) + 3 * |triangles containing (u,v)|
    
    Interpretation:
    - Positive curvature: edge is part of many triangles (clustered region)
    - Negative curvature: edge connects nodes with many other connections
      but few shared neighbors (bridge-like, bottleneck)
    - Zero curvature: balanced structure
    
    Parameters:
    -----------
    G : networkx.Graph
        Input graph
        
    Returns:
    --------
    dict : Dictionary mapping edge tuples to curvature values
    """
    frc = {}
    for u, v in G.edges():
        # Count triangles: neighbors shared by both endpoints
        neighbors_u = set(G.neighbors(u))
        neighbors_v = set(G.neighbors(v))
        triangles = len(neighbors_u & neighbors_v)
        
        # Forman-Ricci formula
        frc[(u, v)] = 4 - G.degree(u) - G.degree(v) + 3 * triangles
    
    return frc


def build_tight_binding_hamiltonian(G, W):
    """
    Construct a tight-binding Hamiltonian with Anderson disorder.
    
    The tight-binding model is a fundamental model in condensed matter physics
    that describes how quantum particles (like electrons) move on a lattice
    or network. Each node represents a "site" where a particle can be located.
    
    The Hamiltonian matrix H has:
    - Off-diagonal elements H[i,j] = -1 if nodes i,j are connected (hopping)
    - Diagonal elements H[i,i] = random value in [-W, W] (on-site disorder)
    
    The parameter W controls disorder strength:
    - W = 0: no disorder, extended (delocalized) states
    - W > 0: disorder causes localization (Anderson localization)
    - Larger W: stronger localization
    
    Parameters:
    -----------
    G : networkx.Graph
        The network structure
    W : float
        Disorder strength (half-width of uniform distribution)
        
    Returns:
    --------
    H : numpy.ndarray
        The Hamiltonian matrix (N x N)
    nodes : list
        List of node labels in order
    node_idx : dict
        Mapping from node label to matrix index
    """
    N = G.number_of_nodes()
    nodes = list(G.nodes())
    node_idx = {n: i for i, n in enumerate(nodes)}
    
    # Initialize Hamiltonian
    H = np.zeros((N, N))
    
    # Off-diagonal: hopping terms (-1 for connected nodes)
    for u, v in G.edges():
        i, j = node_idx[u], node_idx[v]
        H[i, j] = -1.0
        H[j, i] = -1.0
    
    # Diagonal: random on-site energies (Anderson disorder)
    np.fill_diagonal(H, np.random.uniform(-W, W, N))
    
    return H, nodes, node_idx


def compute_localization_metrics(H):
    """
    Compute localization metrics from the Hamiltonian eigenstates.
    
    We diagonalize H to get eigenvalues (energies) and eigenvectors (states).
    For each eigenstate ψ, we compute the Inverse Participation Ratio (IPR):
    
        IPR = Σ_i |ψ_i|^4
    
    The IPR measures how "spread out" a quantum state is:
    - IPR ≈ 1/N for completely delocalized state (spread over all N sites)
    - IPR ≈ 1 for completely localized state (concentrated on one site)
    
    The Participation Ratio PR = 1/IPR gives the effective number of sites
    occupied by the state.
    
    Parameters:
    -----------
    H : numpy.ndarray
        Hamiltonian matrix
        
    Returns:
    --------
    dict with keys:
        'iprs': list of IPR for each eigenstate
        'mean_ipr': average IPR across all states
        'max_ipr': maximum IPR (most localized state)
        'eigvals': eigenvalues (energies)
        'eigvecs': eigenvectors (states)
    """
    N = H.shape[0]
    
    # Diagonalize Hamiltonian
    eigvals, eigvecs = linalg.eigh(H)
    
    # Compute IPR for each eigenstate
    iprs = []
    for i in range(N):
        psi = eigvecs[:, i]
        ipr = np.sum(np.abs(psi)**4)
        iprs.append(ipr)
    
    return {
        'iprs': iprs,
        'mean_ipr': np.mean(iprs),
        'max_ipr': np.max(iprs),
        'eigvals': eigvals,
        'eigvecs': eigvecs
    }


def get_network_metrics(G):
    """
    Compute various network metrics for comparison with FRC.
    
    Parameters:
    -----------
    G : networkx.Graph
        
    Returns:
    --------
    dict with network metrics
    """
    frc = forman_ricci_curvature(G)
    frc_values = list(frc.values())
    
    return {
        'N': G.number_of_nodes(),
        'M': G.number_of_edges(),
        'avg_degree': 2 * G.number_of_edges() / G.number_of_nodes(),
        'clustering': nx.average_clustering(G),
        'frc_mean': np.mean(frc_values),
        'frc_min': np.min(frc_values),
        'frc_max': np.max(frc_values),
        'frc_std': np.std(frc_values)
    }


# =============================================================================
# SECTION 2: NETWORK GENERATORS
# =============================================================================

def create_sbm(n_communities, nodes_per_community, p_in, p_out):
    """
    Create a Stochastic Block Model network.
    
    SBM generates networks with community structure:
    - Nodes within the same community connect with probability p_in
    - Nodes in different communities connect with probability p_out
    - When p_in >> p_out, communities are well-separated
    
    Parameters:
    -----------
    n_communities : int
        Number of communities
    nodes_per_community : int
        Nodes per community
    p_in : float
        Intra-community connection probability
    p_out : float
        Inter-community connection probability
        
    Returns:
    --------
    G : networkx.Graph
    """
    sizes = [nodes_per_community] * n_communities
    probs = np.full((n_communities, n_communities), p_out)
    np.fill_diagonal(probs, p_in)
    return nx.stochastic_block_model(sizes, probs)


# =============================================================================
# SECTION 3: MAIN EXPERIMENTS
# =============================================================================

def experiment_frc_ipr_correlation(n_nodes=1000,n_realizations=100, W=0.5):
    """
    Main experiment: Measure correlation between FRC and IPR across
    different network classes.
    """
    print("=" * 70)
    print("EXPERIMENT: FRC-IPR Correlation Across Network Classes")
    print("=" * 70)
    
    results = {}
    Pairs=factor_pairs(n_nodes)
    # Test each network class
    network_classes = {
        'Erdős-Rényi': lambda: nx.erdos_renyi_graph(n_nodes, np.random.uniform(0.005, 0.030)),
        'Barabási-Albert': lambda: nx.barabasi_albert_graph(n_nodes, np.random.randint(2, 8)),
        'SBM': lambda: create_sbm(4, 250, np.random.uniform(0.03, 0.07), np.random.uniform(0.002, 0.015)),
        #'Caveman': lambda: nx.connected_caveman_graph(np.random.randint(10, 25), np.random.randint(30, 50)),
        'Caveman': lambda: nx.connected_caveman_graph(*Pairs[np.random.randint(len(Pairs))]),
        'Watts-Strogatz': lambda: nx.watts_strogatz_graph(n_nodes, np.random.randint(4, 10), np.random.uniform(0.1, 0.5))
    }
    
    for class_name, generator in network_classes.items():
        frc_list = []
        ipr_list = []
        
        for _ in range(n_realizations):
            # Generate network
            G = generator()
            
            # Ensure connectivity
            if not nx.is_connected(G):
                G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
            
            if G.number_of_nodes() < 300:
                continue
            
            # Get FRC
            metrics = get_network_metrics(G)
            frc_list.append(metrics['frc_mean'])
            
            # Get IPR (average over a few disorder realizations)
            iprs = []
            for _ in range(5):
                H, _, _ = build_tight_binding_hamiltonian(G, W)
                loc_metrics = compute_localization_metrics(H)
                iprs.append(loc_metrics['mean_ipr'])
            ipr_list.append(np.mean(iprs))
        
        # Compute correlation
        if len(frc_list) > 10:
            r, p = pearsonr(frc_list, ipr_list)
            results[class_name] = {
                'r': r, 'p': p, 'n': len(frc_list),
                'frc': frc_list, 'ipr': ipr_list
            }
            sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
            print(f"{class_name:20s}: r = {r:+.3f}, p = {p:.6f} {sig}")
    
    return results


def experiment_watts_strogatz_transition(n_nodes=1000,n_realizations=100, W=0.5):
    """
    Investigate the correlation transition as Watts-Strogatz networks
    go from regular (p=0) to random (p=1).
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT: Watts-Strogatz Transition")
    print("=" * 70)
    
    p_values = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    results = []
    
    for p_rewire in p_values:
        frc_list = []
        ipr_list = []
        
        for k in [4, 6, 8, 10]:  # Vary degree
            for _ in range(n_realizations // 4):
                G = nx.watts_strogatz_graph(n_nodes, k, p_rewire)
                
                metrics = get_network_metrics(G)
                frc_list.append(metrics['frc_mean'])
                
                H, _, _ = build_tight_binding_hamiltonian(G, W)
                loc_metrics = compute_localization_metrics(H)
                ipr_list.append(loc_metrics['mean_ipr'])
        
        r, p = pearsonr(frc_list, ipr_list)
        results.append({'p_rewire': p_rewire, 'r': r, 'p_val': p})
        print(f"p = {p_rewire:.2f}: r = {r:+.3f}")
    
    return results

def experiment_disorder_dependence(n_nodes=1000,n_realizations=100):
    """
    Study how the FRC-IPR correlation depends on disorder strength W.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT: Disorder Dependence")
    print("=" * 70)
    
    W_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    results = {}
    Pairs=factor_pairs(n_nodes)
    for class_name, generator in [
        ('Erdős-Rényi', lambda: nx.erdos_renyi_graph(n_nodes, np.random.uniform(0.008, 0.025))),
        #('Caveman', lambda: nx.connected_caveman_graph(np.random.randint(15, 25), np.random.randint(35, 50)))
        ('Caveman',lambda: nx.connected_caveman_graph(*Pairs[np.random.randint(len(Pairs))]))
    ]:
        results[class_name] = []
        
        for W in W_values:
            frc_list = []
            ipr_list = []
            
            for _ in range(n_realizations):
                G = generator()
                if not nx.is_connected(G):
                    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
                if G.number_of_nodes() < 300:
                    continue
                
                metrics = get_network_metrics(G)
                frc_list.append(metrics['frc_mean'])
                
                H, _, _ = build_tight_binding_hamiltonian(G, W)
                loc_metrics = compute_localization_metrics(H)
                ipr_list.append(loc_metrics['mean_ipr'])
            
            r, p = pearsonr(frc_list, ipr_list)
            results[class_name].append({'W': W, 'r': r})
        
        print(f"\n{class_name}:")
        for res in results[class_name]:
            print(f"  W = {res['W']:5.1f}: r = {res['r']:+.3f}")
    
    return results


def experiment_frc_vs_clustering(n_nodes=1000,n_realizations=100, W=0.5):
    """
    Compare FRC with clustering coefficient as predictors of localization.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT: FRC vs Clustering as Predictors")
    print("=" * 70)
    
    frc_list = []
    clust_list = []
    ipr_list = []


    for _ in range(n_realizations):
        # Generate random network from mixed classes
        r = np.random.random()
        if r < 0.33:
            G = nx.barabasi_albert_graph(n_nodes, np.random.randint(2, 8))
        elif r < 0.66:
            G = nx.erdos_renyi_graph(n_nodes, np.random.uniform(0.005, 0.030))
        else:
            G = create_sbm(4, 250, np.random.uniform(0.03, 0.07), np.random.uniform(0.002, 0.015))
        
        if not nx.is_connected(G):
            G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        if G.number_of_nodes() < 300:
            continue
        
        metrics = get_network_metrics(G)
        frc_list.append(metrics['frc_mean'])
        clust_list.append(metrics['clustering'])
        
        H, _, _ = build_tight_binding_hamiltonian(G, W)
        loc_metrics = compute_localization_metrics(H)
        ipr_list.append(loc_metrics['mean_ipr'])
    
    r_frc, p_frc = pearsonr(frc_list, ipr_list)
    r_clust, p_clust = pearsonr(clust_list, ipr_list)
    r_frc_clust, _ = pearsonr(frc_list, clust_list)
    
    print(f"FRC vs IPR:        r = {r_frc:+.3f} (p = {p_frc:.6f})")
    print(f"Clustering vs IPR: r = {r_clust:+.3f} (p = {p_clust:.6f})")
    print(f"FRC vs Clustering: r = {r_frc_clust:+.3f}")
    
    return {
        'frc': frc_list, 'clustering': clust_list, 'ipr': ipr_list,
        'r_frc': r_frc, 'r_clust': r_clust, 'r_frc_clust': r_frc_clust
    }
# Convert numpy arrays to lists
from time import time
def convert_numpy(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

def write_dict(dictionary,json_file):
    with open(json_file, "w") as f:
        json.dump(dictionary, f, default=convert_numpy)
        
def read_dict(json_file):
    with open(json_file, "r") as f:
        loaded_data = json.load(f)
    return loaded_data

def compute_and_save_results(n_nodes=1000,n_realizations=50):
    exp_info=f"_n_nodes_{n_nodes}_realizations_{n_realizations}"

    t0=time()
    correlation_results = experiment_frc_ipr_correlation(n_nodes=n_nodes,n_realizations=n_realizations)
    ws_results = experiment_watts_strogatz_transition(n_nodes=n_nodes,n_realizations=n_realizations)
    disorder_results = experiment_disorder_dependence(n_nodes=n_nodes,n_realizations=n_realizations)
    comparison_results = experiment_frc_vs_clustering(n_nodes=n_nodes,n_realizations=n_realizations)

    write_dict(correlation_results,"correlation_results"+exp_info+".json")
    write_dict(ws_results,"ws_results"+exp_info+".json")
    write_dict(comparison_results,"comparison_results"+exp_info+".json")
    write_dict(disorder_results,"disorder_results"+exp_info+".json")
    t1=time()
    print(f"Total processing time: {(t1-t0)/60} minutes.")

n_nodes=1000
n_realizations=1000

compute_and_save_results(n_nodes,n_realizations)