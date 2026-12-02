#!/usr/bin/env python3
"""Shared bookkeeping for experiments/2026-11-30_ollivier_reanalysis. Card R3-1.

Importable from BOTH environments of this campaign:
  * the project .venv (numpy 2.4.2, scipy 1.17.0, networkx 3.6.1): regeneration,
    reference checks, analysis, aggregate, macros;
  * env/.venv-orc (GraphRicciCurvature 0.6.1, numpy 2.2.6, scipy 1.13.1,
    networkx 3.6.1): the Ollivier-Ricci curvature only.
So this module imports numpy and networkx only (no scipy), and never imports the
2026-11-27 campaign's common.py (that is done by orc_analysis.py in the project .venv).

Holds: paths, class slugs and indices, the edge-list format (data/edges_<cls>.npz),
the canonical edge order, run records and JSON writing. Writes only inside this
campaign's folder.
"""
import datetime
import hashlib
import json
import os
import platform
import resource

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # experiment dir
EXP = os.path.abspath(os.path.join(HERE, ".."))                      # experiments/
PROJECT = os.path.abspath(os.path.join(EXP, ".."))
RES = os.path.join(HERE, "results")
DATA = os.path.join(HERE, "data")
EDGE_KAPPA = os.path.join(RES, "edge_kappa")

EXPERIMENT_ID = "2026-11-30_ollivier_reanalysis"
ADDRESSES = ["R3-1"]

SRC_CAMPAIGN = "2026-08-03_design_bootstrap_ci"
SRC = os.path.join(EXP, SRC_CAMPAIGN, "results", "bandwidth_seeded.json")
SRC_REL = f"experiments/{SRC_CAMPAIGN}/results/bandwidth_seeded.json"
SRC_SHA = "d253550a97cca91c333e7649a5e86592a7685f3db7febf8f52e0d80c6f023b11"
SRC_COMMIT = "95b8325"

SPEC_CAMPAIGN = "2026-11-27_spec_curve_reanalysis"
MOD_SRC = os.path.join(EXP, SPEC_CAMPAIGN, "results", "modularity_sbm.json")
MOD_REL = f"experiments/{SPEC_CAMPAIGN}/results/modularity_sbm.json"
MOD_SHA = "0b9c0ca408231cd0f8d38d5c0bc4732010c5392811d43add44155b4e1b443410"
COMMON_PY = os.path.join(EXP, SPEC_CAMPAIGN, "code", "common.py")
COMMON_REL = f"experiments/{SPEC_CAMPAIGN}/code/common.py"
COMMON_SHA = "84e184a21ef9a1254c84141d6c2b213c02471777c255399ff56709c5f8df342e"
SPEC_COMMIT = "3885947"

N, NG = 1000, 120
W_LIST = [0.5, 4.0, 20.0]
ALPHA = 0.5
ALPHA_V6 = 0.75
SAMPLE_SEED = 20261130          # V4/V6 edge sample (plan.md, Verification order)
SAMPLE_GRAPHS = (0, 59, 119)
SAMPLE_PER_GRAPH = 100

# the four classes of this campaign, in run.py's CLASSES order, with their ci
CLASSES = ["Erdős-Rényi", "Barabási-Albert", "SBM", "Watts-Strogatz"]
CI = {"Erdős-Rényi": 0, "Barabási-Albert": 1, "SBM": 2, "Watts-Strogatz": 4}
SLUG = {"Erdős-Rényi": "ER", "Barabási-Albert": "BA", "SBM": "SBM", "Watts-Strogatz": "WS"}
LABEL = {"Erdős-Rényi": "Erdos-Renyi", "Barabási-Albert": "Barabasi-Albert",
         "SBM": "SBM", "Watts-Strogatz": "Watts-Strogatz"}
BY_SLUG = {v: k for k, v in SLUG.items()}
RUN_ORDER = ["Watts-Strogatz", "SBM", "Barabási-Albert", "Erdős-Rényi"]  # cheapest first


# ---- hashing and time ------------------------------------------------------------------
def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def peak_memory_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # KB on Linux


# ---- archive ---------------------------------------------------------------------------
def load_archive():
    """Per-graph F, k, k2, T, B of the four classes (bandwidth_seeded.json), with sha."""
    with open(SRC, "rb") as f:
        raw = f.read()
    d = json.loads(raw.decode("utf-8"))
    out = {}
    for c in CLASSES:
        pg = d["classes"][c]["per_graph"]
        out[c] = {q: np.asarray(pg[q], dtype=float) for q in ("F", "k", "k2", "T", "B")}
    return out, sha256_bytes(raw)


def load_modularity():
    with open(MOD_SRC, "rb") as f:
        raw = f.read()
    d = json.loads(raw.decode("utf-8"))
    pg = d["per_graph"]
    return ({q: np.asarray(pg[q], dtype=float) for q in ("Q", "p_in", "p_out")},
            sha256_bytes(raw))


# ---- edge lists --------------------------------------------------------------------------
def edges_path(cls, root=None):
    return os.path.join(root or DATA, f"edges_{SLUG[cls]}.npz")


def canonical_edges(edges):
    """(E, 2) array -> each pair as (min, max), rows lexsorted. uint16, C-contiguous."""
    e = np.asarray(edges, dtype=np.int64)
    a = np.minimum(e[:, 0], e[:, 1])
    b = np.maximum(e[:, 0], e[:, 1])
    order = np.lexsort((b, a))
    return np.ascontiguousarray(np.column_stack([a[order], b[order]]).astype(np.uint16))


def pack_graphs(graphs):
    """List of nx.Graph -> dict of arrays for np.savez_compressed (format of plan.md)."""
    nodes, edges, noff, eoff = [], [], [0], [0]
    for G in graphs:
        nl = np.asarray(list(G.nodes()), dtype=np.int64)
        el = np.asarray(list(G.edges()), dtype=np.int64).reshape(-1, 2)
        if nl.max() >= 2 ** 16 or nl.min() < 0:
            raise ValueError("node label outside uint16")
        nodes.append(nl.astype(np.uint16))
        edges.append(el.astype(np.uint16))
        noff.append(noff[-1] + len(nl))
        eoff.append(eoff[-1] + len(el))
    return {"nodes": np.concatenate(nodes), "node_offsets": np.asarray(noff, dtype=np.int64),
            "edges": np.concatenate(edges), "edge_offsets": np.asarray(eoff, dtype=np.int64)}


class EdgeStore:
    """Read access to data/edges_<cls>.npz: graph i as (nodes, edges) in stored order."""

    def __init__(self, cls, root=None):
        self.cls = cls
        self.path = edges_path(cls, root)
        z = np.load(self.path)
        self.nodes = z["nodes"]
        self.noff = z["node_offsets"]
        self.edges = z["edges"]
        self.eoff = z["edge_offsets"]
        self.n_graphs = len(self.noff) - 1

    def graph_arrays(self, i):
        return (self.nodes[self.noff[i]:self.noff[i + 1]].astype(np.int64),
                self.edges[self.eoff[i]:self.eoff[i + 1]].astype(np.int64))

    def graph(self, i):
        import networkx as nx
        nl, el = self.graph_arrays(i)
        G = nx.Graph()
        G.add_nodes_from(nl.tolist())
        G.add_edges_from(el.tolist())
        return G


def structural_from_arrays(nodes, edges):
    """n, E, <k>, <k2>, T, <F> from the edge list (A and A^2, as metrics_and_bandwidth).

    Uses the node order given, as nx.to_numpy_array(G) does for the rebuilt graph.
    All per-edge quantities are integers, so the sums are exact in float64."""
    idx = {int(v): j for j, v in enumerate(nodes)}
    n = len(nodes)
    A = np.zeros((n, n))
    for u, v in edges:
        A[idx[int(u)], idx[int(v)]] = 1.0
        A[idx[int(v)], idx[int(u)]] = 1.0
    A2 = A @ A
    deg = A.sum(1)
    iu, ju = np.nonzero(np.triu(A, 1))
    E = len(iu)
    F = float((4.0 - deg[iu] - deg[ju] + 3.0 * A2[iu, ju]).mean())
    T = 3.0 * (float((A * A2).sum()) / 6.0) / E
    return {"n": n, "E": E, "k": float(deg.mean()), "k2": float((deg ** 2).mean()),
            "T": T, "F": F}


# ---- run bookkeeping ---------------------------------------------------------------------
def run_record(script, t_start_iso, t0, t1, status, exit_code, parameters, seeds, inputs,
               outputs, notes=""):
    """A run entry in the schema of experiment_log.json (assets/experiment_log_schema.md)."""
    return {
        "run_id": None,
        "script": script,
        "timestamp_start": t_start_iso,
        "timestamp_end": now_iso(),
        "wallclock_seconds": round(t1 - t0, 3),
        "peak_memory_mb": round(peak_memory_mb(), 1),
        "status": status,
        "seed": seeds,
        "parameters": parameters,
        "inputs": inputs,
        "outputs": outputs,
        "exit_code": exit_code,
        "host": platform.node(),
        "python": platform.python_version(),
        "notes": notes,
    }


def write_json(path_or_name, obj):
    path = path_or_name if os.path.isabs(path_or_name) else os.path.join(RES, path_or_name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=True)
    return path


def read_json(path_or_name):
    path = path_or_name if os.path.isabs(path_or_name) else os.path.join(RES, path_or_name)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
