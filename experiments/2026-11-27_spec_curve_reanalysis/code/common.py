#!/usr/bin/env python3
"""Shared machinery for experiments/2026-11-27_spec_curve_reanalysis.

Re-analysis of experiments/2026-08-03_design_bootstrap_ci/results/bandwidth_seeded.json
(120 seeded graphs per class, N = 1000, per-graph F, k, k2, T, B and per-graph mean IPR
at W = 0.5, 4, 20). Nothing here diagonalizes H or recomputes an IPR.

Answers Physica A review cards R2-4, R4-6, R4-3, R2-3 and R4-5 (see plan.md).

What lives here, and why it is shared:
  * loading the archived source and pinning it by sha256;
  * the nine control specifications, fixed in plan.md before running;
  * residualization, partial correlation and tolerance;
  * the bootstrap, copied from rerun_bandwidth_seeded.py so that the published
    specification (S1) reproduces the archived intervals to the last digit
    (verification step V2 proves it);
  * the summary rule of plan.md, Method (1), and nothing else.

Every analysis script imports this module, so the statistic that V1 and V2 validate
on S1 is the very function the analysis uses on S2-S9.
"""
import datetime
import hashlib
import json
import os
import platform
import resource

import numpy as np
from scipy.stats import t as tdist

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # experiment dir
EXP = os.path.abspath(os.path.join(HERE, ".."))                      # experiments/
PROJECT = os.path.abspath(os.path.join(EXP, ".."))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")

EXPERIMENT_ID = "2026-11-27_spec_curve_reanalysis"
SRC_CAMPAIGN = "2026-08-03_design_bootstrap_ci"
SRC = os.path.join(EXP, SRC_CAMPAIGN, "results", "bandwidth_seeded.json")
SRC_REL = f"experiments/{SRC_CAMPAIGN}/results/bandwidth_seeded.json"
SRC_COMMIT = "95b8325"

# ---- fixed by plan.md ---------------------------------------------------------------
N, NG = 1000, 120
W_LIST = [0.5, 4.0, 20.0]
B_BOOT = 2000
SEED_IID = 20260620          # = rerun_bandwidth_seeded.py SEED
SEED_CLU = SEED_IID + 1      # = rerun_bandwidth_seeded.py SEED + 1
TOL_MIN = 0.1                # tolerance threshold (VIF 10), inherited, not chosen here

CLASSES = ["Erdős-Rényi", "Barabási-Albert", "SBM", "Caveman", "Watts-Strogatz"]

# ASCII slugs and labels, identical to design_bootstrap_ci/code/build_aggregate.py
SLUG = {
    "Erdős-Rényi": ("ER", "Erdos-Renyi"),
    "Barabási-Albert": ("BA", "Barabasi-Albert"),
    "SBM": ("SBM", "SBM"),
    "Caveman": ("Caveman", "Caveman"),
    "Watts-Strogatz": ("WS", "Watts-Strogatz"),
}

# Cluster keys of the source campaign, verbatim from
# 2026-08-03_design_bootstrap_ci/code/rerun_bandwidth_seeded.py:55-58
CLUSTER_KEY = {"Erdős-Rényi": "continuous", "SBM": "continuous",
               "Barabási-Albert": "degree", "Caveman": "degree",
               "Watts-Strogatz": "degree"}
EXPECTED_G = {"Erdős-Rényi": 120, "Barabási-Albert": 6, "SBM": 120,
              "Caveman": 13, "Watts-Strogatz": 3}

SPEC_IDS = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"]
SPEC_LABEL = {   # ASCII, for CSV and JSON
    "S1": "{<k>, <k2>, B} (published)",
    "S2": "{<k>, <k>^2, B}",
    "S3": "{<k2>/<k>}",
    "S4": "{<k2>/<k>, B}",
    "S5": "{<k>, <k2>/<k>, B}",
    "S6": "{B, B^2}",
    "S7": "{<k2>/<k>, (<k2>/<k>)^2, B}",
    "S8": "{B, B^2, B^3}",
    "S9": "{1/B^2}",
}

STATUSES = ["supports_positive", "supports_negative", "null", "unidentified",
            "no_interval"]


# ---- copied verbatim from rerun_bandwidth_seeded.py ----------------------------------
def clusters_of(name, k):
    """rerun_bandwidth_seeded.py:60, verbatim."""
    if CLUSTER_KEY[name] == "continuous":
        return np.arange(len(k)), len(k)
    _, lab = np.unique(np.round(k, 9), return_inverse=True)
    return lab, int(lab.max()) + 1


def partial_p(r, n, q):
    """rerun_bandwidth_seeded.py:67, verbatim. Two-sided p for a partial correlation
    with q controls."""
    df = n - q - 2
    if df <= 0 or not np.isfinite(r) or abs(r) >= 1:
        return float("nan"), float("nan"), df
    tstat = r * np.sqrt(df / (1 - r * r))
    return float(tstat), float(2 * tdist.sf(abs(tstat), df)), df


def boot_ci(stat, n, labels, G, clustered, rng, degenerate=None, n_boot=B_BOOT):
    """Percentile bootstrap, generalized from rerun_bandwidth_seeded.py:96.

    The index generator and the skip rule are the source's, unchanged: a clustered
    resample draws G design points with replacement and carries all members of each;
    an iid resample draws n rows. A degenerate resample is skipped but its draws are
    still consumed, so the RNG stream stays aligned with the source.

    `stat(idx)` may return a scalar or a 1-D array; a resample is kept only if every
    component is finite. Returns (lo, hi, n_valid) with lo and hi as 1-D arrays.
    """
    members = [np.flatnonzero(labels == g) for g in range(G)] if clustered else None
    vals = []
    for _ in range(n_boot):
        if clustered:
            idx = np.concatenate([members[g] for g in rng.integers(0, G, G)])
        else:
            idx = rng.integers(0, n, n)
        if degenerate is not None and degenerate(idx):
            continue
        v = np.atleast_1d(np.asarray(stat(idx), dtype=float))
        if np.all(np.isfinite(v)):
            vals.append(v)
    if not vals:
        return np.array([np.nan]), np.array([np.nan]), 0
    V = np.vstack(vals)
    return np.percentile(V, 2.5, axis=0), np.percentile(V, 97.5, axis=0), len(vals)


# ---- source --------------------------------------------------------------------------
def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def load_source(path=SRC):
    """Return (data, sha256, raw_json).

    data[class] = {"F","k","k2","T","B": ndarray(120), "ipr": {W: ndarray(120)}}.
    raw_json is the parsed file, kept for verification against archived values.
    """
    with open(path, "rb") as f:
        raw = f.read()
    digest = sha256_bytes(raw)
    d = json.loads(raw.decode("utf-8"))
    data = {}
    for c in CLASSES:
        rec = d["classes"][c]
        pg = rec["per_graph"]
        entry = {q: np.asarray(pg[q], dtype=float) for q in ("F", "k", "k2", "T", "B")}
        entry["ipr"] = {W: np.asarray(rec["perW"][str(W)]["ipr"], dtype=float)
                        for W in W_LIST}
        data[c] = entry
    return data, digest, d


# ---- specifications ------------------------------------------------------------------
def zscore(x):
    x = np.asarray(x, dtype=float)
    sd = x.std()
    if not sd > 0:
        raise ValueError("constant column cannot be standardized")
    return (x - x.mean()) / sd


def spec_columns(spec_id, d, raw=False):
    """Control columns of one specification (plan.md, specification table).

    raw=False (the analysis): polynomial terms are built from the centred, scaled base
    variable, then every column is standardized with full-sample constants. Both steps
    are affine maps that leave the column span with intercept unchanged, so residuals
    are those of the raw forms; they only keep the design well conditioned.
    raw=True: raw powers, no standardization. Used only by V3 as the reference.
    """
    k, k2, B = d["k"], d["k2"], d["B"]
    rho = k2 / k
    base = (lambda x: x) if raw else zscore
    if spec_id == "S1":
        cols = [k, k2, B]
    elif spec_id == "S2":
        kt = base(k)
        cols = [kt, kt ** 2, B]
    elif spec_id == "S3":
        cols = [rho]
    elif spec_id == "S4":
        cols = [rho, B]
    elif spec_id == "S5":
        cols = [k, rho, B]
    elif spec_id == "S6":
        bt = base(B)
        cols = [bt, bt ** 2]
    elif spec_id == "S7":
        rt = base(rho)
        cols = [rt, rt ** 2, B]
    elif spec_id == "S8":
        bt = base(B)
        cols = [bt, bt ** 2, bt ** 3]
    elif spec_id == "S9":
        cols = [1.0 / B ** 2]
    else:
        raise KeyError(spec_id)
    if raw:
        return np.column_stack(cols)
    return np.column_stack([zscore(c) for c in cols])


# ---- regression primitives -----------------------------------------------------------
def design(Z):
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 1:
        Z = Z[:, None]
    return np.column_stack([np.ones(Z.shape[0]), Z])


def resid(Y, X):
    """OLS residuals of Y (vector or matrix of columns) on X, by SVD (lstsq)."""
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return Y - X @ beta


def pearson(a, b):
    a = np.asarray(a, dtype=float) - np.mean(a)
    b = np.asarray(b, dtype=float) - np.mean(b)
    den = np.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / den) if den > 0 else float("nan")


def partial_r(x, y, Z):
    """Pearson r of the residuals of x and y on [1 | Z] (Frisch-Waugh-Lovell)."""
    E = resid(np.column_stack([x, y]), design(Z))
    return pearson(E[:, 0], E[:, 1])


def r2_on(y, Z):
    y = np.asarray(y, dtype=float)
    e = resid(y, design(Z))
    yc = y - y.mean()
    sst = float(yc @ yc)
    return float(1.0 - float(e @ e) / sst) if sst > 0 else float("nan")


def tolerance(x, Z):
    """1 - R^2(x on [1 | Z])."""
    return 1.0 - r2_on(x, Z)


# ---- summary rule (plan.md, Method 1) ------------------------------------------------
def spec_status(lo, hi, tol):
    if not np.isfinite(tol) or tol < TOL_MIN:
        return "unidentified"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "no_interval"
    if lo > 0:
        return "supports_positive"
    if hi < 0:
        return "supports_negative"
    return "null"


def classify(statuses, rs):
    """Label of one (class, W) cell from the per-specification statuses."""
    n = len(statuses)
    counts = {s: statuses.count(s) for s in STATUSES}
    if counts["supports_positive"] == n:
        label = "robust_positive"
    elif counts["supports_negative"] == n:
        label = "robust_negative"
    elif counts["null"] == n:
        label = "null_in_all"
    elif counts["unidentified"] == n:
        label = "unidentified_in_all"
    else:
        label = "specification_dependent"
    finite = [r for r in rs if np.isfinite(r)]
    return (label, counts,
            float(min(finite)) if finite else float("nan"),
            float(max(finite)) if finite else float("nan"))


def label_counts_str(counts):
    return ";".join(f"{k}={v}" for k, v in counts.items() if v)


def partial_cell(x, y, Z, labels, G, tol):
    """Point estimate, analytic test and both bootstrap intervals of r(x, y | Z).

    Seeds are fixed per call (SEED_IID, SEED_CLU), as in the source, so every
    specification, every W and every direction sees the same resample indices.
    """
    n = len(x)
    q = np.asarray(Z).shape[1] if np.asarray(Z).ndim == 2 else 1
    r = partial_r(x, y, Z)
    tstat, p, df = partial_p(r, n, q)

    def stat(idx):
        return partial_r(x[idx], y[idx], Z[idx])

    def degenerate(idx):
        return np.ptp(x[idx]) == 0 or np.ptp(y[idx]) == 0

    lo_i, hi_i, nv_i = boot_ci(stat, n, labels, G, False,
                               np.random.default_rng(SEED_IID), degenerate)
    lo_c, hi_c, nv_c = boot_ci(stat, n, labels, G, True,
                               np.random.default_rng(SEED_CLU), degenerate)
    return {
        "r": r, "t": tstat, "p": p, "df": df, "q": q,
        "ci_iid": [float(lo_i[0]), float(hi_i[0])], "n_valid_iid": nv_i,
        "ci_clustered": [float(lo_c[0]), float(hi_c[0])], "n_valid_clustered": nv_c,
        "status": spec_status(float(lo_c[0]), float(hi_c[0]), tol),
    }


# ---- run bookkeeping -----------------------------------------------------------------
def now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def peak_memory_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # KB on Linux


def run_record(run_id, script, t_start_iso, t0, t1, status, exit_code, parameters,
               seeds, outputs, notes=""):
    """A run entry in the schema of experiment_log.json (assets/experiment_log_schema.md)."""
    return {
        "run_id": run_id,
        "script": script,
        "timestamp_start": t_start_iso,
        "timestamp_end": now_iso(),
        "wallclock_seconds": round(t1 - t0, 3),
        "peak_memory_mb": round(peak_memory_mb(), 1),
        "status": status,
        "seed": seeds,
        "parameters": parameters,
        "inputs": {"data_files": [SRC_REL]},
        "outputs": outputs,
        "exit_code": exit_code,
        "host": platform.node(),
        "notes": notes,
    }


def write_json(name, obj):
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=True)
    return path
