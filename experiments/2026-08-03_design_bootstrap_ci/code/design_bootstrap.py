#!/usr/bin/env python3
"""
R-B1 — cluster bootstrap on DESIGN POINTS for Tables 1 and 2.

The published CIs (experimental_macros.tex, via stats_ci_macros.py) resample the
1000 realizations i.i.d. But the generators do not draw 1000 independent design
points: Barabasi-Albert takes m in [2,7] (6 levels), Watts-Strogatz takes an even
lattice degree in {4,6,8} (3 levels), and Caveman takes one of the factor pairs of
N (13 realized at N=1000, 6 at N=100). Only Erdos-Renyi and SBM sweep a continuous
parameter, and for those the realization IS the design point.

This script recomputes every Table-1 and Table-2 statistic with the bootstrap unit
changed from the realization to the design point, and reports the effective sample
size per ensemble.

Reads only archived per-graph arrays — nothing is re-run, which matters because the
graph ensembles were never seeded (see plan.md) and cannot be regenerated.

Usage:  python design_bootstrap.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.abspath(os.path.join(HERE, "..", "2026-06-20_baseline_partial_control"))
RES_SRC = os.path.join(SRC, "results")
RES = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(SRC, "code"))
from baseline_control import partial_corr, nested_regression  # noqa: E402

os.makedirs(RES, exist_ok=True)
B = 2000
SEED = 20260620

CLASSES = [
    ("Erdős-Rényi", "ER"),
    ("Barabási-Albert", "BA"),
    ("SBM", "SB"),
    ("Caveman", "CV"),
    ("Watts-Strogatz", "WS"),
]

# Cluster key per class, fixed from the generator (see plan.md), not from a heuristic.
#   "continuous" -> the design parameter is drawn from a continuous range, so each
#                   realization is its own design point and n_eff = n.
#   "degree"     -> the design parameter is discrete and determines <k>, so grouping
#                   on <k> recovers the design points exactly.
CLUSTER_KEY = {
    "Erdős-Rényi": "continuous",
    "SBM": "continuous",
    "Barabási-Albert": "degree",
    "Caveman": "degree",
    "Watts-Strogatz": "degree",
}

# Expected design-point counts, asserted as verification criterion 3.
EXPECTED_G = {
    ("Barabási-Albert", 100): 6, ("Barabási-Albert", 1000): 6,
    ("Watts-Strogatz", 100): 3, ("Watts-Strogatz", 1000): 3,
    ("Caveman", 100): 6, ("Caveman", 1000): 13,
}


# ---------- statistics (definitions identical to stats_ci_macros.py) ----------
def _pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return _pearson(rx, ry)


def _stats(frc, ipr, k, k2, C, T, full):
    """Table-1 stats always; Table-2 stats only when clustering/T are available."""
    out = {"r": _pearson(frc, ipr), "rho": _spearman(frc, ipr)}
    if full:
        out["pc"] = partial_corr(frc, ipr, [k, k2])
        out["pcC"] = partial_corr(frc, ipr, [k, k2, C])
        out["dR2"] = nested_regression(ipr, [k, k2], T)["dR2"]
    return out


def _load(name, N):
    with open(os.path.join(RES_SRC, f"withinclass_{name}_n{N}.json")) as f:
        d = json.load(f)["data"]
    full = "clustering" in d and "tri_density" in d
    arr = lambda key: np.asarray(d[key], float)  # noqa: E731
    return (arr("frc_mean"), arr("ipr"), arr("k_mean"), arr("k2_mean"),
            arr("clustering") if full else None,
            arr("tri_density") if full else None, full)


# ---------- design-point assignment ----------
def clusters_of(name, N, k):
    """Return an integer cluster label per realization, and the number of clusters."""
    if CLUSTER_KEY[name] == "continuous":
        return np.arange(len(k)), len(k)          # realization == design point
    _, labels = np.unique(np.round(k, 9), return_inverse=True)
    return labels, int(labels.max()) + 1


# ---------- bootstrap ----------
def boot(frc, ipr, k, k2, C, T, full, labels, G, rng, clustered):
    """Percentile bootstrap. clustered=True resamples design points (carrying all
    their realizations); clustered=False resamples realizations i.i.d."""
    n = len(frc)
    members = [np.flatnonzero(labels == g) for g in range(G)] if clustered else None
    keys = ["r", "rho"] + (["pc", "pcC", "dR2"] if full else [])
    acc = {key: [] for key in keys}
    degenerate = 0
    for _ in range(B):
        if clustered:
            drawn = rng.integers(0, G, G)
            idx = np.concatenate([members[g] for g in drawn])
        else:
            idx = rng.integers(0, n, n)
        f, i_, kk, k2k = frc[idx], ipr[idx], k[idx], k2[idx]
        # a resample with no predictor variance has no defined correlation
        if np.ptp(f) == 0 or np.ptp(i_) == 0:
            degenerate += 1
            continue
        Ck = C[idx] if full else None
        Tk = T[idx] if full else None
        s = _stats(f, i_, kk, k2k, Ck, Tk, full)
        for key in keys:
            acc[key].append(s[key])
    ci = {}
    for key, v in acc.items():
        v = np.asarray([x for x in v if np.isfinite(x)])
        ci[key] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) \
            if len(v) else (float("nan"), float("nan"))
    return ci, degenerate


def hw(lohi):
    return (lohi[1] - lohi[0]) / 2.0


def main():
    out = {"B": B, "seed": SEED, "classes": {}}
    print(f"{'class':17s} {'N':>5} {'n':>5} {'G':>4} {'stat':>5} "
          f"{'point':>8} {'iid CI':>18} {'clustered CI':>18} {'infl':>6} {'n_eff':>7}")
    print("-" * 104)

    for name, code in CLASSES:
        for N in (100, 1000):
            frc, ipr, k, k2, C, T, full = _load(name, N)
            labels, G = clusters_of(name, N, k)
            exp = EXPECTED_G.get((name, N))
            if exp is not None and G != exp:
                raise AssertionError(f"[verif 3] {name} N={N}: G={G}, expected {exp}")
            n = len(frc)
            pt = _stats(frc, ipr, k, k2, C, T, full)
            # independent RNG streams so the two bootstraps are not coupled
            ci_i, _ = boot(frc, ipr, k, k2, C, T, full, labels, G,
                           np.random.default_rng(SEED), clustered=False)
            ci_c, deg = boot(frc, ipr, k, k2, C, T, full, labels, G,
                             np.random.default_rng(SEED + 1), clustered=True)
            rec = {"n": n, "n_clusters": G, "cluster_key": CLUSTER_KEY[name],
                   "degenerate_resamples": deg, "point": pt,
                   "ci_iid": ci_i, "ci_clustered": ci_c, "n_eff": {},
                   "inflation": {}}
            for key in pt:
                hi_, hc_ = hw(ci_i[key]), hw(ci_c[key])
                infl = hc_ / hi_ if hi_ > 0 else float("nan")
                neff = n / infl**2 if np.isfinite(infl) and infl > 0 else float("nan")
                rec["inflation"][key] = float(infl)
                rec["n_eff"][key] = float(neff)
                print(f"{name:17s} {N:>5} {n:>5} {G:>4} {key:>5} "
                      f"{pt[key]:+8.4f} [{ci_i[key][0]:+7.4f},{ci_i[key][1]:+7.4f}] "
                      f"[{ci_c[key][0]:+7.4f},{ci_c[key][1]:+7.4f}] "
                      f"{infl:6.2f} {neff:7.1f}")
            if deg:
                print(f"{'':17s} {N:>5}   ({deg} degenerate resamples discarded)")
            out["classes"].setdefault(name, {})[f"N{N}"] = rec
        print("-" * 104)

    with open(os.path.join(RES, "design_bootstrap.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nwrote results/design_bootstrap.json")


if __name__ == "__main__":
    main()
