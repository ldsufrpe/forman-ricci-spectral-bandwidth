#!/usr/bin/env python3
"""
Single source of truth for the manuscript tables.

Reads the seeded per-realization arrays saved by within_class_control.py
(withinclass_<class>_n{100,1000}.json) and baseline_control.py
(mix{A,B}_n{100,1000}.json), recomputes every reported statistic from ONE run,
adds percentile bootstrap 95% CIs, and emits manuscript/experimental_macros.tex
with ALL Table 1 / Table 4 / Table 5 cells as macros (referee fix: "tie all
table numbers, not just 5, to the single source of truth" + "add bootstrap CIs").

Resolves the Table-1-vs-Table-5 raw-r inconsistency by construction: both tables
are now sourced from the same seeded within-class run.

Usage:
  python stats_ci_macros.py            # B=2000 bootstrap, writes JSON + macros
"""
import json
import os
import numpy as np

from baseline_control import partial_corr, nested_regression  # reuse exact defs

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
MACROS = os.path.join(HERE, os.pardir, os.pardir, "manuscript", "experimental_macros.tex")
B = 2000
RNG = np.random.default_rng(20260620)

# class display name (in JSON) -> short macro code
CLASSES = [
    ("Erdős-Rényi", "ER"),
    ("Barabási-Albert", "BA"),
    ("SBM", "SB"),
    ("Caveman", "CV"),
    ("Watts-Strogatz", "WS"),
]


def _pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return _pearson(rx.astype(float), ry.astype(float))


def _arrays(d):
    return (np.asarray(d["frc_mean"], float), np.asarray(d["ipr"], float),
            np.asarray(d["k_mean"], float), np.asarray(d["k2_mean"], float),
            np.asarray(d["clustering"], float), np.asarray(d["tri_density"], float))


def stats_within(d):
    frc, ipr, k, k2, C, T = _arrays(d)
    return {
        "r": _pearson(frc, ipr),
        "rho": _spearman(frc, ipr),
        "pc": partial_corr(frc, ipr, [k, k2]),
        "pcC": partial_corr(frc, ipr, [k, k2, C]),
        "dR2": nested_regression(ipr, [k, k2], T)["dR2"],
    }


def boot_within(d):
    frc, ipr, k, k2, C, T = _arrays(d)
    n = len(frc)
    acc = {key: [] for key in ["r", "rho", "pc", "pcC", "dR2"]}
    for _ in range(B):
        idx = RNG.integers(0, n, n)
        f, i_, kk, k2k, Ck, Tk = frc[idx], ipr[idx], k[idx], k2[idx], C[idx], T[idx]
        acc["r"].append(_pearson(f, i_))
        acc["rho"].append(_spearman(f, i_))
        acc["pc"].append(partial_corr(f, i_, [kk, k2k]))
        acc["pcC"].append(partial_corr(f, i_, [kk, k2k, Ck]))
        acc["dR2"].append(nested_regression(i_, [kk, k2k], Tk)["dR2"])
    return {key: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for key, v in acc.items()}


def stats_t1(d):
    """Table-1 quantities only (r, rho) — needs frc_mean + ipr."""
    frc, ipr = np.asarray(d["frc_mean"], float), np.asarray(d["ipr"], float)
    return {"r": _pearson(frc, ipr), "rho": _spearman(frc, ipr)}


def boot_t1(d):
    frc, ipr = np.asarray(d["frc_mean"], float), np.asarray(d["ipr"], float)
    n = len(frc)
    acc = {"r": [], "rho": []}
    for _ in range(B):
        idx = RNG.integers(0, n, n)
        f, i_ = frc[idx], ipr[idx]
        acc["r"].append(_pearson(f, i_))
        acc["rho"].append(_spearman(f, i_))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in acc.items()}


def boot_dr(d100, d1000):
    """bootstrap CI for Delta r = r(N=1000) - r(N=100), independent resamples."""
    f100, i100 = np.asarray(d100["frc_mean"], float), np.asarray(d100["ipr"], float)
    f1k, i1k = np.asarray(d1000["frc_mean"], float), np.asarray(d1000["ipr"], float)
    n100, n1k = len(f100), len(f1k)
    drs = []
    for _ in range(B):
        a = RNG.integers(0, n100, n100)
        b = RNG.integers(0, n1k, n1k)
        drs.append(_pearson(f1k[b], i1k[b]) - _pearson(f100[a], i100[a]))
    return float(np.percentile(drs, 2.5)), float(np.percentile(drs, 97.5))


def stats_mix(d):
    frc, ipr, k, k2, C, T = _arrays(d)
    return {
        "FI": _pearson(frc, ipr),
        "CI": _pearson(C, ipr),
        "KI": _pearson(k, ipr),
        "FC": _pearson(frc, C),
        "pc": partial_corr(frc, ipr, [k, k2]),
        "pcC": partial_corr(frc, ipr, [k, k2, C]),
        "dR2": nested_regression(ipr, [k, k2], T)["dR2"],
    }


def boot_mix(d):
    frc, ipr, k, k2, C, T = _arrays(d)
    n = len(frc)
    acc = {key: [] for key in ["FI", "CI", "KI", "FC", "pc", "pcC", "dR2"]}
    for _ in range(B):
        idx = RNG.integers(0, n, n)
        f, i_, kk, k2k, Ck, Tk = frc[idx], ipr[idx], k[idx], k2[idx], C[idx], T[idx]
        acc["FI"].append(_pearson(f, i_))
        acc["CI"].append(_pearson(Ck, i_))
        acc["KI"].append(_pearson(kk, i_))
        acc["FC"].append(_pearson(f, Ck))
        acc["pc"].append(partial_corr(f, i_, [kk, k2k]))
        acc["pcC"].append(partial_corr(f, i_, [kk, k2k, Ck]))
        acc["dR2"].append(nested_regression(i_, [kk, k2k], Tk)["dR2"])
    return {key: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for key, v in acc.items()}


def load(path):
    with open(path) as f:
        return json.load(f)["data"]


def sgn(x, nd=2):
    return f"{x:+.{nd}f}"


def ci(lohi, nd=2):
    lo, hi = lohi
    return f"[{lo:+.{nd}f},\\,{hi:+.{nd}f}]"


def main():
    out = {"within": {}, "mix": {}}
    lines = [
        "% Experimental numbers - SINGLE SOURCE OF TRUTH (auto-generated).",
        "%   generated by experiments/2026-06-20_baseline_partial_control/code/stats_ci_macros.py",
        "%   from the seeded within-class + mixed-ensemble runs. DO NOT hand-edit;",
        "%   regenerate via:  python stats_ci_macros.py",
        f"%   bootstrap: B={B} percentile 95% CIs, seed 20260620.",
        "",
    ]

    # ---- within-class (Tables 1 and 5) ----
    wc = {}
    max_hw = 0.0  # max 95% CI half-width over individual r/rho coefficients
    for name, code in CLASSES:
        d100 = load(os.path.join(RES, f"withinclass_{name}_n100.json"))
        d1k = load(os.path.join(RES, f"withinclass_{name}_n1000.json"))
        s100 = stats_within(d100)              # N=100: full (Table 5 partials)
        s1k = stats_t1(d1k)                     # N=1000: Table-1 r/rho only
        b100 = boot_within(d100)
        b1k = boot_t1(d1k)
        dr = s1k["r"] - s100["r"]
        drci = boot_dr(d100, d1k)
        wc[code] = dict(s100=s100, s1k=s1k, b100=b100, b1k=b1k, dr=dr, drci=drci)
        out["within"][name] = dict(N100=s100, N1000=s1k, ci100=b100, ci1000=b1k,
                                   dr=dr, dr_ci=drci)
        for bb in (b100, b1k):
            for key in ("r", "rho"):
                max_hw = max(max_hw, (bb[key][1] - bb[key][0]) / 2.0)
        # Table 1 macros: raw r / rho at N=100 (a) and N=1000 (b), Delta r + CI
        lines += [
            f"\\newcommand{{\\Taper{code}}}{{{sgn(s100['r'])}}}    % T1 r N=100",
            f"\\newcommand{{\\Tbper{code}}}{{{sgn(s1k['r'])}}}    % T1 r N=1000",
            f"\\newcommand{{\\Tasp{code}}}{{{sgn(s100['rho'])}}}    % T1 rho N=100",
            f"\\newcommand{{\\Tbsp{code}}}{{{sgn(s1k['rho'])}}}    % T1 rho N=1000",
            f"\\newcommand{{\\Tdr{code}}}{{{sgn(dr)}}}    % T1 Delta r",
            f"\\newcommand{{\\Tdrci{code}}}{{{ci(drci)}}}    % T1 Delta r 95% CI",
            # Table 5 macros: partial r|k,k2 and triangle dR2 at N=100 (+CIs)
            f"\\newcommand{{\\Wpc{code}}}{{{sgn(s100['pc'])}}}    % T5 partial r|k,k2 N=100",
            f"\\newcommand{{\\Wpcci{code}}}{{{ci(b100['pc'])}}}    % T5 partial CI",
            f"\\newcommand{{\\Wdrtwo{code}}}{{{s100['dR2']:.2f}}}    % T5 triangle dR2 N=100",
            "",
        ]

    # round half-width UP to 2 decimals so the blanket bound is a true upper bound
    lines += [f"\\newcommand{{\\CImaxhw}}{{{np.ceil(max_hw * 100) / 100:.2f}}}"
              "    % max 95% CI half-width over individual r/rho", ""]

    # ---- mixed ensembles (Table 4 = Mix A; partial-control fig = both) ----
    mix = {}
    for mname, code in [("A", "A"), ("B", "B")]:
        d100 = load(os.path.join(RES, f"mix{mname}_n100.json"))
        d1k = load(os.path.join(RES, f"mix{mname}_n1000.json"))
        s100, s1k = stats_mix(d100), stats_mix(d1k)
        b100, b1k = boot_mix(d100), boot_mix(d1k)
        mix[code] = dict(s100=s100, s1k=s1k, b100=b100, b1k=b1k)
        out["mix"][f"Mix{code}"] = dict(N100=s100, N1000=s1k, ci100=b100, ci1000=b1k)

    A = mix["A"]
    lines += ["% Table 4 (baseline, Mix A = ER+BA+SBM): a=N100 b=N1000"]
    for key, mac in [("FI", "BF"), ("CI", "BC"), ("KI", "BK"), ("FC", "BFC")]:
        lines += [
            f"\\newcommand{{\\{mac}a}}{{{sgn(A['s100'][key])}}}    % Mix A N=100",
            f"\\newcommand{{\\{mac}b}}{{{sgn(A['s1k'][key])}}}    % Mix A N=1000",
        ]
    lines.append("")

    # ---- partial-control summary macros (keep existing names; regenerate) ----
    B_ = mix["B"]
    lines += [
        "% Partial-control summary (Fig. partial_control + text), N=1000:",
        f"\\newcommand{{\\PartialFRCdegB}}{{{sgn(B_['s1k']['pc'])}}}    % partial r(F,IPR|k,k2) Mix B",
        f"\\newcommand{{\\PartialFRCfullB}}{{{sgn(B_['s1k']['pcC'])}}}   % partial r(F,IPR|k,k2,C) Mix B",
        f"\\newcommand{{\\PartialFRCdegA}}{{{sgn(A['s1k']['pc'])}}}    % partial r(F,IPR|k,k2) Mix A",
        f"\\newcommand{{\\PartialFRCdegBci}}{{{ci(B_['b1k']['pc'])}}}   % CI",
        f"\\newcommand{{\\PartialFRCfullBci}}{{{ci(B_['b1k']['pcC'])}}}  % CI",
        f"\\newcommand{{\\PartialFRCdegAci}}{{{ci(A['b1k']['pc'])}}}    % CI",
        f"\\newcommand{{\\dRtwoB}}{{{B_['s1k']['dR2']:.2f}}}             % triangle dR2 Mix B N=1000",
        f"\\newcommand{{\\dRtwoA}}{{{A['s1k']['dR2']:.2f}}}             % triangle dR2 Mix A N=1000",
        "",
    ]

    with open(os.path.join(RES, "bootstrap_ci.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(MACROS, "w") as f:
        f.write("\n".join(lines))

    # console summary
    print("\n=== Table 1 (within-class, single source) ===")
    print(f"{'class':16s} {'r100':>7} {'r1k':>7} {'rho100':>7} {'rho1k':>7} {'dr':>7} {'dr CI':>18}")
    for name, code in CLASSES:
        w = wc[code]
        print(f"{name:16s} {w['s100']['r']:+7.3f} {w['s1k']['r']:+7.3f} "
              f"{w['s100']['rho']:+7.3f} {w['s1k']['rho']:+7.3f} {w['dr']:+7.3f} "
              f"[{w['drci'][0]:+.3f},{w['drci'][1]:+.3f}]")
    print("\n=== Table 4 (Mix A baseline) ===")
    for key, lab in [("FI", "F.IPR"), ("CI", "C.IPR"), ("KI", "k.IPR"), ("FC", "F.C")]:
        print(f"{lab:8s} N100={A['s100'][key]:+.3f} {ci(A['b100'][key],3)}   "
              f"N1000={A['s1k'][key]:+.3f} {ci(A['b1k'][key],3)}")
    print(f"\nwrote {os.path.relpath(MACROS)} + results/bootstrap_ci.json")


if __name__ == "__main__":
    main()
