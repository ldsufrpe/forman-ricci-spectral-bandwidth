#!/usr/bin/env python3
"""Emit manuscript/orc_macros.tex: the numbers of this campaign for S5c. Card R3-1.

Method (5) of plan.md (P5). Nothing is recomputed: every value is read from this
campaign's results/*.json and cross-checked against results/aggregate.csv. Pattern of
experiments/2026-11-27_spec_curve_reanalysis/code/spec_macros.py (formatters copied).

Writes
  manuscript/orc_macros.tex                 the macros (the ONLY write under manuscript/)
  results/orc_macros_provenance.csv         one row per macro: printed, raw, source, rule
  results/texcheck/orc_macros_test.tex/.log standalone compile (the manuscript is not
                                            compiled, and main.tex does not \\input this)
  results/orc_macros_checks.json            V10 and V11, with run record

V10: (a) every primary value equals its aggregate.csv row to 1e-12; (b) no printed bound
     contradicts its status (108 curve cells, 81 sensitivity cells); (c) rounding rules;
     (d) no name collision with the macro files and the main/SM preambles.
V11: write, round trip (720 definitions, 720 provenance rows), standalone pdflatex with
     every macro typeset once.

Run:  ../../../.venv/bin/python orc_macros.py
"""
import csv
import math
import os
import re
import subprocess
import sys
import time
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_orc as O  # noqa: E402

MS = os.path.join(O.PROJECT, "manuscript")
OUT = os.path.join(MS, "orc_macros.tex")
PROV = os.path.join(O.RES, "orc_macros_provenance.csv")
TEXDIR = os.path.join(O.RES, "texcheck")
EXPECTED_N = 720
EXISTING_FILES = ["experimental_macros.tex", "c_macros.tex", "bw_macros.tex",
                  "revision_macros.tex", "spec_macros.tex", "main.tex", "supplementary.tex"]
WSUF = {"0.5": "weak", "4.0": "mid", "20.0": "strong"}
SPEC_WORD = {"S1": "Sone", "S2": "Stwo", "S3": "Sthree", "S4": "Sfour", "S5": "Sfive",
             "S6": "Ssix", "S7": "Sseven", "S8": "Seight", "S9": "Snine"}
XW = {"F": "Curv", "B": "Band", "k": "Deg", "k2": "Degsq", "rho": "Ratio", "T": "Tri"}
X_LABEL = {"F": "<F>", "B": "B", "k": "<k>", "k2": "<k2>", "rho": "<k2>/<k>", "T": "T",
           "Q": "Q"}
LABEL_WORDS = {"robust_positive": "robust positive", "robust_negative": "robust negative",
               "null_in_all": "null in all", "unidentified_in_all": "unidentified in all",
               "specification_dependent": "specification-dependent"}
COUNT_WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight",
               "nine"]
TEXT_FAMILIES = ("OrcLabel", "OrcNpos", "OrcNneg", "OrcNnull", "OrcNunid", "OrcSensLabel",
                 "OrcSensNpos", "OrcSensNneg", "OrcSensNnull", "OrcSensNunid")
CLU = "cluster_bootstrap_design"


# ---------------------------------------------------------------- formatting (copied)
def _fmt(x, d, signed):
    return f"{x:+.{d}f}" if signed else f"{x:.{d}f}"


def fmt_sym(x, d, signed, dmax=4):
    """spec_macros.py:86, verbatim."""
    x = float(x)
    if x == 0.0:
        return _fmt(0.0, d, signed), "exact zero"
    for dd in range(d, dmax + 1):
        s = _fmt(x, dd, signed)
        v = float(s)
        if v != 0.0 and (v > 0) == (x > 0):
            return s, ("symmetric" if dd == d else f"sign-preserving, {dd} dec")
    return _fmt(x, d, signed), "below printing precision"


def _dec(x, d, mode):
    q = Decimal(1).scaleb(-d)
    return Decimal(repr(float(x))).quantize(q, rounding=mode)


def fmt_floor(x, d, signed):
    """spec_macros.py:106, verbatim."""
    v = _dec(x, d, ROUND_FLOOR)
    s = f"{v:+.{d}f}" if signed else f"{v:.{d}f}"
    return s, "outward (floor)"


def fmt_ceil(x, d, signed):
    """spec_macros.py:113, verbatim."""
    v = _dec(x, d, ROUND_CEILING)
    s = f"{v:+.{d}f}" if signed else f"{v:.{d}f}"
    return s, "outward (ceil)"


# ---------------------------------------------------------------- new formatters (plan.md)
def corr_dec(r):
    return 5 if abs(r) >= 0.995 else 3


def fmt_big(x):
    """VIF and condition number, as bw_macros.tex \\CollVifT*: 1 decimal below 100,
    integer from 100 to 1e5, a.b x 10^n above."""
    x = float(x)
    if x < 100:
        return f"{x:.1f}", "1 dec below 100"
    if x < 1e5:
        return f"{x:.0f}", "integer"
    e = int(math.floor(math.log10(x)))
    m = x / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return rf"{m:.1f}\times10^{{{e}}}", "a.b x 10^n"


def fmt_sci(x):
    x = float(x)
    if x == 0.0:
        return "0", "exact zero"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(abs(m), 1) >= 10:
        m, e = m / 10, e + 1
    return rf"{m:.1f}\times10^{{{e}}}", "a.b x 10^n"


def fmt_2sig(x):
    x = float(x)
    d = max(0, 1 - int(math.floor(math.log10(abs(x))))) if x != 0 else 0
    return f"{x:.{d}f}", "two significant figures"


# ---------------------------------------------------------------- book
class Book:
    def __init__(self):
        self.m = {}

    def add(self, name, printed, raw, src, key, rule, csv_key=None, csv_field="estimate"):
        if name in self.m:
            raise RuntimeError(f"duplicate macro {name}")
        self.m[name] = {"printed": printed, "raw": raw, "source_file": src,
                        "source_key": key, "rule": rule, "csv_key": csv_key,
                        "csv_field": csv_field}


def csv_index():
    idx = {}
    with open(os.path.join(O.RES, "aggregate.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = (r["block"], r["graph_class"], r["W"], r["spec_id"], r["variant"],
                 r["predictor"], r["quantity"], r["ci_method"])
            idx[k] = r
    return idx


def build():
    b = Book()
    regen = O.read_json("regen_check.json")
    kpg = O.read_json("kappa_per_graph.json")
    corr = O.read_json("kappa_correlations.json")
    iso = O.read_json("isolated_kappa.json")
    curve = O.read_json("spec_curve_kappa.json")
    sens = O.read_json("sbm_sensitivity_kappa.json")
    ref = O.read_json("reference_checks.json")

    # gate
    npass = sum(r["n_regenerated"] for r in regen["classes"].values() if r["reproduces"])
    b.add("OrcGateN", str(npass), npass, "regen_check.json", "classes/*/n_regenerated",
          "integer (graphs that passed)")
    devs = [r[k] for r in regen["classes"].values() for k in r
            if k.startswith("max_rel_dev") or k == "max_abs_dev_B"]
    s, rule = fmt_sci(max(devs))
    b.add("OrcGateMaxDev", s, max(devs), "regen_check.json", "classes/*/max_*", rule)

    for c in O.CLASSES:
        t = O.SLUG[c]
        sm = kpg["classes"][t]["summary"]
        for pre, scale in (("OrcKappa", ""), ("OrcLLY", "lly_")):
            for q, fn in (("Mean", None), ("Min", fmt_floor), ("Max", fmt_ceil)):
                raw = sm[scale + q.lower()]
                s, rule = fmt_sym(raw, 3, True) if fn is None else fn(raw, 3, True)
                qname = (("kappa_" if not scale else "lly_") + q.lower())
                b.add(f"{pre}{q}{t}", s, raw, "kappa_per_graph.json",
                      f"classes/{t}/summary/{scale}{q.lower()}", rule,
                      csv_key=("kappa_summary", t, "", "", "", "", qname, "none"))
        # correlations
        cells = corr["classes"][c]["cells"]
        for x, cell in cells.items():
            name = f"OrcCorr{XW[x]}{t}" if x != "Q" else "OrcCorrModSBM"
            d = corr_dec(cell["r"])
            for suf, raw, field in (("", cell["r"], "estimate"),
                                    ("CIlo", cell["r_ci_clustered"][0], "ci_low"),
                                    ("CIhi", cell["r_ci_clustered"][1], "ci_high")):
                s, rule = fmt_sym(raw, d, True, dmax=max(d, 4))
                b.add(name + suf, s, raw, "kappa_correlations.json",
                      f"classes/{c}/cells/{x}/{'r' if not suf else 'r_ci_clustered'}",
                      rule + f" ({d} dec)",
                      csv_key=("kappa_corr", t, "", "", "", X_LABEL[x], "r", CLU),
                      csv_field=field)
        # isolated
        for W, w in WSUF.items():
            cell = iso["classes"][c]["perW"][W]
            for suf, raw, field in (("", cell["R2"], "estimate"),
                                    ("CIlo", cell["R2_ci_clustered"][0], "ci_low"),
                                    ("CIhi", cell["R2_ci_clustered"][1], "ci_high")):
                s, rule = fmt_sym(raw, 3, False)
                b.add(f"OrcIso{t}{w}{suf}", s, raw, "isolated_kappa.json",
                      f"classes/{c}/perW/{W}/R2", rule,
                      csv_key=("isolated_kappa", t, W, "", "", "<kappa>", "R2", CLU),
                      csv_field=field)
            d = corr_dec(cell["r"])
            s, rule = fmt_sym(cell["r"], d, True, dmax=max(d, 4))
            b.add(f"OrcIsoR{t}{w}", s, cell["r"], "isolated_kappa.json",
                  f"classes/{c}/perW/{W}/r", rule + f" ({d} dec)",
                  csv_key=("isolated_kappa", t, W, "", "", "<kappa>", "r", CLU))
        # curve: labels, counts, ranges, cells, tolerances
        crec = curve["classes"][c]
        for W, w in WSUF.items():
            sm2 = crec["summary"][W]
            key = f"classes/{c}/summary/{W}"
            b.add(f"OrcLabel{t}{w}", LABEL_WORDS[sm2["label"]], sm2["label"],
                  "spec_curve_kappa.json", key + "/label", "label words")
            for short, stat in (("Npos", "supports_positive"), ("Nneg", "supports_negative"),
                                ("Nnull", "null"), ("Nunid", "unidentified")):
                n = int(sm2["counts"][stat])
                b.add(f"Orc{short}{t}{w}", COUNT_WORDS[n], n, "spec_curve_kappa.json",
                      f"{key}/counts/{stat}", "count words")
            for q, fn, jk in (("Rmin", fmt_floor, "r_min"), ("Rmax", fmt_ceil, "r_max")):
                s, rule = fn(sm2[jk], 3, True)
                b.add(f"Orc{q}{t}{w}", s, sm2[jk], "spec_curve_kappa.json", f"{key}/{jk}",
                      rule, csv_key=("spec_curve_kappa_summary", t, W, "", "", "",
                                     f"{jk}_over_specs", "none"))
        tols = []
        for s_id in [f"S{i}" for i in range(1, 10)]:
            sw = SPEC_WORD[s_id]
            srec = crec["specs"][s_id]
            tol = srec["tolerance"]
            tols.append(tol)
            s, rule = fmt_sym(tol, 3, False)
            b.add(f"OrcTol{t}{sw}", s, tol, "spec_curve_kappa.json",
                  f"classes/{c}/specs/{s_id}/tolerance", rule,
                  csv_key=("spec_curve_kappa", t, "", s_id, "", "", "tolerance_kappa", "none"))
            for W, w in WSUF.items():
                cell = srec["perW"][W]
                for suf, raw, field in (("", cell["r"], "estimate"),
                                        ("CIlo", cell["ci_clustered"][0], "ci_low"),
                                        ("CIhi", cell["ci_clustered"][1], "ci_high")):
                    s, rule = fmt_sym(raw, 3, True)
                    b.add(f"Orc{t}{sw}{w}{suf}", s, raw, "spec_curve_kappa.json",
                          f"classes/{c}/specs/{s_id}/perW/{W}", rule,
                          csv_key=("spec_curve_kappa", t, W, s_id, "", "",
                                   "partial_r_kappa_ipr", CLU), csv_field=field)
        s, rule = fmt_floor(min(tols), 3, False)
        b.add(f"OrcTol{t}min", s, min(tols), "spec_curve_kappa.json",
              f"classes/{c}/specs/*/tolerance", rule + " (min over S1..S9)")
        s, rule = fmt_ceil(max(tols), 3, False)
        b.add(f"OrcTol{t}max", s, max(tols), "spec_curve_kappa.json",
              f"classes/{c}/specs/*/tolerance", rule + " (max over S1..S9)")
        vif = crec["specs"]["S1"]["vif"]
        s, rule = fmt_big(vif)
        b.add(f"OrcVif{t}", s, vif, "spec_curve_kappa.json", f"classes/{c}/specs/S1/vif",
              rule + " (1/tolerance of <kappa> against S1)",
              csv_key=("kappa_identification", t, "", "S1", "", "", "vif_kappa", "none"))
        cond = crec["S1_table_A1_analogue"]["condition_number"]
        s, rule = fmt_big(cond)
        b.add(f"OrcCond{t}", s, cond, "spec_curve_kappa.json",
              f"classes/{c}/S1_table_A1_analogue/condition_number",
              rule + " (scaled, [1|<k>,<k2>,B,<kappa>])",
              csv_key=("kappa_identification", t, "", "S1", "", "",
                       "condition_number_S1_plus_kappa", "none"))

    # SBM sensitivity
    for v, vrec in sens["variants"].items():
        for W, w in WSUF.items():
            sm2 = vrec["summary"][W]
            key = f"variants/{v}/summary/{W}"
            b.add(f"OrcSensLabel{v}{w}", LABEL_WORDS[sm2["label"]], sm2["label"],
                  "sbm_sensitivity_kappa.json", key + "/label", "label words")
            for short, stat in (("Npos", "supports_positive"), ("Nneg", "supports_negative"),
                                ("Nnull", "null"), ("Nunid", "unidentified")):
                n = int(sm2["counts"][stat])
                b.add(f"OrcSens{short}{v}{w}", COUNT_WORDS[n], n,
                      "sbm_sensitivity_kappa.json", f"{key}/counts/{stat}", "count words")
            for q, fn, jk in (("Rmin", fmt_floor, "r_min"), ("Rmax", fmt_ceil, "r_max")):
                s, rule = fn(sm2[jk], 3, True)
                b.add(f"OrcSens{q}{v}{w}", s, sm2[jk], "sbm_sensitivity_kappa.json",
                      f"{key}/{jk}", rule,
                      csv_key=("sbm_sensitivity_summary", "SBM", W, "", v, "",
                               f"{jk}_over_specs", "none"))
        tols = []
        for s_id in [f"S{i}" for i in range(1, 10)]:
            tol = vrec["specs"][s_id]["tolerance"]
            tols.append(tol)
            s, rule = fmt_sym(tol, 3, False)
            b.add(f"OrcSensTol{v}{SPEC_WORD[s_id]}", s, tol, "sbm_sensitivity_kappa.json",
                  f"variants/{v}/specs/{s_id}/tolerance", rule,
                  csv_key=("sbm_sensitivity", "SBM", "", s_id, v, "", "tolerance_kappa",
                           "none"))
        s, rule = fmt_floor(min(tols), 3, False)
        b.add(f"OrcSensTol{v}min", s, min(tols), "sbm_sensitivity_kappa.json",
              f"variants/{v}/specs/*/tolerance", rule + " (min over S1..S9)")
        s, rule = fmt_ceil(max(tols), 3, False)
        b.add(f"OrcSensTol{v}max", s, max(tols), "sbm_sensitivity_kappa.json",
              f"variants/{v}/specs/*/tolerance", rule + " (max over S1..S9)")
    for name, q in (("OrcRsqParSBM", "kappa_on_p_in_p_out"),
                    ("OrcRsqResLogSBM", "S1_residual_on_log_ratio")):
        cell = sens["generator_parameters"][q]
        for suf, raw, field in (("", cell["estimate"], "estimate"),
                                ("CIlo", cell["ci_clustered"][0], "ci_low"),
                                ("CIhi", cell["ci_clustered"][1], "ci_high")):
            s, rule = fmt_sym(raw, 3, False)
            b.add(name + suf, s, raw, "sbm_sensitivity_kappa.json",
                  f"generator_parameters/{q}", rule,
                  csv_key=("sbm_generator_kappa", "SBM", "", "", "", "", f"R2_{q}", CLU),
                  csv_field=field)

    # verification and cost
    b.add("OrcRefNedges", str(ref["V4"]["items_examined"]), ref["V4"]["items_examined"],
          "reference_checks.json", "V4/items_examined", "integer")
    s, rule = fmt_sci(ref["V4"]["max_abs_dev"])
    b.add("OrcRefMaxDev", s, ref["V4"]["max_abs_dev"], "reference_checks.json",
          "V4/max_abs_dev", rule)
    b.add("OrcLLYNedges", str(ref["V6"]["ratio"]["items_examined"]),
          ref["V6"]["ratio"]["items_examined"], "reference_checks.json",
          "V6/ratio/items_examined", "integer")
    s, rule = fmt_sci(ref["V6"]["ratio"]["max_abs_dev"])
    b.add("OrcLLYMaxDev", s, ref["V6"]["ratio"]["max_abs_dev"], "reference_checks.json",
          "V6/ratio/max_abs_dev", rule)
    tot = 0.0
    for c in O.CLASSES:
        t = O.SLUG[c]
        h = kpg["classes"][t]["wallclock_s_total"] / 3600.0
        tot += h
        s, rule = fmt_2sig(h)
        b.add(f"OrcHours{t}", s, h, "kappa_per_graph.json", f"classes/{t}/wallclock_s_total",
              rule + " (hours)",
              csv_key=("kappa_summary", t, "", "", "", "", "wallclock_h", "none"))
    s, rule = fmt_2sig(tot)
    b.add("OrcHoursTotal", s, tot, "kappa_per_graph.json", "classes/*/wallclock_s_total",
          rule + " (hours, sum of the four classes)")
    return b


# ---------------------------------------------------------------- checks
def v10a_csv(b):
    idx = csv_index()
    n, bad = 0, []
    for name, e in b.m.items():
        if e["csv_key"] is None:
            continue
        row = idx.get(e["csv_key"])
        n += 1
        if row is None:
            bad.append(f"{name}: no CSV row {e['csv_key']}")
            continue
        if abs(float(row[e["csv_field"]]) - float(e["raw"])) > 1e-12:
            bad.append(f"{name}: CSV {row[e['csv_field']]} vs JSON {e['raw']!r}")
    return {"passed": not bad, "items_examined": n, "problems": bad[:20]}


def v10b_labels():
    curve = O.read_json("spec_curve_kappa.json")
    sens = O.read_json("sbm_sensitivity_kappa.json")
    cells = []
    for c, crec in curve["classes"].items():
        for s_id, srec in crec["specs"].items():
            for W, cell in srec["perW"].items():
                cells.append((f"{c} {s_id} W={W}", cell))
    for v, vrec in sens["variants"].items():
        for s_id, srec in vrec["specs"].items():
            for W, cell in srec["perW"].items():
                cells.append((f"SBM {v} {s_id} W={W}", cell))
    bad = []
    for where, cell in cells:
        lo = float(fmt_sym(cell["ci_clustered"][0], 3, True)[0])
        hi = float(fmt_sym(cell["ci_clustered"][1], 3, True)[0])
        ok = {"supports_positive": lo > 0, "supports_negative": hi < 0,
              "null": lo <= 0 <= hi}.get(cell["status"], True)
        if not ok:
            bad.append(f"{where}: {cell['status']} printed [{lo}, {hi}]")
    return {"passed": not bad, "items_examined": len(cells), "problems": bad}


def v10c_rules(b):
    n, bad = 0, []
    for name, e in b.m.items():
        rule, raw, pr = e["rule"], e["raw"], e["printed"]
        if rule.startswith("outward (floor)"):
            n += 1
            if not float(pr) <= float(raw):
                bad.append(f"{name}: floor {pr} > {raw!r}")
        elif rule.startswith("outward (ceil)"):
            n += 1
            if not float(pr) >= float(raw):
                bad.append(f"{name}: ceil {pr} < {raw!r}")
        elif rule.startswith("symmetric") or rule.startswith("sign-preserving"):
            n += 1
            d = len(pr.split(".")[1]) if "." in pr else 0
            if abs(float(pr) - float(raw)) > 0.5 * 10 ** (-d) + 1e-15:
                bad.append(f"{name}: {pr} is not {raw!r} at {d} dec")
            if float(raw) != 0 and float(pr) != 0 and (float(pr) > 0) != (float(raw) > 0):
                bad.append(f"{name}: sign")
    below = [k for k, e in b.m.items() if e["rule"].startswith("below printing precision")]
    return {"passed": not bad, "items_examined": n, "problems": bad[:20],
            "below_printing_precision": below}


def existing_names():
    pat = re.compile(r"\\(?:newcommand|renewcommand|providecommand)\*?\s*\{?\\([A-Za-z]+)\}?"
                     r"|\\def\\([A-Za-z]+)")
    names = {}
    for fn in EXISTING_FILES:
        with open(os.path.join(MS, fn), encoding="utf-8") as f:
            for mm in pat.finditer(f.read()):
                names.setdefault(mm.group(1) or mm.group(2), fn)
    return names


def v10d_collisions(b):
    ex = existing_names()
    clash = sorted(f"{k} (in {ex[k]})" for k in b.m if k in ex)
    return {"passed": not clash, "items_examined": len(b.m), "n_existing": len(ex),
            "collisions": clash}


HEADER = [
    "% Auto-generated by experiments/2026-11-30_ollivier_reanalysis/code/orc_macros.py",
    "% Mean Ollivier-Ricci curvature re-analysis (card R3-1). Single source of truth.",
    "% Do not edit by hand. Not yet \\input by main.tex (S5c adds it).",
    "% Curvature: GraphRicciCurvature 0.6.1, idleness alpha = 0.5, exact transport",
    "%   (method OTD, POT network simplex), unit weights, mean over all edges.",
    "% Lin-Lu-Yau: kappa_LLY = 2 kappa_{1/2} on every edge (Bourne, Cushing, Liu, Muench,",
    "%   Peyerimhoff, arXiv:1704.04398, p. 2), so every statistic here holds for",
    "%   Lin-Lu-Yau; \\OrcLLY* give its means. Checked numerically: \\OrcLLYNedges edges.",
    "% Sample: the SEEDED re-analysis (bandwidth_seeded.json, 120 graphs per class,",
    "%   N=1000), the same graphs as \\Coll*, \\RvRes* and \\Spc*; regenerated behind a",
    "%   reproduction gate (\\OrcGateN graphs). Caveman excluded by cost.",
    "% Suffixes: weak = W 0.5, mid = W 4, strong = W 20. Classes: ER, BA, SBM, WS.",
    "% Specifications Sone..Snine = S1..S9 of the 2026-11-27 campaign (no principal one).",
    "% \\OrcCorr*: r(<kappa>, X); \\OrcIso*: R^2 of <IPR> on <kappa>; \\OrcLabel*, \\OrcN*,",
    "%   \\OrcRmin/Rmax*: specification curve of r(<kappa>,<IPR>|spec); \\Orc<cls><spec><w>:",
    "%   its cells; \\OrcTol*: tolerance of <kappa>; \\OrcVif*, \\OrcCond*: S1 analogue of",
    "%   Table A.1; \\OrcSens*: SBM with T, Q or both among the controls.",
    "% Intervals: 95 per cent clustered percentile bootstrap, 2000 resamples; BA (6) and",
    "%   WS (3 design points) intervals are not calibrated.",
    "% Every macro, with raw value, source and rounding rule:",
    "%   experiments/2026-11-30_ollivier_reanalysis/results/orc_macros_provenance.csv",
    "",
]


def write_tex(b):
    lines = list(HEADER)
    for k in sorted(b.m):
        lines.append(rf"\newcommand{{\{k}}}{{{b.m[k]['printed']}}}")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_provenance(b):
    with open(PROV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["macro", "printed", "raw", "source_file", "source_key", "rule"])
        for k in sorted(b.m):
            e = b.m[k]
            raw = repr(e["raw"]) if isinstance(e["raw"], float) else e["raw"]
            w.writerow([k, e["printed"], raw, e["source_file"], e["source_key"], e["rule"]])


def v11_roundtrip(b):
    got = {}
    with open(OUT, encoding="utf-8") as f:
        for line in f:
            mm = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", line.rstrip("\n"))
            if mm:
                got[mm.group(1)] = mm.group(2)
    problems = [k for k in b.m if got.get(k) != b.m[k]["printed"]]
    extra = [k for k in got if k not in b.m]
    n_prov = sum(1 for _ in open(PROV, encoding="utf-8")) - 1
    ok = (not problems and not extra and len(got) == EXPECTED_N == len(b.m)
          and n_prov == EXPECTED_N)
    return {"passed": ok, "items_examined": len(got), "expected": EXPECTED_N,
            "n_provenance_rows": n_prov, "mismatches": problems, "unexpected": extra}


def v11_texcheck(b):
    os.makedirs(TEXDIR, exist_ok=True)
    tex = os.path.join(TEXDIR, "orc_macros_test.tex")
    pre = [r"\documentclass[3p,times]{elsarticle}",
           r"\usepackage{epsfig}", r"\usepackage{xcolor}", r"\usepackage{amsmath}",
           r"\usepackage{amsthm}", r"\usepackage{amsfonts}", r"\usepackage{amssymb}",
           r"\usepackage{graphicx}", r"\usepackage{epstopdf}",
           r"\usepackage[normalem]{ulem}",
           r"\usepackage[hidelinks,colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}",
           r"\usepackage[english]{babel}",
           "% same macro files and order as manuscript/main.tex:46-50, then the new one"]
    for fn in ("experimental_macros", "c_macros", "bw_macros", "revision_macros",
               "spec_macros", "orc_macros"):
        pre.append(rf"\input{{{os.path.join(MS, fn)}}}")
    body = [r"\begin{document}", r"\noindent"]
    for k in sorted(b.m):
        val = rf"\{k}" if k.startswith(TEXT_FAMILIES) else rf"$\{k}$"
        body.append(rf"MACRO {k}: {val}\par")
    body.append(r"\end{document}")
    with open(tex, "w", encoding="utf-8") as f:
        f.write("\n".join(pre + body) + "\n")
    proc = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                           "orc_macros_test.tex"], cwd=TEXDIR, capture_output=True, text=True)
    logp = os.path.join(TEXDIR, "orc_macros_test.log")
    logtxt = open(logp, encoding="latin-1").read() if os.path.exists(logp) else ""
    errors = [ln for ln in logtxt.splitlines() if ln.startswith("!")]
    undefined = logtxt.count("Undefined control sequence")
    n_typeset = 0
    pdf = os.path.join(TEXDIR, "orc_macros_test.pdf")
    if os.path.exists(pdf):
        txt = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True,
                             text=True).stdout
        n_typeset = len(re.findall(r"^\s*MACRO [A-Za-z]+:", txt, flags=re.M))
    for ext in ("aux", "out", "pdf", "spl"):
        p = os.path.join(TEXDIR, f"orc_macros_test.{ext}")
        if os.path.exists(p):
            os.remove(p)
    ok = proc.returncode == 0 and not errors and undefined == 0 and n_typeset == EXPECTED_N
    return {"passed": ok, "pdflatex_exit": proc.returncode, "errors": errors[:10],
            "undefined_control_sequences": undefined, "items_examined": n_typeset,
            "expected": EXPECTED_N}


def main():
    t_start, t0 = O.now_iso(), time.time()
    b = build()
    rep = {"experiment_id": O.EXPERIMENT_ID, "n_macros": len(b.m), "expected": EXPECTED_N}
    rep["V10a_csv"] = v10a_csv(b)
    rep["V10b_labels"] = v10b_labels()
    rep["V10c_rules"] = v10c_rules(b)
    rep["V10d_collisions"] = v10d_collisions(b)
    pre_ok = all(rep[k]["passed"] for k in ("V10a_csv", "V10b_labels", "V10c_rules",
                                            "V10d_collisions")) and len(b.m) == EXPECTED_N
    if pre_ok:
        write_tex(b)
        write_provenance(b)
        rep["V11_roundtrip"] = v11_roundtrip(b)
        rep["V11_texcheck"] = v11_texcheck(b)
    rep["passed"] = (pre_ok and rep.get("V11_roundtrip", {}).get("passed", False)
                     and rep.get("V11_texcheck", {}).get("passed", False))
    t1 = time.time()
    rep["run_record"] = O.run_record(
        "code/orc_macros.py", t_start, t0, t1, "success" if rep["passed"] else "failure",
        0 if rep["passed"] else 1, {"expected_macros": EXPECTED_N}, {},
        {"data_files": ["results/*.json", "results/aggregate.csv"]},
        {"result_files": ["manuscript/orc_macros.tex", "results/orc_macros_provenance.csv",
                          "results/texcheck/orc_macros_test.tex",
                          "results/texcheck/orc_macros_test.log",
                          "results/orc_macros_checks.json"]})
    O.write_json("orc_macros_checks.json", rep)
    for k, v in rep.items():
        if isinstance(v, dict) and "passed" in v:
            print(f"{k:16s} passed={v['passed']}  items={v.get('items_examined')}")
    print(f"macros={len(b.m)} passed={rep['passed']}")
    sys.exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
