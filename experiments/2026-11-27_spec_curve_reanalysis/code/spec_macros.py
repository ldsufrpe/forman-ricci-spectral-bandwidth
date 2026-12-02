#!/usr/bin/env python3
"""Emit manuscript/spec_macros.tex: the numbers of this campaign that wave 2 will cite.

Single source of truth, in the pattern of experiments/2026-06-21_localization_physics/
code/bw_macros.py. Nothing is recomputed: every value is read from results/*.json of
this campaign and cross-checked against results/aggregate.csv. Answers the same cards
as the campaign (R2-4, R4-6, R4-3, R2-3, R4-5). Plan: plan_macros.md (S4).

Writes
  manuscript/spec_macros.tex               the macros (the ONLY write under manuscript/)
  results/spec_macros_provenance.csv       one row per macro: printed, raw, source, rule
  results/texcheck/spec_macros_test.tex/.log   minimal compile (criterion 3)
and appends its run record to experiment_log.json.

Verification order (plan_macros.md); the first failure stops the pass, exit 1:
  V1 inputs are the committed state (git diff against 3885947), sha256 recorded
  V2 every primary value: JSON == aggregate.csv row to 1e-12
  V3 rounding rules; no printed bound contradicts its label (criterion 4)
  V4 no name collision with the four macro files and the main/SM preambles
  V5 criterion 5: ten checks against the hand-maintained \\RvRes*, with the single
     exception declared before running (author, option (c), 2026-11-27)
  V6 write .tex and provenance; round trip of every definition (criterion 1)
  V7 minimal pdflatex compile, every new macro typeset once (criterion 3)

Run:  ../../../.venv/bin/python spec_macros.py
"""
import csv
import datetime
import hashlib
import json
import os
import platform
import re
import resource
import subprocess
import sys
import time
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

MS = os.path.join(C.PROJECT, "manuscript")
OUT = os.path.join(MS, "spec_macros.tex")
PROV = os.path.join(C.RES, "spec_macros_provenance.csv")
TEXDIR = os.path.join(C.RES, "texcheck")
LOG = os.path.join(C.HERE, "experiment_log.json")
COMMIT = "3885947"
EXPECTED_N = 534

INPUTS = ["spec_curve.json", "isolated_predictors.json", "wb_scaling.json",
          "modularity_sbm.json", "sbm_regen_check.json", "aggregate.csv"]
EXISTING_FILES = ["experimental_macros.tex", "c_macros.tex", "bw_macros.tex",
                  "revision_macros.tex", "main.tex", "supplementary.tex"]

TAG = {"Erdős-Rényi": "ER", "Barabási-Albert": "BA", "SBM": "SBM",
       "Caveman": "Cav", "Watts-Strogatz": "WS"}
WSUF = {"0.5": "weak", "4.0": "mid", "20.0": "strong"}
SPEC_WORD = {"S1": "Sone", "S2": "Stwo", "S3": "Sthree", "S4": "Sfour", "S5": "Sfive",
             "S6": "Ssix", "S7": "Sseven", "S8": "Seight", "S9": "Snine"}
PRED = {"F": ("Curv", "<F>"), "B": ("Band", "B"), "rho": ("Ratio", "<k2>/<k>"),
        "k": ("Deg", "<k>"), "T": ("Tri", "T")}
LABEL_WORDS = {"robust_positive": "robust positive", "robust_negative": "robust negative",
               "null_in_all": "null in all", "unidentified_in_all": "unidentified in all",
               "specification_dependent": "specification-dependent"}
COUNT_WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight",
               "nine"]
NO_CAV = ["Erdős-Rényi", "Barabási-Albert", "SBM", "Watts-Strogatz"]

# Criterion 5: the one printed difference declared BEFORE running (plan_macros.md,
# critique C1, author option (c)). revision_macros.tex:35 prints -0.009 for a raw
# -0.0084696876, which rounds to -0.008. Any other difference stops the pass, and so
# does the absence of this one (it would mean the hand file changed).
RVRES_EXCEPTION = {"RvResStrongCIlo": ("-0.009", "-0.008")}


class Stop(Exception):
    pass


# ---------------------------------------------------------------- formatting
def _fmt(x, d, signed):
    return f"{x:+.{d}f}" if signed else f"{x:.{d}f}"


def fmt_sym(x, d, signed, dmax=4):
    """Symmetric rounding at d decimals, sign-preserving: if the result reads as zero
    or flips sign, add decimals up to dmax. Returns (string, rule)."""
    x = float(x)
    if x == 0.0:
        return _fmt(0.0, d, signed), "exact zero"
    for dd in range(d, dmax + 1):
        s = _fmt(x, dd, signed)
        v = float(s)
        if v != 0.0 and (v > 0) == (x > 0):
            return s, ("symmetric" if dd == d else f"sign-preserving, {dd} dec")
    # still zero at dmax: an unsigned quantity below printing precision
    return _fmt(x, d, signed), "below printing precision"


def _dec(x, d, mode):
    q = Decimal(1).scaleb(-d)
    return Decimal(repr(float(x))).quantize(q, rounding=mode)


def fmt_floor(x, d, signed):
    """Lower bound quoted as a bound: rounds DOWN (bw_macros.py:58 floor_at, signed)."""
    v = _dec(x, d, ROUND_FLOOR)
    s = f"{v:+.{d}f}" if signed else f"{v:.{d}f}"
    return s, "outward (floor)"


def fmt_ceil(x, d, signed):
    """Upper bound quoted as a bound: rounds UP (bw_macros.py:64 ceil_at, signed)."""
    v = _dec(x, d, ROUND_CEILING)
    s = f"{v:+.{d}f}" if signed else f"{v:.{d}f}"
    return s, "outward (ceil)"


# ---------------------------------------------------------------- inputs
def sha256_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def v1_inputs():
    rels = [os.path.relpath(os.path.join(C.RES, n), C.PROJECT) for n in INPUTS]
    problems = []
    for r in rels:
        if subprocess.run(["git", "cat-file", "-e", f"{COMMIT}:{r}"], cwd=C.PROJECT,
                          capture_output=True).returncode != 0:
            problems.append(f"{r} not in commit {COMMIT}")
    diff = subprocess.run(["git", "diff", "--quiet", COMMIT, "--"] + rels, cwd=C.PROJECT)
    if diff.returncode != 0:
        problems.append(f"inputs differ from commit {COMMIT}")
    shas = {n: sha256_file(os.path.join(C.RES, n)) for n in INPUTS}
    return {"passed": not problems, "problems": problems, "commit": COMMIT,
            "sha256": shas}


def load_json(name):
    with open(os.path.join(C.RES, name), encoding="utf-8") as f:
        return json.load(f)


def csv_index():
    idx = {}
    with open(os.path.join(C.RES, "aggregate.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["block"], row["graph_class"], row["W"], row["spec_id"],
                   row["predictor"], row["quantity"], row["ci_method"])
            if key in idx:
                raise Stop(f"duplicate aggregate.csv key {key}")
            idx[key] = row
    return idx


# ---------------------------------------------------------------- build
class Book:
    def __init__(self):
        self.m = {}          # name -> dict(printed, raw, source_file, source_key, rule, derivation)
        self.csvref = []     # (name, raw, csv_key, column) for V2

    def add(self, name, printed, raw, source_file, source_key, rule, derivation="",
            csv_key=None, csv_col="estimate"):
        if name in self.m:
            raise Stop(f"macro {name} built twice")
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise Stop(f"invalid macro name {name}")
        self.m[name] = {"printed": printed, "raw": raw, "source_file": source_file,
                        "source_key": source_key, "rule": rule, "derivation": derivation}
        if csv_key is not None:
            self.csvref.append((name, raw, csv_key, csv_col))


def build(R):
    b = Book()
    sc, ip, wb, mo, gate = (R["spec_curve.json"], R["isolated_predictors.json"],
                            R["wb_scaling.json"], R["modularity_sbm.json"],
                            R["sbm_regen_check.json"])
    clu = "cluster_bootstrap_design"

    # ---- (1) specification curve: every class x W ----
    for c in C.CLASSES:
        t, slug = TAG[c], C.SLUG[c][0]
        crec = sc["classes"][c]
        for W, w in WSUF.items():
            summ = crec["summary"][W]
            key = f'classes/{c}/summary/{W}'
            b.add(f"SpcLabel{t}{w}", LABEL_WORDS[summ["label"]], summ["label"],
                  "spec_curve.json", key + "/label", "label words")
            for short, stat in (("Npos", "supports_positive"), ("Nneg", "supports_negative"),
                                ("Nnull", "null"), ("Nunid", "unidentified")):
                n = int(summ["counts"][stat])
                b.add(f"Spc{short}{t}{w}", COUNT_WORDS[n], n, "spec_curve.json",
                      f"{key}/counts/{stat}", "count words")
            for q, fn, jk in (("Rmin", fmt_floor, "r_min"), ("Rmax", fmt_ceil, "r_max")):
                s, rule = fn(summ[jk], 3, True)
                b.add(f"Spc{q}{t}{w}", s, summ[jk], "spec_curve.json", f"{key}/{jk}", rule,
                      csv_key=("spec_curve_summary", slug, W, "", "",
                               f"{jk}_over_specs", "none"))
    # SBM cells and tolerances
    sbm = sc["classes"]["SBM"]
    tols = {}
    for s_id in C.SPEC_IDS:
        sw = SPEC_WORD[s_id]
        srec = sbm["specs"][s_id]
        tol = srec["tolerance_T"]
        tols[s_id] = tol
        st, rule = fmt_sym(tol, 3, False)
        b.add(f"SpcTolSBM{sw}", st, tol, "spec_curve.json",
              f"classes/SBM/specs/{s_id}/tolerance_T", rule,
              csv_key=("spec_curve", "SBM", "", s_id, "", "tolerance_T", "none"))
        for W, w in WSUF.items():
            cell = srec["perW"][W]
            k = ("spec_curve", "SBM", W, s_id, "", "partial_r_T_ipr", clu)
            base = f"classes/SBM/specs/{s_id}/perW/{W}"
            s, rule = fmt_sym(cell["r"], 3, True)
            b.add(f"SpcSBM{sw}{w}", s, cell["r"], "spec_curve.json", base + "/r", rule,
                  csv_key=k)
            for suf, j, col in (("CIlo", 0, "ci_low"), ("CIhi", 1, "ci_high")):
                s, rule = fmt_sym(cell["ci_clustered"][j], 3, True)
                b.add(f"SpcSBM{sw}{w}{suf}", s, cell["ci_clustered"][j], "spec_curve.json",
                      f"{base}/ci_clustered/{j}", rule, csv_key=k, csv_col=col)
    s, rule = fmt_floor(min(tols.values()), 3, False)
    b.add("SpcTolSBMmin", s, min(tols.values()), "spec_curve.json",
          "classes/SBM/specs/*/tolerance_T", rule, "min over S1-S9 of tolerance_T (SBM)")
    s, rule = fmt_ceil(max(tols.values()), 3, False)
    b.add("SpcTolSBMmax", s, max(tols.values()), "spec_curve.json",
          "classes/SBM/specs/*/tolerance_T", rule, "max over S1-S9 of tolerance_T (SBM)")

    # ---- (2) isolated predictors ----
    for c in C.CLASSES:
        t, slug = TAG[c], C.SLUG[c][0]
        crec = ip["classes"][c]
        for W, w in WSUF.items():
            for p, (pw, plabel) in PRED.items():
                cell = crec["perW"][W][p]
                k = ("isolated_predictor", slug, W, "", plabel, "R2", clu)
                base = f"classes/{c}/perW/{W}/{p}"
                s, rule = fmt_sym(cell["R2"], 3, False)
                b.add(f"Iso{pw}{t}{w}", s, cell["R2"], "isolated_predictors.json",
                      base + "/R2", rule, csv_key=k)
                for suf, j, col in (("CIlo", 0, "ci_low"), ("CIhi", 1, "ci_high")):
                    s, rule = fmt_sym(cell["R2_ci_clustered"][j], 3, False)
                    b.add(f"Iso{pw}{t}{w}{suf}", s, cell["R2_ci_clustered"][j],
                          "isolated_predictors.json", f"{base}/R2_ci_clustered/{j}", rule,
                          csv_key=k, csv_col=col)
        fb = crec["F_vs_B"]
        k = ("F_vs_B", slug, "", "", "", "r_F_B", clu)
        s, rule = fmt_sym(fb["r"], 5, True, dmax=6)
        b.add(f"IsoCorrFB{t}", s, fb["r"], "isolated_predictors.json",
              f"classes/{c}/F_vs_B/r", rule, csv_key=k)
        for suf, j, col in (("CIlo", 0, "ci_low"), ("CIhi", 1, "ci_high")):
            s, rule = fmt_sym(fb["r_ci_clustered"][j], 5, True, dmax=6)
            b.add(f"IsoCorrFB{t}{suf}", s, fb["r_ci_clustered"][j],
                  "isolated_predictors.json", f"classes/{c}/F_vs_B/r_ci_clustered/{j}",
                  rule, csv_key=k, csv_col=col)
    absmin = min(abs(ip["classes"][c]["F_vs_B"]["r"])
                 for c in ("Erdős-Rényi", "Barabási-Albert", "SBM"))
    s, rule = fmt_floor(absmin, 3, False)
    b.add("IsoCorrFBabsmin", s, absmin, "isolated_predictors.json",
          "classes/{ER,BA,SBM}/F_vs_B/r", rule, "min |r(<F>,B)| over ER, BA, SBM")

    # ---- (3) W/B test ----
    shares = {}
    for c in C.CLASSES:
        t, slug = TAG[c], C.SLUG[c][0]
        rec = wb["classes"][c]
        pt, ci = rec["point"], rec["ci_clustered"]
        base = f"classes/{c}"
        k = ("wb_scaling", slug, "", "", "", "a_plus_b", clu)
        s, rule = fmt_sym(pt["a_plus_b"], 3, True)
        b.add(f"WbtApB{t}", s, pt["a_plus_b"], "wb_scaling.json", base + "/point/a_plus_b",
              rule, csv_key=k)
        for suf, j, col in (("CIlo", 0, "ci_low"), ("CIhi", 1, "ci_high")):
            s, rule = fmt_sym(ci["a_plus_b"][j], 3, True)
            b.add(f"WbtApB{t}{suf}", s, ci["a_plus_b"][j], "wb_scaling.json",
                  f"{base}/ci_clustered/a_plus_b/{j}", rule, csv_key=k, csv_col=col)
        s, rule = fmt_sym(pt["ratio_minus_b_over_a"], 2, False if pt["ratio_minus_b_over_a"] > 0
                          else True)
        b.add(f"WbtRatio{t}", s, pt["ratio_minus_b_over_a"], "wb_scaling.json",
              base + "/point/ratio_minus_b_over_a", rule,
              csv_key=("wb_scaling", slug, "", "", "", "ratio_minus_b_over_a", clu))
        for name, q in (("RsqFree", "R2_free"), ("RsqRestr", "R2_restricted"),
                        ("DRsq", "dR2"), ("RsqWithinFree", "R2_within_free"),
                        ("RsqWithinRestr", "R2_within_restricted")):
            signed = pt[q] < 0
            s, rule = fmt_sym(pt[q], 3, signed)
            b.add(f"Wbt{name}{t}", s, pt[q], "wb_scaling.json", f"{base}/point/{q}", rule,
                  csv_key=("wb_scaling", slug, "", "", "", q, clu))
        share = pt["R2_within_restricted"] / pt["R2_within_free"]
        shares[c] = share
        s, rule = fmt_sym(share, 2, True)
        b.add(f"WbtShare{t}", s, share, "wb_scaling.json",
              f"{base}/point/R2_within_restricted / R2_within_free", rule,
              "R2_within_restricted / R2_within_free")
    for name, fn, vals, d, what in (
            ("WbtSharemin", fmt_floor, [shares[c] for c in NO_CAV], 2,
             "min over ER, BA, SBM, WS of R2_within_restricted / R2_within_free"),
            ("WbtSharemax", fmt_ceil, [shares[c] for c in NO_CAV], 2,
             "max over ER, BA, SBM, WS of R2_within_restricted / R2_within_free"),
            ("WbtDRsqmin", fmt_floor, [wb["classes"][c]["point"]["dR2"] for c in NO_CAV], 3,
             "min over ER, BA, SBM, WS of dR2"),
            ("WbtDRsqmax", fmt_ceil, [wb["classes"][c]["point"]["dR2"] for c in NO_CAV], 3,
             "max over ER, BA, SBM, WS of dR2")):
        raw = min(vals) if name.endswith("min") else max(vals)
        s, rule = fn(raw, d, False)
        b.add(name, s, raw, "wb_scaling.json", "classes/{ER,BA,SBM,WS}/point", rule, what)

    # ---- (4) modularity ----
    b.add("ModGateN", str(gate["n_regenerated"]), gate["n_regenerated"],
          "sbm_regen_check.json", "n_regenerated", "integer")
    b.add("ModGateAttempts", str(gate["n_attempts"]), gate["n_attempts"],
          "sbm_regen_check.json", "n_attempts", "integer")
    devs = [gate[k] for k in ("max_rel_dev_F", "max_rel_dev_k", "max_rel_dev_k2",
                              "max_rel_dev_T", "max_abs_dev_B")]
    maxdev = max(devs)
    if maxdev != 0.0:
        raise Stop(f"gate max deviation {maxdev!r} is not exactly zero; the plan prints 0")
    b.add("ModGateMaxDev", "0", maxdev, "sbm_regen_check.json",
          "max of max_rel_dev_{F,k,k2,T}, max_abs_dev_B", "exact zero",
          "max over the five gate deviations")
    qs = mo["Q_summary"]
    for name, fn, q in (("ModQmin", fmt_floor, "min"), ("ModQmax", fmt_ceil, "max")):
        s, rule = fn(qs[q], 3, False)
        b.add(name, s, qs[q], "modularity_sbm.json", f"Q_summary/{q}", rule,
              csv_key=("modularity", "SBM", "", "", "", f"Q_{q}", "none"))
    s, rule = fmt_sym(qs["mean"], 3, False)
    b.add("ModQmean", s, qs["mean"], "modularity_sbm.json", "Q_summary/mean", rule,
          csv_key=("modularity", "SBM", "", "", "", "Q_mean", "none"))
    rtq = mo["r_T_Q"]
    k = ("modularity", "SBM", "", "", "", "r_T_Q", clu)
    s, rule = fmt_sym(rtq["r"], 3, True)
    b.add("ModCorrTQ", s, rtq["r"], "modularity_sbm.json", "r_T_Q/r", rule, csv_key=k)
    for suf, j, col in (("CIlo", 0, "ci_low"), ("CIhi", 1, "ci_high")):
        s, rule = fmt_sym(rtq["ci_clustered"][j], 3, True)
        b.add(f"ModCorrTQ{suf}", s, rtq["ci_clustered"][j], "modularity_sbm.json",
              f"r_T_Q/ci_clustered/{j}", rule, csv_key=k, csv_col=col)
    for direction, short, qname in (("T_given_spec_plus_Q", "TplusQ", "tolerance_T_plus_Q"),
                                    ("Q_given_spec_plus_T", "QplusT", "tolerance_Q_plus_T")):
        vals = []
        for s_id in C.SPEC_IDS:
            tol = mo[direction]["specs"][s_id]["tolerance"]
            if s_id != "S9":
                vals.append(tol)
            s, rule = fmt_sym(tol, 3, False)
            b.add(f"ModTol{short}{SPEC_WORD[s_id]}", s, tol, "modularity_sbm.json",
                  f"{direction}/specs/{s_id}/tolerance", rule,
                  csv_key=("modularity", "SBM", "", s_id, "", qname, "none"))
        s, rule = fmt_floor(min(vals), 3, False)
        b.add(f"ModTol{short}min", s, min(vals), "modularity_sbm.json",
              f"{direction}/specs/S1-S8/tolerance", rule, f"min over S1-S8 of {qname}")
        s, rule = fmt_ceil(max(vals), 3, False)
        b.add(f"ModTol{short}max", s, max(vals), "modularity_sbm.json",
              f"{direction}/specs/S1-S8/tolerance", rule, f"max over S1-S8 of {qname}")
    gp = mo["generator_parameters"]
    plabel = {"k": "<k>", "rho": "<k2>/<k>", "T": "T", "Q": "Q", "B": "B"}
    for x, nm in (("k", "Deg"), ("rho", "Ratio"), ("T", "Tri"), ("Q", "Q"), ("B", "Band")):
        v = gp["on_p_in_p_out"][x]["estimate"]
        s, rule = fmt_sym(v, 3, False)
        b.add(f"ModRsqPar{nm}", s, v, "modularity_sbm.json",
              f"generator_parameters/on_p_in_p_out/{x}/estimate", rule,
              csv_key=("modularity", "SBM", "", "", plabel[x], "R2_on_p_in_p_out", clu))
    for x in ("T", "Q"):
        cell = gp["S1_residual_on_log_ratio"][x]
        k = ("modularity", "SBM", "", "", x, "R2_S1_residual_on_log_ratio", clu)
        s, rule = fmt_sym(cell["estimate"], 3, False)
        b.add(f"ModRsqResLog{x}", s, cell["estimate"], "modularity_sbm.json",
              f"generator_parameters/S1_residual_on_log_ratio/{x}/estimate", rule, csv_key=k)
        for suf, j, col in (("CIlo", 0, "ci_low"), ("CIhi", 1, "ci_high")):
            s, rule = fmt_sym(cell["ci_clustered"][j], 3, False)
            b.add(f"ModRsqResLog{x}{suf}", s, cell["ci_clustered"][j], "modularity_sbm.json",
                  f"generator_parameters/S1_residual_on_log_ratio/{x}/ci_clustered/{j}",
                  rule, csv_key=k, csv_col=col)
    return b


# ---------------------------------------------------------------- checks
def v2_csv(b, idx, R):
    problems, n = [], 0
    for name, raw, key, col in b.csvref:
        row = idx.get(key)
        if row is None:
            problems.append(f"{name}: no aggregate.csv row for {key}")
            continue
        n += 1
        got = float(row[col])
        if abs(got - float(raw)) > 1e-12 * max(1.0, abs(float(raw))):
            problems.append(f"{name}: JSON {raw!r} != CSV {got!r} ({col})")
    # labels and counts against the CSV summary rows
    for c in C.CLASSES:
        slug, t = C.SLUG[c][0], TAG[c]
        for W, w in WSUF.items():
            row = idx[("spec_curve_summary", slug, W, "", "", "r_min_over_specs", "none")]
            n += 1
            if row["summary_label"] != b.m[f"SpcLabel{t}{w}"]["raw"]:
                problems.append(f"SpcLabel{t}{w}: label differs from aggregate.csv")
            counts = dict(kv.split("=") for kv in row["label_counts"].split(";") if kv)
            for short, stat in (("Npos", "supports_positive"), ("Nneg", "supports_negative"),
                                ("Nnull", "null"), ("Nunid", "unidentified")):
                n += 1
                if int(counts.get(stat, 0)) != b.m[f"Spc{short}{t}{w}"]["raw"]:
                    problems.append(f"Spc{short}{t}{w}: count differs from aggregate.csv")
    return {"passed": not problems, "n_checked": n, "problems": problems}


def v3_format(b, R):
    problems, n = [], 0
    sc = R["spec_curve.json"]
    # criterion 4 on all 135 curve cells, with the same formatter as the emitted ones
    for c in C.CLASSES:
        for s_id in C.SPEC_IDS:
            for W in WSUF:
                cell = sc["classes"][c]["specs"][s_id]["perW"][W]
                lo = float(fmt_sym(cell["ci_clustered"][0], 3, True)[0])
                hi = float(fmt_sym(cell["ci_clustered"][1], 3, True)[0])
                st = cell["status"]
                n += 1
                ok = {"supports_positive": lo > 0, "supports_negative": hi < 0,
                      "null": lo <= 0 <= hi}.get(st, True)
                if not ok:
                    problems.append(f"{c} {s_id} W={W}: status {st} but printed [{lo}, {hi}]")
    # outward rules enclose the raw value; symmetric rules round-trip within half an ulp
    for name, e in b.m.items():
        rule, raw, pr = e["rule"], e["raw"], e["printed"]
        if rule == "outward (floor)":
            n += 1
            if not float(pr) <= float(raw):
                problems.append(f"{name}: floor {pr} > raw {raw!r}")
        elif rule == "outward (ceil)":
            n += 1
            if not float(pr) >= float(raw):
                problems.append(f"{name}: ceil {pr} < raw {raw!r}")
        elif rule.startswith("symmetric") or rule.startswith("sign-preserving"):
            n += 1
            d = len(pr.split(".")[1]) if "." in pr else 0
            if abs(float(pr) - float(raw)) > 0.5 * 10 ** (-d) + 1e-15:
                problems.append(f"{name}: {pr} is not {raw!r} rounded at {d} dec")
            if float(raw) != 0 and float(pr) != 0 and (float(pr) > 0) != (float(raw) > 0):
                problems.append(f"{name}: printed sign differs from raw")
    below = [k for k, e in b.m.items() if e["rule"] == "below printing precision"]
    return {"passed": not problems, "n_checked": n, "problems": problems,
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


def v4_collisions(b):
    ex = existing_names()
    clash = sorted(f"{k} (in {ex[k]})" for k in b.m if k in ex)
    return {"passed": not clash, "n_new": len(b.m), "n_existing": len(ex),
            "collisions": clash}


def v5_rvres(b, R):
    hand = {}
    with open(os.path.join(MS, "revision_macros.tex"), encoding="utf-8") as f:
        for line in f:
            mm = re.match(r"\\newcommand\{\\(RvRes[A-Za-z]+)\}\{(.*)\}\s*%(.*)$", line.strip())
            if mm:
                nums = re.findall(r"[-+]?\d+\.\d+", mm.group(3))
                hand[mm.group(1)] = {"printed": mm.group(2).strip(),
                                     "raw": float(nums[-1]) if nums else None}
    sbm = R["spec_curve.json"]["classes"]["SBM"]["specs"]["S1"]["perW"]
    pairs = [("RvResWeak", "SpcSBMSoneweak"), ("RvResMid", "SpcSBMSonemid"),
             ("RvResStrong", "SpcSBMSonestrong"),
             ("RvResWeakCIlo", "SpcSBMSoneweakCIlo"), ("RvResWeakCIhi", "SpcSBMSoneweakCIhi"),
             ("RvResStrongCIlo", "SpcSBMSonestrongCIlo"),
             ("RvResStrongCIhi", "SpcSBMSonestrongCIhi")]
    checks, printed_diffs, raw_diffs = [], set(), []
    for hname, sname in pairs:
        if hname not in hand:
            raise Stop(f"{hname} not found in revision_macros.tex")
        h, s = hand[hname], b.m[sname]
        rawdiff = abs(h["raw"] - float(s["raw"])) if h["raw"] is not None else None
        same = h["printed"] == s["printed"]
        checks.append({"hand": hname, "hand_printed": h["printed"], "hand_raw": h["raw"],
                       "new": sname, "new_printed": s["printed"], "new_raw": s["raw"],
                       "printed_equal": same, "raw_abs_diff": rawdiff})
        if not same:
            printed_diffs.add(hname)
        if rawdiff is None or rawdiff > 1e-9:
            raw_diffs.append(hname)
    # three hand macros that S4 does not emit
    p = sbm["20.0"]["p"]
    h = hand["RvResStrongP"]
    same = h["printed"] == f"{p:.2f}"
    rawdiff = abs(h["raw"] - p)
    checks.append({"hand": "RvResStrongP", "hand_printed": h["printed"], "hand_raw": h["raw"],
                   "new": "(spec_curve S1 SBM W=20 p)", "new_printed": f"{p:.2f}", "new_raw": p,
                   "printed_equal": same, "raw_abs_diff": rawdiff})
    if not same:
        printed_diffs.add("RvResStrongP")
    if rawdiff > 1e-9:
        raw_diffs.append("RvResStrongP")
    for hname, W in (("RvResWeakCIshort", "0.5"), ("RvResStrongCIshort", "20.0")):
        lo, hi = sbm[W]["ci_clustered"]
        mine = f"[{lo:+.2f},\\,{hi:+.2f}]"
        same = hand[hname]["printed"] == mine
        checks.append({"hand": hname, "hand_printed": hand[hname]["printed"], "hand_raw": None,
                       "new": f"(two-decimal form of S1 SBM W={W} clustered interval)",
                       "new_printed": mine, "new_raw": [lo, hi], "printed_equal": same,
                       "raw_abs_diff": None})
        if not same:
            printed_diffs.add(hname)
    expected = set(RVRES_EXCEPTION)
    exception_ok = all(
        any(c["hand"] == k and c["hand_printed"] == v[0] and c["new_printed"] == v[1]
            for c in checks) for k, v in RVRES_EXCEPTION.items())
    passed = (printed_diffs == expected) and exception_ok and not raw_diffs
    return {"passed": passed, "n_checks": len(checks),
            "printed_differences": sorted(printed_diffs),
            "declared_exception": {k: {"hand": v[0], "new": v[1]}
                                   for k, v in RVRES_EXCEPTION.items()},
            "exception_is_the_only_difference": printed_diffs == expected and exception_ok,
            "raw_disagreements": raw_diffs, "checks": checks}


# ---------------------------------------------------------------- write
HEADER = [
    "% Auto-generated by experiments/2026-11-27_spec_curve_reanalysis/code/spec_macros.py",
    "% Specification-curve re-analysis numbers (single source of truth). Do not edit by hand.",
    "% Suffixes: weak = W 0.5, mid = W 4, strong = W 20. Classes: ER, BA, SBM, Cav, WS.",
    "% Specifications Sone..Snine = S1..S9 of the campaign's plan.md (S1 = published",
    "%   {<k>,<k^2>,B}); no specification is principal (author decision D2).",
    "% Sample: the SEEDED re-analysis (bandwidth_seeded.json, 120 graphs per class,",
    "%   N=1000), the same graphs as \\Coll* and \\RvRes*, distinct from the archived",
    "%   unseeded \\Bw* sample.",
    "% \\Spc* : specification curve (R2-4, R4-6). \\SpcSBMSone<w> is the same cell as",
    "%          \\RvRes<W> in revision_macros.tex; the generator checks both prints agree.",
    "% \\Iso* : isolated predictors of <IPR> and r(<F>,B) (R4-3).",
    "% \\Wbt* : W/B test, pooled and within-W R^2 (R2-3).",
    "% \\Mod* : modularity of the seeded SBM graphs (R4-5).",
    "% Intervals: 95 per cent clustered percentile bootstrap, 2000 resamples.",
    "% Every macro, with raw value, source and rounding rule:",
    "%   experiments/2026-11-27_spec_curve_reanalysis/results/spec_macros_provenance.csv",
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
        w.writerow(["macro", "printed", "raw", "source_file", "source_key", "rule",
                    "derivation"])
        for k in sorted(b.m):
            e = b.m[k]
            raw = repr(e["raw"]) if isinstance(e["raw"], float) else e["raw"]
            w.writerow([k, e["printed"], raw, e["source_file"], e["source_key"], e["rule"],
                        e["derivation"]])


def v6_roundtrip(b):
    got = {}
    with open(OUT, encoding="utf-8") as f:
        for line in f:
            mm = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", line.rstrip("\n"))
            if mm:
                got[mm.group(1)] = mm.group(2)
    problems = [k for k in b.m if got.get(k) != b.m[k]["printed"]]
    extra = [k for k in got if k not in b.m]
    n_prov = sum(1 for _ in open(PROV, encoding="utf-8")) - 1
    passed = (not problems and not extra and len(got) == EXPECTED_N == len(b.m)
              and n_prov == EXPECTED_N)
    return {"passed": passed, "n_definitions": len(got), "expected": EXPECTED_N,
            "n_provenance_rows": n_prov, "mismatches": problems, "unexpected": extra}


TEXT_FAMILIES = ("SpcLabel", "SpcNpos", "SpcNneg", "SpcNnull", "SpcNunid")


def v7_texcheck(b):
    os.makedirs(TEXDIR, exist_ok=True)
    tex = os.path.join(TEXDIR, "spec_macros_test.tex")
    pre = [r"\documentclass[3p,times]{elsarticle}",
           r"\usepackage{epsfig}", r"\usepackage{xcolor}", r"\usepackage{amsmath}",
           r"\usepackage{amsthm}", r"\usepackage{amsfonts}", r"\usepackage{amssymb}",
           r"\usepackage{graphicx}", r"\usepackage{epstopdf}",
           r"\usepackage[normalem]{ulem}",
           r"\usepackage[hidelinks,colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}",
           r"\usepackage[english]{babel}",
           "% same macro files, same order as manuscript/main.tex:46-49, then the new one"]
    for fn in ("experimental_macros", "c_macros", "bw_macros", "revision_macros",
               "spec_macros"):
        pre.append(rf"\input{{{os.path.join(MS, fn)}}}")
    body = [r"\begin{document}", r"\noindent"]
    for k in sorted(b.m):
        val = rf"\{k}" if k.startswith(TEXT_FAMILIES) else rf"$\{k}$"
        body.append(rf"MACRO {k}: {val}\par")
    body.append(r"\end{document}")
    with open(tex, "w", encoding="utf-8") as f:
        f.write("\n".join(pre + body) + "\n")
    proc = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                           "spec_macros_test.tex"], cwd=TEXDIR, capture_output=True,
                          text=True)
    logp = os.path.join(TEXDIR, "spec_macros_test.log")
    logtxt = open(logp, encoding="latin-1").read() if os.path.exists(logp) else ""
    errors = [ln for ln in logtxt.splitlines() if ln.startswith("!")]
    undefined = logtxt.count("Undefined control sequence")
    n_typeset = 0
    pdf = os.path.join(TEXDIR, "spec_macros_test.pdf")
    if os.path.exists(pdf):
        txt = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True,
                             text=True).stdout
        n_typeset = len(re.findall(r"^\s*MACRO [A-Za-z]+:", txt, flags=re.M))
    for ext in ("aux", "out", "pdf", "spl"):   # spl: elsarticle side file
        p = os.path.join(TEXDIR, f"spec_macros_test.{ext}")
        if os.path.exists(p):
            os.remove(p)
    passed = (proc.returncode == 0 and not errors and undefined == 0
              and n_typeset == len(b.m) == EXPECTED_N)
    return {"passed": passed, "pdflatex_exit": proc.returncode, "errors": errors[:10],
            "undefined_control_sequences": undefined, "n_typeset": n_typeset,
            "expected": EXPECTED_N, "kept": ["results/texcheck/spec_macros_test.tex",
                                             "results/texcheck/spec_macros_test.log"]}


# ---------------------------------------------------------------- log
def append_log(record):
    with open(LOG, encoding="utf-8") as f:
        log = json.load(f)
    record["run_id"] = f"r{len(log['runs']) + 1:04d}"
    log["runs"].append(record)
    add = log.setdefault("addenda", [])
    if not any(a.get("stage") == "S4" for a in add):
        add.append({"stage": "S4", "date": "2026-11-27",
                    "what": "manuscript/spec_macros.tex, generated by code/spec_macros.py "
                            "from this campaign's results (plan_macros.md)",
                    "addresses": ["R2-4", "R4-6", "R4-3", "R2-3", "R4-5"],
                    "plan": "plan_macros.md (approved 2026-11-27, option (c) for "
                            "criterion 5)"})
    with open(LOG, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)
    return record["run_id"]


def main():
    t_start = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.time()
    steps, status, exit_code, note = {}, "success", 0, ""
    b = None
    try:
        steps["V1"] = v1_inputs()
        print(f"V1: {'PASS' if steps['V1']['passed'] else 'FAIL'} {steps['V1']['problems']}")
        if not steps["V1"]["passed"]:
            raise Stop("V1 failed")
        R = {n: load_json(n) for n in INPUTS if n.endswith(".json")}
        if not R["sbm_regen_check.json"].get("reproduces"):
            raise Stop("gate V7 of S1 did not pass; the plan expects modularity results")
        b = build(R)
        print(f"built {len(b.m)} macros")
        for name, fn in (("V2", lambda: v2_csv(b, csv_index(), R)),
                         ("V3", lambda: v3_format(b, R)),
                         ("V4", lambda: v4_collisions(b)),
                         ("V5", lambda: v5_rvres(b, R))):
            steps[name] = fn()
            summary = {k: v for k, v in steps[name].items()
                       if k not in ("checks", "problems") or (k == "problems" and v)}
            print(f"{name}: {'PASS' if steps[name]['passed'] else 'FAIL'} "
                  f"{json.dumps(summary, ensure_ascii=False)[:600]}", flush=True)
            if not steps[name]["passed"]:
                raise Stop(f"{name} failed")
        write_tex(b)
        write_provenance(b)
        for name, fn in (("V6", lambda: v6_roundtrip(b)), ("V7", lambda: v7_texcheck(b))):
            steps[name] = fn()
            print(f"{name}: {'PASS' if steps[name]['passed'] else 'FAIL'} "
                  f"{json.dumps(steps[name], ensure_ascii=False)[:600]}", flush=True)
            if not steps[name]["passed"]:
                raise Stop(f"{name} failed")
    except Stop as e:
        status, exit_code, note = "failure", 1, str(e)
        print(f"STOP: {e}")
    t1 = time.time()
    rec = {
        "script": "code/spec_macros.py", "stage": "S4",
        "timestamp_start": t_start,
        "timestamp_end": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "wallclock_seconds": round(t1 - t0, 3),
        "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "status": status, "seed": None,
        "parameters": {"expected_macros": EXPECTED_N, "commit_of_inputs": COMMIT,
                       "criterion5_exception": RVRES_EXCEPTION},
        "inputs": {"data_files": [f"results/{n}" for n in INPUTS],
                   "data_hashes": steps.get("V1", {}).get("sha256", {}),
                   "read_only": [f"manuscript/{n}" for n in EXISTING_FILES]},
        "outputs": {"result_files": ["manuscript/spec_macros.tex",
                                     "results/spec_macros_provenance.csv",
                                     "results/texcheck/spec_macros_test.tex",
                                     "results/texcheck/spec_macros_test.log"]
                    if status == "success" else [],
                    "scalar_results": {
                        "n_macros": len(b.m) if b else 0,
                        "verification": {k: {kk: vv for kk, vv in v.items()
                                             if kk not in ("checks", "sha256")}
                                         for k, v in steps.items()},
                        "criterion5_checks": steps.get("V5", {}).get("checks")}},
        "exit_code": exit_code, "stdout_path": "results/run_spec_macros.log",
        "host": platform.node(), "notes": note,
    }
    rid = append_log(rec)
    print(f"{'ALL PASS' if exit_code == 0 else 'FAILED'}  logged as {rid}  "
          f"({t1 - t0:.1f} s)")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
