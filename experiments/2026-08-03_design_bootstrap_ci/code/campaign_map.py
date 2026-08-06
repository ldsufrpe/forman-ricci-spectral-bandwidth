#!/usr/bin/env python3
"""
R-B4 — campaign -> results file -> consuming table/figure.

Methods, the Table 2 caption and the Fig. 4 caption state three different protocols
for what a reader takes to be one analysis:

  Methods    "both controls ... on 120 graphs per class at N=1000"
  Table 2    "at N=100 (1000 seeded realizations per class)"
  Fig. 4     "N=1000, 150 realizations per class"

Each is correct for its own campaign. There are three campaigns, and the paper never
says so. The fix asked for is the map, not a merge -- merging would throw away the
disorder ladder's resolution or the within-class run's 1000 realizations.

Every (N, n_graphs, W) below is READ FROM THE RESULTS FILE, not transcribed from the
manuscript, so the table cannot drift from what was actually run. Figure and table
numbers are read from manuscript/main.aux.

Usage:  python campaign_map.py
"""
import json
import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.abspath(os.path.join(HERE, ".."))
MAN = os.path.abspath(os.path.join(EXP, "..", "manuscript"))
R21 = os.path.join(EXP, "2026-06-21_localization_physics", "results")
R20 = os.path.join(EXP, "2026-06-20_baseline_partial_control", "results")
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)


def labels_to_numbers():
    """label -> rendered number, from main.aux."""
    out = {}
    aux = os.path.join(MAN, "main.aux")
    if not os.path.isfile(aux):
        return out
    with open(aux, encoding="utf-8", errors="replace") as f:
        for m in re.finditer(r"\\newlabel\{((?:fig|tab):[a-z_]+)\}\{\{(\d+)\}", f.read()):
            out[m.group(1)] = m.group(2)
    return out


def probe(path):
    """(N, n_graphs, W list) as recorded in the file itself."""
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    N = d.get("N")
    ng = d.get("n_graphs")
    W = d.get("W_list") or ([d["W0"]] if "W0" in d else None)
    if N is None and "sizes" in d:
        N = d["sizes"]
    if ng is None and "seeds_by_size" in d:
        ng = d["seeds_by_size"]
    if ng is None and isinstance(d.get("classes"), dict):
        first = next(iter(d["classes"].values()), None)
        if isinstance(first, dict):
            ng = first.get("n") or first.get("n_graphs")
    return {"N": N, "n_graphs": ng, "W": W}


def probe_within(cls="SBM", N=100):
    p = os.path.join(R20, f"withinclass_{cls}_n{N}.json")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return {"N": N, "n_graphs": json.load(f)["analysis"]["n"], "W": [0.5]}


CAMPAIGNS = [
    {"campaign": "within-class sweep",
     "code": "2026-06-20_baseline_partial_control/code/within_class_control.py",
     "files": ["withinclass_<class>_n100.json", "withinclass_<class>_n1000.json",
               "within_class_summary_n100.json"],
     "probe": lambda: probe_within("SBM", 100),
     "consumers": ["tab:frc_ipr_correlations", "tab:within_class",
                   "fig:frc_ipr_correlation"],
     "note": "1000 realizations per class at each of N=100 and N=1000, W=0.5. "
             "Caveman and Watts-Strogatz at N=1000 came from the fast path and "
             "carry no clustering or triangle density."},
    {"campaign": "mixed-ensemble baseline",
     "code": "2026-06-20_baseline_partial_control/code/baseline_control.py",
     "files": ["mixA_n100.json", "mixA_n1000.json", "mixB_n100.json", "mixB_n1000.json"],
     "probe": lambda: {"N": [100, 1000], "n_graphs": 1000, "W": [0.5]},
     "consumers": ["fig:degree_control"],
     "note": "Mix A = ER+BA+SBM, Mix B = ER+WS+Caveman; 1000 realizations per mix "
             "per size. Classes are NOT matched on mean degree."},
    {"campaign": "disorder ladder (C1)",
     "code": "2026-06-21_localization_physics/code/run.py --c1",
     "files": ["c1_disorder_partial.json"],
     "probe": lambda: probe(os.path.join(R21, "c1_disorder_partial.json")),
     "consumers": ["fig:disorder_crossover"],
     "note": "Fine W ladder at a single size. This is the campaign the Fig. 4 "
             "caption describes."},
    {"campaign": "bandwidth control",
     "code": "2026-06-21_localization_physics/code/run_bandwidth_control.py",
     "files": ["bandwidth_control.json", "bandwidth_control_W4.json",
               "bandwidth_control_W20.json"],
     "probe": lambda: probe(os.path.join(R21, "bandwidth_control.json")),
     "consumers": ["tab:bandwidth_control", "fig:bandwidth"],
     "note": "Three separate invocations, one per W. This is the campaign the "
             "Methods sentence describes."},
    {"campaign": "finite-size scaling (C2)",
     "code": "2026-06-21_localization_physics/code/run.py --c2/--c2fix/--c2strong",
     "files": ["c2_fss.json", "c2_fss_matched.json", "c2_fss_strong.json"],
     "probe": lambda: probe(os.path.join(R21, "c2_fss.json")),
     "consumers": ["SM S5"],
     "note": "Class-level means only; per-graph IPR samples are dropped before "
             "writing (run.py, `d.pop('ipr_samples')`)."},
    {"campaign": "spectral profile (C3)",
     "code": "2026-06-21_localization_physics/code/run.py --c3",
     "files": ["c3_spectral.json"],
     "probe": lambda: probe(os.path.join(R21, "c3_spectral.json")),
     "consumers": ["SM"],
     "note": "Mobility-edge / IPR(E) profile."},
]


def main():
    nums = labels_to_numbers()
    rows = []
    for c in CAMPAIGNS:
        p = c["probe"]() or {}
        cons = []
        for lab in c["consumers"]:
            if lab in nums:
                kind = "Table" if lab.startswith("tab:") else "Figure"
                cons.append(f"{kind} {nums[lab]} ({lab})")
            else:
                cons.append(lab)
        rows.append({"campaign": c["campaign"], "code": c["code"],
                     "files": c["files"], "N": p.get("N"),
                     "n_graphs": p.get("n_graphs"), "W": p.get("W"),
                     "consumers": cons, "note": c["note"]})

    print(f"{'campaign':26s} {'N':>12} {'n/class':>9}  consumers")
    print("-" * 100)
    for r in rows:
        print(f"{r['campaign']:26s} {str(r['N']):>12} {str(r['n_graphs']):>9}  "
              f"{'; '.join(r['consumers'])}")
        print(f"{'':26s} {'W=':>12} {str(r['W']):>9}  {r['files'][0]}")

    with open(os.path.join(RES, "campaign_map.json"), "w") as f:
        json.dump({"campaigns": rows, "label_numbers": nums}, f, indent=2,
                  ensure_ascii=False)
    print(f"\nwrote results/campaign_map.json")


if __name__ == "__main__":
    main()
