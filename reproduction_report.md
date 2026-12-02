# Reproduction report

Every command in the README was executed on a fresh copy of this repository before this
version was published. This file records what was run, in what environment, what came
out, and where the reproduction stops being exact.

This is the second version of the report. The first (2026-08-06) covered the five figure
and verification commands of the first release; it is summarized at the end. This run
repeats those five and adds the ten commands of the two re-analyses added in the revision
(`2026-11-27_spec_curve_reanalysis` and `2026-11-30_ollivier_reanalysis`).

Date of this run: **2026-12-02**.

## Method

The release tree was copied to a scratch directory without its `.git` and without any
virtualenv. A fresh environment was created there and only the documented commands were
run, in the order of the README, from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# figures and identity check
python figures/make_paper_figures.py
python figures/make_figure1.py
python experiments/2026-08-03_design_bootstrap_ci/code/make_figures.py
python experiments/2026-06-21_localization_physics/code/make_figures.py
python scripts/verify.py
# Ollivier-Ricci re-analysis (the curvature is read, not recomputed)
python experiments/2026-11-30_ollivier_reanalysis/code/regen_graphs.py
python experiments/2026-11-30_ollivier_reanalysis/code/orc_analysis.py
python experiments/2026-11-30_ollivier_reanalysis/code/build_aggregate.py
python experiments/2026-11-30_ollivier_reanalysis/code/verify.py
python experiments/2026-11-30_ollivier_reanalysis/code/orc_reference.py --check
# specification-curve re-analysis
python experiments/2026-11-27_spec_curve_reanalysis/code/verify.py --smoke
python experiments/2026-11-27_spec_curve_reanalysis/code/spec_curve.py
python experiments/2026-11-27_spec_curve_reanalysis/code/isolated_predictors.py
python experiments/2026-11-27_spec_curve_reanalysis/code/wb_scaling.py
python experiments/2026-11-27_spec_curve_reanalysis/code/modularity_sbm.py
python experiments/2026-11-27_spec_curve_reanalysis/code/build_aggregate.py
python experiments/2026-11-27_spec_curve_reanalysis/code/verify.py
```

Every file of the scratch copy was then compared with the file shipped here: PNG, CSV,
NPZ and logs byte for byte; PDF by rendering both at 150 dpi and comparing pixels when the
bytes differ; JSON and JSONL value by value.

### Environment

| item | value |
|---|---|
| OS | Ubuntu 24.04.5 LTS (kernel 7.0.0-44-generic) |
| CPU | AMD Ryzen 7 3700U (4 cores, 8 threads) |
| Python | 3.12.3 |
| LaTeX | pdfTeX 3.141592653-2.6-1.40.25 (TeX Live 2023/Debian) |
| pdftocairo | 24.02.0 (poppler-utils) |
| Python packages | the pins of `requirements.txt` (`numpy==2.4.2`, `scipy==1.17.0`, `networkx==3.6.1`, `matplotlib==3.10.8`, `scienceplots==2.2.1`), plus the 9 dependencies pip resolved for them |

## Results

| Command | Result | Wall time | Notes |
|---|---|---|---|
| `pip install -r requirements.txt` | **pass** | | 14 packages |
| `figures/make_paper_figures.py` | **pass** | 8 s | Figs. 2, 3, 4, S1 and the earlier Fig. S5, as `{pdf,png}` |
| `figures/make_figure1.py` | **pass** | 4 s | Fig. 1; re-checks that the three examples are strictly monotone in (⟨F⟩, ⟨IPR⟩): they are |
| `2026-08-03_design_bootstrap_ci/code/make_figures.py` | **pass** | 2 s | Fig. 5 into `figures/`, plus two local diagnostics |
| `2026-06-21_localization_physics/code/make_figures.py` | **pass** | 3 s | Figs. S2, S3 into the campaign's `figures/` |
| `scripts/verify.py` | **pass** | 2 s | output below, identical to the first run |
| `2026-11-30_…/code/regen_graphs.py` | **pass** | 284 s | 480 graphs regenerated; 2520 quantities compared with the archive, every deviation exactly zero |
| `2026-11-30_…/code/orc_analysis.py` | **pass** | 238 s | positive control V7 first (1752 items, maximum deviation 0.0), then the analyses |
| `2026-11-30_…/code/build_aggregate.py` | **pass** | < 1 s | 808 rows |
| `2026-11-30_…/code/verify.py` | **pass** | < 1 s | `all_passed=True`; see below for what it recomputes and what it collects |
| `2026-11-30_…/code/orc_reference.py --check` | **pass** | 130 s | V4: linear program on 1212 edges, maximum deviation 3.6 × 10⁻¹⁵ at α = 0.5 and 0.75; V5 on 3 069 121 edges; V6 |
| `2026-11-27_…/code/verify.py --smoke` | **pass** | 11 s | V0 to V3 |
| `2026-11-27_…/code/spec_curve.py` | **pass** | 86 s | |
| `2026-11-27_…/code/isolated_predictors.py` | **pass** | 25 s | |
| `2026-11-27_…/code/wb_scaling.py` | **pass** | 7 s | |
| `2026-11-27_…/code/modularity_sbm.py` | **pass** | 87 s | 120 block-model graphs regenerated; gate deviations exactly zero for ⟨F⟩, ⟨k⟩, ⟨k²⟩, T and B |
| `2026-11-27_…/code/build_aggregate.py` | **pass** | 1 s | 928 rows |
| `2026-11-27_…/code/verify.py` | **pass** | 2 s | V4, V5, V6, V8; V5 flags three Watts–Strogatz cells with 1786 valid resamples of 2000, as in the archived run |

Total wall time about 16 minutes; the largest resident memory was 469 MiB
(`regen_graphs.py`).

### One defect found and fixed

The first attempt ran the specification-curve commands before the Ollivier–Ricci ones, and
`regen_graphs.py` **failed** at once with `V0 failed: source sha256 …`. Each Ollivier–Ricci
script pins its inputs by sha256, and one of them is
`2026-11-27_spec_curve_reanalysis/results/modularity_sbm.json`. Re-running
`modularity_sbm.py` had rewritten that file with a new `run_record` block (start time,
wall time, memory); no number in it changed, but its hash did. The README now lists the
Ollivier–Ricci commands first and says how to restore the file
(`git checkout -- …/modularity_sbm.json`) if the order is reversed. The run reported here
is the second, on a new copy, in that order. No code and no result file was changed.

### Regenerated vs. shipped

| Files | Comparison | Verdict |
|---|---|---|
| PNGs of Figs. 1–5, S1 and the earlier S5 | bytes | **identical** |
| PDFs of the same figures | 150 dpi render, pixel by pixel | **identical** (mean absolute difference 0.000000); the bytes differ only in the embedded creation date |
| Figs. S2, S3 (written to `experiments/2026-06-21_localization_physics/figures/`) | 150 dpi render against `figures/` | **identical** |
| `results/aggregate.csv` of both re-analyses | bytes | **identical** |
| `data/edges_*.npz` and `data/edges_manifest.json` (Ollivier–Ricci) | bytes | **identical** |
| `spec_curve.json`, `isolated_predictors.json`, `wb_scaling.json`, `modularity_sbm.json`, both `verification*.json` of the curve; `reference_checks.json`, `verification.json` of Ollivier–Ricci | values | **identical** outside the `run_record` block |
| `regen_check.json`, `positive_control.json`, `run_record_orc_analysis.json`, `run_record_build_aggregate.json` | values | **identical** outside wall time, timestamps and peak memory |
| every other shipped file | bytes | **identical** (699 files) |

The run also left files that are not part of the release: diagnostic figures and a
`figure_manifest.json` under two campaigns' `figures/`, and one `results/viz_schema.json`
per re-analysis.

### What the Ollivier–Ricci `verify.py` checks

`verify.py` (without `--smoke`) recomputes V0 (sha256 of the inputs), V8 (bootstrap
health) and V9 (round trip of `aggregate.csv`), and collects the other checks from their
result files. In this run those files were themselves regenerated for V1
(`regen_graphs.py`), V7 (`orc_analysis.py`) and V4 to V6 (`orc_reference.py --check`). The
remaining four, V2 (edge lists in the curvature environment), V-lib and V3 (library
conventions and known values) and V-det (bitwise determinism), belong to the curvature
computation, which was not re-run, and are read from the archived files. The collection
prints `items=None` for V6, whose counts are in `reference_checks.json` (1212 edges for
the Lin–Lu–Yau ratio and 1212 for the linear program at α = 0.75).

### `scripts/verify.py` output

```
--- 1. Verification of Identity ---
Identity R^2: 1.0
Max absolute residual from exact formula: 5.684341886080802e-14

--- 2. Experiment C - Cross-class FSS exponent correlation (W=20) ---
  Erdős-Rényi: tau = -0.528, FRC = -17.703
  Barabási-Albert: tau = -0.649, FRC = -37.421
  SBM: tau = -0.543, FRC = -17.341
  Caveman: tau = -0.003, FRC = 9.491
  Watts-Strogatz: tau = -0.353, FRC = -10.268
Cross-class Spearman rho at W=20 (n=5): 0.900

--- 3. Bandwidth Collinearity (W=20) ---
Class Erdős-Rényi: r(FRC, Bandwidth) = -0.9999260893192046
Class Barabási-Albert: r(FRC, Bandwidth) = -0.9967885232639029
Class SBM: r(FRC, Bandwidth) = -0.998446594700773
Class Caveman: r(FRC, Bandwidth) = 0.99997330887663
Class Watts-Strogatz: r(FRC, Bandwidth) = -0.8793200517250607
```

The identity ⟨F⟩ = 4 − 2⟨k²⟩/⟨k⟩ + 3T holds to floating-point round-off, and the output
is the same as in the first run. The script reads archived campaigns and checks the
identity and the archive; it does not reproduce a table of the revised paper.

## What this report does not claim

* **The Ollivier–Ricci curvature was not recomputed with the library.** That needs the
  second environment of `env/requirements_orc.txt` (`scipy<=1.13.1`) and was not set up for
  this run. What was checked: every per-edge file in `results/edge_kappa/` matches the
  sha256 recorded next to its graph in `results/kappa_<class>.jsonl`, `orc_analysis.py`
  refuses to run otherwise, and an independent linear program in the project environment
  reproduces the library's values on 1212 sampled edges to 3.6 × 10⁻¹⁵.
* **`bandwidth_seeded.json` was not regenerated.** Both re-analyses read it, and
  regenerating it means diagonalizing the Hamiltonian for every graph and disorder strength.
  The graphs behind it were regenerated (the 480 of four classes by `regen_graphs.py`, and
  the 120 block-model graphs again by `modularity_sbm.py`), and they match it exactly; the
  caveman graphs were not regenerated by these commands.
* **The campaigns drawn before the seeding fix do not regenerate.** In
  `2026-03-03_frc_ipr_localization`, `2026-06-20_baseline_partial_control` and
  `2026-06-21_localization_physics` the topology came from an unseeded stream, as the README
  and the paper's Data Availability statement explain. Every figure and number from them
  regenerates from the archived per-realization data, which is what was tested; re-running
  their `code/run*.py` produces a new ensemble.

## Minor observations

* `pip` resolved newer versions of the unpinned dependencies than in August (for example
  `pillow` 13.0.0, `contourpy` 1.4.0). The PNGs are still byte-identical.
* `scripts/verify.py` must be run from the repository root, because it opens
  `experiments/...` by relative path. The other scripts resolve their paths from their own
  location.
* The `figure_manifest.json` written by the Fig. 5 script names the figure "Figure 4", its
  number in the first version of the paper.

## First run (2026-08-06), for the record

The first release was tested the same way with the five figure and verification commands.
All passed after one fix: `scienceplots` was missing from `requirements.txt`, so the
documented install could not draw a single figure; `scienceplots==2.2.1` was added. Seven
PNGs were byte-identical and Figs. S2 and S3 pixel-identical. Since then the concept figure
(now Fig. 1) was redrawn on 2026-08-07, and the version shipped here is the redrawn one; it
regenerates byte for byte above.
