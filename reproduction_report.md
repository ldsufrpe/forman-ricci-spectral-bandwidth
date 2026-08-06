# Reproduction report

Every command advertised in the README was executed before this repository was
published. This file records what was run, in what environment, what came out, and
where the reproduction stops being exact. It is deliberately specific about the last
part: the figures and the verification script regenerate exactly; a full re-run of the
original campaigns does not, for a reason documented below and in the paper itself.

Date of this run: **2026-08-06**.

## Method

The release tree was copied to a scratch directory **without** its virtualenv, a fresh
environment was created there, and only the documented commands were run — so nothing
in the developer's machine state could contribute:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python figures/make_paper_figures.py
python figures/make_figure1.py
python experiments/2026-08-03_design_bootstrap_ci/code/make_figures.py
python experiments/2026-06-21_localization_physics/code/make_figures.py
python scripts/verify.py
```

The regenerated artifacts were then compared against the ones shipped here.

### Environment

| item | value |
|---|---|
| OS | Ubuntu 24.04.4 LTS (kernel 7.0.0-28-generic) |
| CPU | AMD Ryzen 7 3700U |
| Python | 3.12.3 |
| LaTeX | pdfTeX 3.141592653-2.6-1.40.25 (TeX Live 2023/Debian) |
| pdftocairo | 24.02.0 (poppler-utils) |
| Python packages | exactly the pins in `requirements.txt` |

## Results

| Command | Result | Notes |
|---|---|---|
| `pip install -r requirements.txt` | **pass** | 13 packages resolved from the pins |
| `python figures/make_paper_figures.py` | **pass** | writes Fig. 1, 2, 3, S1, S5 as `{pdf,png}` |
| `python figures/make_figure1.py` | **pass** | writes Fig. S4 as `{pdf,png}`; also re-checks that the concept example is strictly monotone in (⟨F⟩, ⟨IPR⟩) — it is |
| `python experiments/2026-08-03_design_bootstrap_ci/code/make_figures.py` | **pass** | writes Fig. 4 into `figures/` plus two local diagnostics and a `figure_manifest.json` |
| `python experiments/2026-06-21_localization_physics/code/make_figures.py` | **pass** | writes Fig. S2 and S3 into `experiments/2026-06-21_localization_physics/figures/` (not into `figures/` — see README) |
| `python scripts/verify.py` | **pass** | numbers below |

### One defect found and fixed

The first attempt **failed**: all four figure scripts stopped at
`ModuleNotFoundError: No module named 'scienceplots'`. The package was named in the
README prose and pinned in the per-campaign snapshots under `experiments/*/env/`, but it
was missing from the top-level `requirements.txt` — so the documented install command
produced an environment that could not draw a single figure. `scienceplots==2.2.1` (the
version the campaigns recorded) was added to `requirements.txt`, and the run above is
the re-run after that fix. The system-level dependencies that pip cannot install (LaTeX,
`pdftocairo`) are now also listed as comments there, next to the pins.

Scope of the fix: `requirements.txt` only. No figure, no result file, and no analysis
code was touched.

### Figures: regenerated vs. shipped

All nine paper figures were regenerated from the archived per-realization data and
compared against the files shipped in this repository:

| Figure | Comparison | Verdict |
|---|---|---|
| Fig. 1, 2, 3, 4, S1, S4, S5 | SHA-256 of the PNGs | **byte-identical** |
| Fig. S2, S3 | rendered at 150 dpi and compared pixel by pixel | **pixel-identical** (mean absolute difference 0.000000); the PDF bytes differ only in the embedded creation timestamp |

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

The identity ⟨F⟩ = 4 − 2⟨k²⟩/⟨k⟩ + 3T holds to a maximum absolute residual of
5.7 × 10⁻¹⁴, i.e. to floating-point round-off, and the per-class collinearity between
⟨F⟩ and the spectral bandwidth reproduces the values reported in the paper.

## What this report does *not* claim

**A full re-run of the original campaigns does not regenerate the archived numbers.**
The seeds fix the generator parameters and the diagonal-disorder configurations, which
regenerate exactly, but the *topology* of the archived campaigns was drawn from an
unseeded stream, and those particular graphs cannot be recovered. The runners have since
been corrected to seed the topology. This is stated in the paper's Data Availability
section and in the README; it is repeated here because it is the honest boundary of this
report:

* what was verified — every figure and every verification number regenerates **from the
  archived per-realization data**, exactly;
* what was not — re-running `code/run.py` of a campaign end to end produces a *new*
  ensemble. It runs, and it yields statistically compatible results, but not the same
  numbers.

`experiments/2026-08-04_clv_branch_classification` carries an additional, narrower case
of the same limit, recorded in its own README: its topologies predate the seeding fix
and cannot be regenerated.

## Minor observations

* The two campaign figure scripts resolve their paths from their own file location, so
  they run correctly from any working directory. The README's parenthetical suggesting
  they be run "from that `code/` directory" is unnecessary — the commands in the table
  above, all issued from the repository root, work as written. `scripts/verify.py` is the
  one script that *does* require the repository root as the working directory, because it
  opens `experiments/...` by relative path.
* `pdftocairo` is required by `figures/make_paper_figures.py` and `figures/make_figure1.py`
  (they call it with `check=True`), not optional, as the README states.
