# Forman–Ricci curvature, spectral bandwidth, and localization on complex networks

Reproducibility repository for the paper *"Spectral Bandwidth Explains the Correlation
between Mean Augmented Forman–Ricci Curvature and Localization on Complex Networks"*
(L. D. da Silva, F. A. N. Santos, I. R. R. González, D. Barros de Souza — **in review at
Chaos, Solitons & Fractals**). The manuscript text itself is not part of this release
while it is under review; what follows is the code, data, and figures behind it.

## What this is

This repository contains the code, the archived per-run results, and the final figures
for the six simulation/re-analysis campaigns behind the paper's central claim: the
mean augmented Forman–Ricci curvature ⟨F⟩ of a network obeys the exact identity
⟨F⟩ = 4 − 2⟨k²⟩/⟨k⟩ + 3T (T = triangle density), which makes it close to collinear with
the adjacency spectral bandwidth B = λ_max − λ_min in every ensemble tested — so ⟨F⟩'s
correlation with Anderson-localization strength is largely a bandwidth/degree effect,
with one exception (a triangle residual, significant only in the stochastic block model
at weak-to-moderate disorder). This is the curated, reproducible subset of a larger
private research workspace — not that workspace itself.

## Repository structure

```
.
├── README.md / LICENSE / CITATION.cff / requirements.txt
├── figures/                        # the 9 final paper figures + the 2 scripts that build them
│   ├── figure_1_correlation.{pdf,png}          (main text, Fig. 1)
│   ├── figure_2_disorder_crossover.{pdf,png}   (main text, Fig. 2)
│   ├── figure_3_bandwidth.{pdf,png}            (main text, Fig. 3)
│   ├── figure_4_dr2_scaling.{pdf,png}          (main text, Fig. 4)
│   ├── figure_S1_transitions.{pdf,png}         (supplementary, Fig. S1)
│   ├── figure_S2_predictive_vs_disorder.pdf    (supplementary, Fig. S2)
│   ├── figure_S3_localization_scaling.pdf      (supplementary, Fig. S3)
│   ├── figure_S4_concept.{pdf,png}             (supplementary, Fig. S4)
│   ├── figure_S5_degree_control.{pdf,png}      (supplementary, Fig. S5)
│   ├── make_paper_figures.py       # builds Figs. 1, 2, 3, S1, S5
│   └── make_figure1.py             # builds Fig. S4 (self-contained, procedural graphs)
├── scripts/
│   ├── verify.py                   # independent check of the ⟨F⟩ identity + 2 headline numbers
│   └── verify_inspect.py           # inspects the shape of the archived result JSONs
└── experiments/
    ├── 2026-03-03_frc_ipr_localization/       # correlation across 5 ensembles (Tables 1-5, Fig. S1)
    ├── 2026-06-20_baseline_partial_control/   # degree/clustering control (Fig. 1, Fig. S5)
    ├── 2026-06-21_localization_physics/       # bandwidth + disorder ladder (Figs. 2, 3, S2, S3)
    ├── 2026-08-03_design_bootstrap_ci/        # design-clustered bootstrap CIs (Fig. 4)
    ├── 2026-08-04_clv_branch_classification/  # Chung-Lu-Vu asymptotic check (λ_max scale)
    └── 2026-08-04_triangle_tolerance/         # tolerance/VIF of the triangle term (re-analysis)
```

Each `experiments/<id>/` folder has the same shape: `code/` (the scripts that produced
the results), `results/` (the archived JSON/CSV outputs and run logs — the numbers in
the paper), and `env/` (the pinned dependency snapshot and the hardware/software the
campaign ran on).

## Requirements

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Pinned versions (see `requirements.txt`): `numpy==2.4.2`, `scipy==1.17.0`,
`networkx==3.6.1`, `matplotlib==3.10.8`. The figure scripts also import `scienceplots`
and call the external `pdftocairo` binary (from `poppler-utils`) to rasterize a PNG
companion for each PDF; `pdftocairo` is optional — figure generation still produces the
PDF without it (`make_paper_figures.py`/`make_figure1.py` require it directly, some
`experiments/*/code/make_figures.py` scripts fall back gracefully, see
`reproduction_report.md`). Figures use `text.usetex=True`, which additionally requires a
LaTeX installation (`latex`, `dvips`/`pdflatex` toolchain) on the `PATH`.

## Reproducing the paper figures

All commands are run from the repository root, with the virtualenv above activated. Each
row was actually executed as part of preparing this release; the result is logged in
`reproduction_report.md`.

| Paper item | Command | Produces |
|---|---|---|
| Fig. 1, Fig. 2, Fig. 3, Fig. S1, Fig. S5 | `python figures/make_paper_figures.py` | `figures/figure_{1_correlation,2_disorder_crossover,3_bandwidth,S1_transitions,S5_degree_control}.{pdf,png}` |
| Fig. S4 (concept) | `python figures/make_figure1.py` | `figures/figure_S4_concept.{pdf,png}` |
| Fig. 4 (dR² scaling) | `python experiments/2026-08-03_design_bootstrap_ci/code/make_figures.py` | `figures/figure_4_dr2_scaling.{pdf,png}` (copied out by the script itself) and `experiments/2026-08-03_design_bootstrap_ci/figures/*` (local diagnostics) |
| Fig. S2, Fig. S3 | `python experiments/2026-06-21_localization_physics/code/make_figures.py` | `experiments/2026-06-21_localization_physics/figures/figure_S2_predictive_vs_disorder.pdf`, `figure_S3_localization_scaling.pdf` — **not** copied automatically into `figures/`; compare or copy by hand if you regenerate them |
| Identity ⟨F⟩ = 4 − ⟨k²⟩/⟨k⟩ + 3T, and 2 headline correlation numbers | `python scripts/verify.py` | stdout only (prints R², max residual, a Spearman ρ, and per-class `r(F,B)`) |

## Data & experiments

There are no external datasets: every network is generated procedurally at run time by
NetworkX generators (Erdős–Rényi, Barabási–Albert, stochastic block model, connected
Caveman, Watts–Strogatz). `results/*.json` in each `experiments/<id>/` folder is the
archived, already-computed output of those generators plus the tight-binding
diagonalization (`H = −A + diag(ε)`, `ε ~ U[−W, W]`) — these are the numbers the paper
reports, not a cache that a re-run is expected to reproduce exactly. `results/aggregate.csv`
collects the per-campaign scalars into one flat table; `results/viz_schema.json` documents
the plotting contract for each figure.

**Reproducibility caveat — read before re-running any `code/run*.py`.** Disorder
realizations are seeded (`BASE_SEED = 20260620`, `ε_i ~ U[−W,W]` via NumPy's generator)
and reproduce exactly. The **graph topologies themselves do not**, in the campaigns
migrated from before this was noticed (`2026-03-03_frc_ipr_localization` and the `run.py`
family under `2026-06-*`/`2026-08-*`): `np.random.seed()` only fixes generator
*parameters* (e.g. BA's `m`, ER's `p`, WS's `k`/`p_rewire`), while NetworkX's graph
constructors draw their actual edges from Python's global `random` module, which the
code never seeds. Measured effect on a headline coefficient: re-running the SBM
bandwidth-control cell changes the partial correlation `r(F, IPR | k, k²)` from the
archived +0.601 to +0.531 (Δ ≈ 0.07). One campaign, `2026-08-04_clv_branch_classification`,
draws its own fresh seeded sample explicitly *because* the design behind the bandwidth
control predates this fix and "cannot be regenerated" (see that campaign's `README.md`).
**Practical takeaway:** re-running `code/run*.py` reproduces the statistical picture (each
cell still averages ~1000 realizations from a stable distribution) but not the archived
numbers bit-for-bit; treat `results/*.json` as the authoritative record of the graph
instances behind the paper's tables, not something a re-run is expected to recreate.

## Citation

See `CITATION.cff`. The paper is currently in review; the DOI/`preferred-citation`
fields will be filled in once it is accepted. Until then, cite this repository directly
using the metadata in `CITATION.cff`.

## License

Code (`figures/*.py`, `scripts/*.py`, `experiments/*/code/*.py`) is released under the
MIT License — see `LICENSE`. Data and figures (`experiments/*/results/`, `figures/*.pdf`,
`figures/*.png`) are additionally released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): reuse with attribution.
