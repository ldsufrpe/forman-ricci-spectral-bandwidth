# Forman–Ricci curvature, spectral bandwidth, and Anderson localization on complex networks

Reproducibility repository for the paper *"Mean Augmented Forman–Ricci Curvature and
Anderson Localization on Complex Networks: A Spectral-Bandwidth Diagnostic"* (L. D. da
Silva, F. A. N. Santos, I. R. R. González, D. Barros de Souza), **under revision at
Physica A: Statistical Mechanics and its Applications**. The manuscript text is not part
of this release while it is under revision. What follows is the code, the archived
per-realization data and run logs, and the figures behind it, organized by the campaigns
of the paper's Table A.1.

## What the paper finds

In disordered tight-binding models, `H = −A + diag(ε)` with `ε_i ~ U[−W, W]`, on five
network ensembles (Erdős–Rényi, Barabási–Albert, stochastic block model, connected
caveman, Watts–Strogatz), the association between the mean augmented Forman–Ricci
curvature ⟨F⟩ and eigenstate localization runs mostly through the adjacency spectral
bandwidth B = λ_max − λ_min.

* An exact identity writes ⟨F⟩ = 4 − 2⟨k²⟩/⟨k⟩ + 3T, with T the triangle density per edge.
* Measured per graph, ⟨F⟩ and B are strongly correlated in all five ensembles
  (|r| ≥ 0.876) and nearly collinear in four of them. In the Erdős–Rényi, Barabási–Albert
  and block ensembles they are interchangeable single predictors of the mean inverse
  participation ratio ⟨IPR⟩.
* Information beyond the spectral scale can only enter through T. It was tested under
  nine control specifications fixed in advance, with an identification criterion declared
  before any residual was inspected. Only the stochastic block model passes the criterion
  under every specification. There the residual of T is positive under all nine at weak
  disorder (W = 0.5); at moderate and strong disorder (W = 4 and 20) its sign or its
  separation from zero depends on the specification. In this design the residual cannot
  be separated from the block structure of the generator.
* The same diagnostic finds no residual that holds under every specification for the
  mean Ollivier–Ricci curvature at idleness 1/2, and therefore none for the Lin–Lu–Yau
  curvature, which is twice it on every edge.

## Repository structure

```
.
├── README.md / LICENSE / CITATION.cff / requirements.txt / reproduction_report.md
├── figures/          # the final paper figures and the two scripts that build most of them
├── scripts/
│   ├── verify.py           # independent check of the ⟨F⟩ identity and two headline numbers
│   └── verify_inspect.py   # inspects the shape of the archived result JSONs
└── experiments/
    ├── 2026-03-03_frc_ipr_localization/       # regular-to-small-world, disorder and spectral-window analyses (Tables S1–S3, Fig. S1)
    ├── 2026-06-20_baseline_partial_control/   # within-class sweep and mixed-ensemble baseline (Tables 1, 2; Fig. 2)
    ├── 2026-06-21_localization_physics/       # disorder ladder, bandwidth control, finite-size scaling (Table 3; Figs. 3, 4, S2, S3)
    ├── 2026-08-03_design_bootstrap_ci/        # seeded re-analysis and triangle scaling (Tables 4, B.1; Fig. 5)
    ├── 2026-08-04_clv_branch_classification/  # Chung–Lu–Vu check of the λ_max scale (Supplementary Sec. S6)
    ├── 2026-08-04_triangle_tolerance/         # tolerance and VIF of the triangle term (Table B.1), re-analysis only
    ├── 2026-11-27_spec_curve_reanalysis/      # nine control specifications, isolated predictors, W/B test, modularity (Table 5; Tables S4–S6)
    └── 2026-11-30_ollivier_reanalysis/        # mean Ollivier–Ricci curvature on the same graphs (Table 5, last column; Sec. S9)
```

Each `experiments/<id>/` folder has the same shape: `code/` (the scripts that produced
the results), `results/` (the archived JSON, JSONL and CSV outputs and the run logs; these
are the numbers in the paper), and `env/` (the dependency snapshot and the hardware and
software the campaign ran on). `results/aggregate.csv` collects each campaign's scalars
into one flat table. The Ollivier–Ricci campaign also has `data/`, the edge lists of the
graphs it analysed.

## Campaigns of Table A.1

| Table A.1 row | Results file | Folder | Graph topology regenerates |
|---|---|---|---|
| Within-class sweep | `withinclass_*.json` | `2026-06-20_baseline_partial_control/results/` | no |
| Mixed-ensemble baseline | `mix[AB]_*.json` | same | no |
| Disorder ladder | `c1_disorder_partial.json` | `2026-06-21_localization_physics/results/` | no |
| Bandwidth control | `bandwidth_control*.json` | same | no |
| Seeded re-analysis | `bandwidth_seeded.json` | `2026-08-03_design_bootstrap_ci/results/` | yes |
| Specification curve | `spec_curve.json`, `isolated_predictors.json`, `wb_scaling.json`, `modularity_sbm.json` | `2026-11-27_spec_curve_reanalysis/results/` | yes (same graphs as the seeded re-analysis) |
| Ollivier–Ricci re-analysis | `kappa_per_graph.json`, `isolated_kappa.json`, `spec_curve_kappa.json`, `sbm_sensitivity_kappa.json` | `2026-11-30_ollivier_reanalysis/results/` | yes (same graphs) |
| Triangle scaling | `dr2_scaling.json` | `2026-08-03_design_bootstrap_ci/results/` | yes |
| Finite-size scaling | `c2_fss*.json` | `2026-06-21_localization_physics/results/` | no |

Three folders are not rows of Table A.1 but feed numbers in the paper:
`2026-03-03_frc_ipr_localization` (Tables S1–S3 and Fig. S1, "an independent campaign" in
Sec. 3), `2026-08-04_triangle_tolerance` (the tolerance column of Table B.1, recomputed
from the per-graph vectors of the seeded re-analysis without a new draw) and
`2026-08-04_clv_branch_classification` (Supplementary Sec. S6, on a fresh seeded draw).

The last column is explained under [Reproducibility of the graph ensembles](#reproducibility-of-the-graph-ensembles).

## The two re-analyses added in the revision

Neither diagonalizes the Hamiltonian or recomputes an ⟨IPR⟩. Both read the per-graph
quantities of the seeded re-analysis,
`2026-08-03_design_bootstrap_ci/results/bandwidth_seeded.json` (120 graphs per class at
N = 1000, with ⟨F⟩, ⟨k⟩, ⟨k²⟩, T, B and ⟨IPR⟩ at W = 0.5, 4 and 20). Intervals are 95 per
cent percentile bootstrap intervals with 2000 resamples (seeds 20260620 for iid
resampling, 20260621 for resampling clustered by design point), and the identification
threshold on the tolerance 1 − R² is 0.1.

The nine control specifications are numbered S1 to S9 in the code and (i) to (ix) in the
Supplementary Material, in the same order:

| Code | Paper | Controls |
|---|---|---|
| S1 | (i) | {⟨k⟩, ⟨k²⟩, B} (the form used in Table 4) |
| S2 | (ii) | {⟨k⟩, ⟨k⟩², B} |
| S3 | (iii) | {⟨k²⟩/⟨k⟩} |
| S4 | (iv) | {⟨k²⟩/⟨k⟩, B} |
| S5 | (v) | {⟨k⟩, ⟨k²⟩/⟨k⟩, B} |
| S6 | (vi) | {B, B²} |
| S7 | (vii) | {⟨k²⟩/⟨k⟩, (⟨k²⟩/⟨k⟩)², B} |
| S8 | (viii) | {B, B², B³} |
| S9 | (ix) | {1/B²} |

### `2026-11-27_spec_curve_reanalysis`

| Script | Writes | Used in the paper |
|---|---|---|
| `code/spec_curve.py` | `results/spec_curve.json`: partial r(T, ⟨IPR⟩ \| controls), its intervals and the tolerance of T, for 5 classes × 9 specifications × 3 values of W, with a summary label per class and W | Sec. 4.3; Table S5 |
| `code/isolated_predictors.py` | `results/isolated_predictors.json`: R² of ⟨IPR⟩ on each of ⟨F⟩, B, ⟨k²⟩/⟨k⟩, ⟨k⟩ and T alone, and r(⟨F⟩, B) | Table 5 |
| `code/wb_scaling.py` | `results/wb_scaling.json`: free fit of log⟨IPR⟩ on log W and log B against the fit restricted to log(W/B) | Table S6 |
| `code/modularity_sbm.py` | `results/sbm_regen_check.json`, `results/modularity_sbm.json`: regenerates the 120 block-model graphs from their seeds and checks them against the archive, then the modularity Q of the planted partition and the joint control on T and Q | Sec. 5.1; Table S4 |
| `code/build_aggregate.py` | `results/aggregate.csv` (one row per estimate) | |
| `code/verify.py` | `results/verification_smoke.json` (with `--smoke`) and `results/verification.json` | |

`results/spec_macros_provenance.csv` lists every number of this campaign that the paper
prints, with its raw value, source file and rounding rule. `code/spec_macros.py` wrote it
together with the LaTeX macros of the manuscript; it reads the manuscript sources and does
not run from this repository. `code/make_figures.py` draws the specification curve as a
figure into the campaign's `figures/`; that figure is not in the paper, which reports the
curve as Table S5.

### `2026-11-30_ollivier_reanalysis`

The 480 Erdős–Rényi, Barabási–Albert, block-model and Watts–Strogatz graphs of the seeded
re-analysis were regenerated from their seeds, and the mean Ollivier–Ricci curvature ⟨κ⟩
of each was computed with GraphRicciCurvature 0.6.1 (idleness α = 0.5, exact optimal
transport, `method="OTD"`, unit weights, mean over all edges). By Bourne, Cushing, Liu,
Münch and Peyerimhoff (arXiv:1704.04398), κ_{1/2} = κ_LLY/2 on every edge, so every
correlation, R², tolerance and partial correlation also holds for the Lin–Lu–Yau
curvature. Caveman graphs are excluded by computing cost.

| Script | Environment | Writes |
|---|---|---|
| `code/regen_graphs.py` | project | `data/edges_<class>.npz`, `data/edges_manifest.json`, `results/regen_check.json`: the 480 graphs, checked against the archive |
| `code/orc_compute.py` | `.venv-orc` | `results/kappa_<class>.jsonl` (⟨κ⟩ per graph, with the sha256 of its per-edge array) and `results/edge_kappa/<class>/gNNN.npy` (κ on every edge, canonical edge order); library self-tests in `orc_selftest.json`, `v2_roundtrip.json`, `v6_alpha075.json`, `vdet.json` |
| `code/orc_reference.py` | project | `results/ref_sample.json`, `results/reference_checks.json`: κ recomputed on 1212 sampled edges by an independent linear program (SciPy/HiGHS), the closed form off short cycles, and the Lin–Lu–Yau relation |
| `code/orc_analysis.py` | project | `results/positive_control.json`, `kappa_per_graph.json`, `kappa_correlations.json`, `isolated_kappa.json`, `spec_curve_kappa.json`, `sbm_sensitivity_kappa.json`, `delta_descriptive.json` |
| `code/build_aggregate.py` | project | `results/aggregate.csv` |
| `code/verify.py` | project (`--smoke` also uses `.venv-orc`) | `results/verification.json`, `results/verification_smoke.json` and `results/smoke/` |

In the paper: the last column of Table 5 (`isolated_kappa.json`), Sec. 4.3, and
Supplementary Sec. S9 with Tables S7 (`kappa_correlations.json`) and S8
(`spec_curve_kappa.json`). `results/orc_macros_provenance.csv` lists every printed number,
as above. `orc_analysis.py` first runs a positive control: the same code with T in place
of ⟨κ⟩ must reproduce the specification-curve results of `2026-11-27_spec_curve_reanalysis`
exactly, and it imports that campaign's `code/common.py` after checking its sha256.

## Figures

The file names are the ones the manuscript sources include, and since the revision they
no longer match the printed figure numbers. The printed numbers are:

| In the paper | File | Built by | Data |
|---|---|---|---|
| Fig. 1 (concept) | `figures/figure_S4_concept.{pdf,png}` | `figures/make_figure1.py` | self-contained (small seeded networks) |
| Fig. 2 (correlation) | `figures/figure_1_correlation.{pdf,png}` | `figures/make_paper_figures.py` | `2026-06-20_baseline_partial_control/results/withinclass_*_n1000.json` |
| Fig. 3 (disorder crossover) | `figures/figure_2_disorder_crossover.{pdf,png}` | `figures/make_paper_figures.py` | `2026-06-21_localization_physics/results/c1_disorder_partial.json` |
| Fig. 4 (bandwidth) | `figures/figure_3_bandwidth.{pdf,png}` | `figures/make_paper_figures.py` | `2026-06-21_localization_physics/results/bandwidth_control{,_W4,_W20}.json` |
| Fig. 5 (triangle increment vs. N) | `figures/figure_4_dr2_scaling.{pdf,png}` | `experiments/2026-08-03_design_bootstrap_ci/code/make_figures.py` | `2026-08-03_design_bootstrap_ci/results/dr2_scaling.json` |
| Fig. S1 | `figures/figure_S1_transitions.{pdf,png}` | `figures/make_paper_figures.py` | `2026-03-03_frc_ipr_localization/results/ws_results_*.json`, `disorder_results_*.json` |
| Fig. S2 | `figures/figure_S2_predictive_vs_disorder.pdf` | `experiments/2026-06-21_localization_physics/code/make_figures.py` | `c1_disorder_partial.json` |
| Fig. S3 | `figures/figure_S3_localization_scaling.pdf` | same | `c2_fss*.json` |
| earlier version only | `figures/figure_S5_degree_control.{pdf,png}` | `figures/make_paper_figures.py` | `2026-06-20_baseline_partial_control/results/mix{A,B}_n1000.json` |

`figure_S5_degree_control` belonged to the first version of the Supplementary Material and
is not in the revised paper; it is kept because `make_paper_figures.py` still builds it.
The `figure_manifest.json` that the Fig. 5 script writes still calls that figure "Figure 4",
its number in the first version.

## Requirements

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Pinned versions (see `requirements.txt`): `numpy==2.4.2`, `scipy==1.17.0`,
`networkx==3.6.1`, `matplotlib==3.10.8`, `scienceplots==2.2.1`. The figure scripts set
`text.usetex=True`, which needs a LaTeX installation on the `PATH`, and
`figures/make_paper_figures.py` and `figures/make_figure1.py` call `pdftocairo` (from
`poppler-utils`) to write the PNG companion of each PDF.

The Ollivier–Ricci curvature itself was computed in a second environment, because
GraphRicciCurvature 0.6.1 needs `scipy<=1.13.1`. Its pins are in
`experiments/2026-11-30_ollivier_reanalysis/env/requirements_orc.txt`. That computation
was **not** re-run for this release; the per-edge values in `results/edge_kappa/` and the
run logs are its record, and nothing in the commands below needs the second environment.

## Reproducing the paper's figures and numbers

All commands are run from the repository root, with the virtualenv above activated. Each
was executed on a fresh copy of this repository before it was published, and the outcome
is in `reproduction_report.md`; times are wall-clock on a 4-core laptop, about 16 minutes
in all. The scripts write into `results/` and `figures/` in place, so after a run
`git status` and `git diff` show what changed. After the whole sequence, every PNG, CSV and
edge list is byte-identical to the archived one, the PDFs differ only in their embedded
creation date, and the JSON files differ only in run-time bookkeeping (the `run_record`
block, timestamps, wall time, memory). The figure scripts and the two `build_aggregate.py`
also leave untracked files (diagnostic figures under the campaigns' `figures/` and a
`results/viz_schema.json` per campaign).

| Paper item | Command | Time |
|---|---|---|
| Figs. 2, 3, 4, S1 (and the earlier Fig. S5) | `python figures/make_paper_figures.py` | 8 s |
| Fig. 1 | `python figures/make_figure1.py` | 4 s |
| Fig. 5 | `python experiments/2026-08-03_design_bootstrap_ci/code/make_figures.py` | 2 s |
| Figs. S2, S3 | `python experiments/2026-06-21_localization_physics/code/make_figures.py` | 3 s |
| The ⟨F⟩ identity and two headline numbers | `python scripts/verify.py` | 2 s |
| Regeneration of the 480 graphs | `python experiments/2026-11-30_ollivier_reanalysis/code/regen_graphs.py` | 5 min |
| Ollivier–Ricci analyses (Table 5, last column; Tables S7, S8) | `python experiments/2026-11-30_ollivier_reanalysis/code/orc_analysis.py` | 4 min |
| Its aggregate table and checks | `python experiments/2026-11-30_ollivier_reanalysis/code/build_aggregate.py`, then `.../code/verify.py` | 1 s |
| Independent check of κ on sampled edges | `python experiments/2026-11-30_ollivier_reanalysis/code/orc_reference.py --check` | 2 min |
| Checks of the specification-curve inputs | `python experiments/2026-11-27_spec_curve_reanalysis/code/verify.py --smoke` | 11 s |
| Specification curve (Table S5, Sec. 4.3) | `python experiments/2026-11-27_spec_curve_reanalysis/code/spec_curve.py` | 1.5 min |
| Isolated predictors (Table 5) | `python experiments/2026-11-27_spec_curve_reanalysis/code/isolated_predictors.py` | 25 s |
| W/B test (Table S6) | `python experiments/2026-11-27_spec_curve_reanalysis/code/wb_scaling.py` | 7 s |
| Block-model regeneration and modularity (Table S4) | `python experiments/2026-11-27_spec_curve_reanalysis/code/modularity_sbm.py` | 1.5 min |
| Its aggregate table and checks | `python experiments/2026-11-27_spec_curve_reanalysis/code/build_aggregate.py`, then `.../code/verify.py` | 3 s |

**Order matters between the two re-analyses.** Every Ollivier–Ricci script first checks
the sha256 of its inputs, among them
`2026-11-27_spec_curve_reanalysis/results/modularity_sbm.json`. Re-running
`modularity_sbm.py` rewrites that file with a new `run_record` block (start time, wall
time, memory), so its hash changes although no number does, and the Ollivier–Ricci
scripts then stop with `V0 failed: source sha256 ...`. Run the Ollivier–Ricci rows before
the specification-curve rows, as in the table, or restore the file first with
`git checkout -- experiments/2026-11-27_spec_curve_reanalysis/results/modularity_sbm.json`.

Fig. S2 and Fig. S3 are written to `experiments/2026-06-21_localization_physics/figures/`,
not to `figures/`; compare or copy them by hand. `scripts/verify.py` must be run from the
repository root, because it opens `experiments/...` by relative path.

## Reproducibility of the graph ensembles

Every reported Pearson and Spearman coefficient can be recomputed from the archived
per-realization arrays in `results/`. Regenerating the ensembles themselves is more
limited, as the paper's Data Availability statement says.

The disorder realizations are seeded (`BASE_SEED = 20260620`, `ε_i ~ U[−W, W]`) and
reproduce exactly. In the campaigns marked "no" in the table above
(`2026-03-03_frc_ipr_localization`, `2026-06-20_baseline_partial_control` and
`2026-06-21_localization_physics`), the graph topology was drawn from an unseeded stream:
`np.random.seed()` fixed only the generator parameters, while the NetworkX generators draw
their edges from Python's `random` module, which those runs never seeded. Those particular
graphs cannot be recovered. Re-running a campaign's `code/run*.py` produces a new ensemble
from the same distribution, not the archived one; on one headline coefficient, the
block-model partial correlation r(F, IPR | k, k²) of the bandwidth control, a re-run gave
+0.531 against the archived +0.601. For those campaigns `results/*.json` is the record of
the graphs behind the paper.

The runner was then corrected (`gen_graphs(..., topo_seed=0)` in
`2026-06-21_localization_physics/code/run.py` seeds Python's `random` as well). The
seeded re-analysis and the triangle scaling of `2026-08-03_design_bootstrap_ci`, the
Chung–Lu–Vu check, and the two re-analyses of November 2026 use it. The commands above
test this directly: `modularity_sbm.py` regenerates the 120 block-model graphs and
`regen_graphs.py` the 480 graphs of four classes, and both compare every graph with the
archive.

## Citation

See `CITATION.cff`. The paper is under revision; the DOI and `preferred-citation` fields
will be filled in once it is accepted. Until then, cite this repository with the metadata
in `CITATION.cff`.

## License

Code (`figures/*.py`, `scripts/*.py`, `experiments/*/code/*.py`) is released under the
MIT License; see `LICENSE`. Data and figures (`experiments/*/results/`,
`experiments/*/data/`, `figures/*.pdf`, `figures/*.png`) are additionally released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): reuse with attribution.
