# data/

No input data files: all networks are generated procedurally at run time by the
NetworkX generators in `code/` (Erdős–Rényi, Barabási–Albert, stochastic block,
connected Caveman, Watts–Strogatz). There are no external datasets.

Because the original code did not set random seeds (gap G3), the specific graph
instances are not recoverable. The statistical results (1000 realizations per
cell) are stable across runs; the planned re-run will add a deterministic seed
list so individual instances become reproducible.

Generated outputs live in `../results/`.
