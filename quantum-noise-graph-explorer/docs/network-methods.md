# From noise signals to a correlation network

`qnge.network.pipeline.analyse(x, NetworkConfig(...))` runs every step below. Each choice is a field of `NetworkConfig`, so the dashboard, the experiments and the tests use the same code.

## 1. Preprocess (`network/preprocess.py`)

1. **Difference** (`diff_order`): use increments for non-stationary series. Correlating two independent random walks gives large spurious values (Granger and Newbold, 1974).
2. **Detrend** (`detrend_degree`, -1 = off): remove a least-squares polynomial in time.
3. **Standardise**: zero mean, unit variance. A constant series is refused.

## 2. Estimate association (`network/estimators.py`)

| Estimator | What it is | When to use it |
| --- | --- | --- |
| `pearson` | Sample correlation | Default |
| `spearman` | Pearson on ranks | Heavy tails, telegraph jumps |
| `ledoit_wolf` | Correlation from the Ledoit-Wolf shrinkage covariance | N not small next to T |
| `partial` | -Theta_ij / sqrt(Theta_ii Theta_jj) from a precision matrix (sample, Ledoit-Wolf or graphical lasso) | Separating direct association from association through a shared source |
| `remove_modes` | Correlation of residuals after projecting out the top k principal components | Simplest common-mode correction |

Mode removal is blunt: the top principal component also absorbs part of a smooth spatial field, so near-neighbour correlations come out lower than planted (see `tests/test_estimators.py`).

## 3. Test each edge (`network/nulls.py`)

- **Fisher test** with z = artanh(r) and standard error 1 / sqrt(T_eff - 3).
- **Effective sample size** (`fisher_teff`, default): Bartlett's approximation for two independent autocorrelated series,

      T_eff = T / (1 + 2 sum_{k=1}^{K} rho_i(k) rho_j(k)),   K = T / 10

  For two AR(1) series this approaches T (1 - phi_i phi_j) / (1 + phi_i phi_j); a test checks that.
- **Phase surrogates** (`surrogate`): each series keeps its power spectrum but gets random Fourier phases, so autocorrelation stays and cross-correlation goes. The chosen estimator is applied to every surrogate.
- **Multiple testing**: Benjamini-Hochberg false-discovery control over the N(N - 1) / 2 pairs.

For partial correlation the Fisher test subtracts the N - 2 conditioning variables from T_eff; for k removed modes it subtracts k. Ledoit-Wolf shrinkage pulls values toward zero, so its Fisher p-values are conservative.

## 4. Sparsify (`network/build.py`)

| Rule | Keeps |
| --- | --- |
| `significance` (default) | Edges discovered at false-discovery rate q |
| `threshold` | abs(r) > tau |
| `density` | The strongest fraction of all pairs |
| `mst` | Minimum spanning tree on d = sqrt(2 (1 - r)) (Mantegna, 1999) |

Edges carry `weight` = abs(r), signed `corr`, `sign`, and where available `pvalue`, `ci_low`, `ci_high`. Nodes carry variance, integrated autocorrelation time, kurtosis and spectral slope.

## 5. Analyse (`analysis/`)

- **Metrics**: degree, strength, weighted clustering (Onnela et al., 2005, via NetworkX), components, and a summary table.
- **Distance decay**: mean correlation against physical distance, and a fit of r = A exp(-d / l) that recovers the correlation length.
- **Physical comparison**: shared edges, correlation-only edges, physical-only edges, Jaccard overlap, recall of physical neighbours.
- **Spectrum**: eigenvalues against the Marchenko-Pastur interval, inverse participation ratios, and the split R = R_random + R_market + R_structured.
- **Communities**: NetworkX Louvain on the thresholded graph, and the correlation-matrix method of MacMahon and Garlaschelli (2015), which uses R_structured as the modularity matrix. The optimiser for the second is a Louvain-style heuristic written for a signed matrix, with random restarts: a good partition, not a guaranteed optimum.

## 6. Time-resolved networks (`network/rolling.py`)

Sliding windows of length w give a sequence of matrices. Change is tracked by the Frobenius distance between consecutive windows, the Jaccard overlap of thresholded edge sets, and the top eigenvalue. `null_frobenius` gives the level expected from sampling noise alone for independent white noise, so a real change can be told from flicker.

## What the preset scenarios already show

From `python scripts/network_summary.py` (single runs, 5% false-discovery rate):

| Scenario | Edges, naive test | Edges, T_eff test | Note |
| --- | --- | --- | --- |
| independent | 0 | 0 | Null case behaves |
| slow-drift | 96 | 0 | Drift alone produces a dense, entirely spurious network |
| power-law-ring | 163 | 36 | 1/f noise inflates the naive edge count about fourfold |
| common-mode | 630 | 630 | Every pair correlated; spatial structure hidden |
| spatial-binary | 0 | 0 | Binary error events at these rates hide a structure that is plain in the latent signal |

These are single illustrations, not results. Phase 4 repeats each experiment many times and reports intervals.

Two cautions: the Marchenko-Pastur bounds assume white noise, so the slow-drift preset shows five eigenvalues above the edge although its qubits are independent; and a correlation, however significant, does not show that one qubit's noise causes another's.
