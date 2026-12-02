# Quantum Noise Graph Explorer

*Exploring correlated noise in quantum systems through classical network science.*

An independent computational research project by **Ajmal** ([ajmal.science](https://ajmal.science)). It is a personal portfolio project, not a company, commercial or institutional one.

The code lives in this folder of the `research` repository; the rest of that repository is the research.ajmal.science site.

## What this is

The project simulates noise on a set of qubits with a known, planted correlation structure. It then asks how well standard correlation-network methods recover that structure, and where they fail.

- **Nodes** are qubits. **Edges** are statistical correlations between the noise two qubits experience.
- The physical connectivity graph (how qubits are wired) and the noise-correlation graph (how their noise co-varies) are kept separate. They can differ, and the differences are part of what the project studies.

## What this is not

- It is a **classical, phenomenological** study. No quantum dynamics are simulated and no hardware is used.
- The noise models are generic stochastic processes chosen to mimic qualitative features reported for real devices. They are **not calibrated** to any device, so results describe the methods, not any particular hardware.
- It makes **no claim of quantum advantage** and **no claim of novelty**. Correlation networks are standard tools in finance and neuroscience, and correlated qubit noise is an active experimental field.
- A correlation between two qubits does not mean one causes noise in the other.

## Status

| Phase | Content | State |
| --- | --- | --- |
| 1 | Scientific formulation, models, validation design | Done |
| 2 | Noise simulation, reproducible datasets, tests | Done |
| 3 | Correlation matrices and network construction | Done |
| 4 | Validation experiments | Done: 55 of 63 pass marks met, see [docs/validation.md](docs/validation.md) |
| 5 | Streamlit dashboard | **This version**, see [docs/dashboard.md](docs/dashboard.md) |
| 6 | Write-up and project page | Not started |

## Noise model

For qubit *i* at time step *t*:

```
xi_i(t) = eta_i(t)      spatial field: independent (c = 0) or correlated with
                        covariance sigma^2 [(1 - c) I + c K]
        + a_i g(t)      common mode: one shared source
        + b_i h(t)      localised bursts around a chosen qubit
        + u_i(t)        planted anomalies: heavy tails, telegraph fluctuators,
                        hidden couplings; or a regime change at a set time
```

Each driving process follows one time law: white, random walk, slow drift (AR(1)), 1/f^alpha, periodic, or telegraph. An observation layer then returns the latent signal directly, with added measurement noise, or as binary error events. See [docs/noise-models.md](docs/noise-models.md) for equations and assumptions, and [docs/network-methods.md](docs/network-methods.md) for how networks are built from the signals.

## Quick start

```bash
cd quantum-noise-graph-explorer        # this folder, inside the research repo
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,dashboard]"
pytest                                  # 166 tests, about 15 seconds
streamlit run dashboard/app.py          # the interactive dashboard
python scripts/make_datasets.py         # writes results/datasets/*.npz
python scripts/network_summary.py       # one network per preset
python -m qnge.experiments.runner --repeats 200   # validation, about 12 min on 4 cores
python -m qnge.experiments.report                 # figures and reports/phase4/REPORT.md
```

```python
from qnge import generate
from qnge.config import load_scenario

ds = generate(load_scenario("configs/scenarios/b-spatial.toml"))
ds.latent            # (n_qubits, n_steps) latent noise
ds.observed          # what the observation layer returns
ds.truth.correlation # planted correlation matrix, for scoring
ds.layout.graph      # physical connectivity (NetworkX)

from qnge.network.pipeline import NetworkConfig, analyse
res = analyse(ds.observed, NetworkConfig(significance="fisher_teff", rule="significance", q=0.05))
res.corr             # estimated correlation matrix
res.graph            # noise-correlation graph (NetworkX), edges carry r, p-value, CI
```

Every scenario is plain data with a seed. The same scenario always gives the same arrays, and each random component draws from its own named stream, so switching one component on or off does not change the others.

## Layout

```
src/qnge/
  config.py            scenario dataclasses, TOML loading, config hash
  rng.py               named random streams from one master seed
  topology.py          chain, lattice, ring, random graph
  observation.py       identity, additive noise, binary error events
  simulation/
    kernels.py         exponential and diffusion kernels, PSD checks
    temporal.py        the six time laws
    sources.py         spatial, common-mode, local and anomaly sources
    generate.py        Scenario -> Dataset with ground truth
  network/
    preprocess.py      differencing, detrending, standardising
    estimators.py      Pearson, Spearman, Ledoit-Wolf, partial, mode removal
    nulls.py           Fisher test with effective sample size, surrogates, FDR
    build.py           sparsification rules, graph building, node statistics
    rolling.py         sliding-window networks and change statistics
    pipeline.py        NetworkConfig -> NetworkResult in one call
  analysis/
    metrics.py         degree, strength, clustering, distance decay, comparison
    spectral.py        eigenvalues against Marchenko-Pastur, filtered matrices
    communities.py     Louvain, and the correlation-matrix null model
    recovery.py        precision, recall, F1, ROC AUC, ARI against the truth
  experiments/
    registry.py        E1-E8 with their pass marks
    runner.py          seeded, parallel grid x repeats
    report.py          figures and the Markdown report
  explore.py           compute layer behind the dashboard (no Streamlit import)
  plots/               Plotly figure builders: network, heatmap, time series, statistics
dashboard/             Streamlit app and its method notes
configs/scenarios/     one TOML preset per model (A to F, plus observation)
scripts/               dataset generation, network summary
reports/phase4/        validation results: raw trials, summaries, figures, report
tests/                 unit and statistical tests
docs/                  model notes, network methods, assumptions
```

## References

The full verified reading list is kept in the project's Phase 1 proposal and will move into `docs/` with Phase 6. Key starting points:

- C. D. Wilen et al., Correlated charge noise and relaxation errors in superconducting qubits, *Nature* 594 (2021). [arXiv:2012.06029](https://arxiv.org/abs/2012.06029)
- U. von Lüpke et al., Two-qubit spectroscopy of spatiotemporally correlated quantum noise in superconducting qubits, *PRX Quantum* 1, 010305 (2020). [arXiv:1912.04982](https://arxiv.org/abs/1912.04982)
- R. Harper, S. T. Flammia, Learning correlated noise in a 39-qubit quantum processor, *PRX Quantum* 4, 040311 (2023). [arXiv:2303.00780](https://arxiv.org/abs/2303.00780)
- L. Laloux, P. Cizeau, J.-P. Bouchaud, M. Potters, Noise dressing of financial correlation matrices, *Phys. Rev. Lett.* 83, 1467 (1999). [arXiv:cond-mat/9810255](https://arxiv.org/abs/cond-mat/9810255)
- M. MacMahon, D. Garlaschelli, Community detection for correlation matrices, *Phys. Rev. X* 5, 021006 (2015). [arXiv:1311.1924](https://arxiv.org/abs/1311.1924)
