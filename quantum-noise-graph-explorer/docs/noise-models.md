# Noise models and assumptions

All quantities are dimensionless; time is counted in sample steps. The models are phenomenological. They reproduce qualitative features reported for real devices, not calibrated device behaviour.

## Signal

For N qubits at positions r_i and steps t = 0, ..., T-1:

    xi_i(t) = eta_i(t) + a_i g(t) + b_i h(t) + u_i(t)

The default physical reading of xi_i is a fluctuation of the qubit frequency (a dephasing proxy). Nothing in the code depends on that reading.

## A, B: spatial field

eta(t) is drawn as eta(t) = S z(t), with S S^T = Sigma and z(t) independent unit-variance channels.

    Sigma = sigma^2 [(1 - c) I + c K]

- c = 0 gives independent noise (model A); c in (0, 1] shares a fraction c of each qubit's variance with its neighbours (model B).
- **Exponential kernel** K_ij = exp(-|r_i - r_j| / l). Positive definite for Euclidean distances, so it is valid for chain, lattice, ring (chord distance) and the random layout's plotting positions.
- **Diffusion kernel** K = exp(-beta L), L the graph Laplacian, rescaled to unit diagonal. Valid for any graph. Use it when correlation should follow wiring rather than geometry. The obvious alternative, exp(-d_graph / l) with shortest-path distance, is not always positive semidefinite (a test shows a failing case on K_{4,4}).
- Every covariance passes an eigenvalue check; an invalid one raises an error and is never clipped silently.
- S comes from the symmetric eigendecomposition, which also works when Sigma is singular.

For linear Gaussian time laws (white, AR(1), 1/f, random-walk increments) eta keeps the time law of z. For periodic and telegraph laws a mixture of channels no longer has that law.

## C: common mode

    a_i g(t),   a_i = strength       (uniform)
                a_i = strength exp(-|r_i - r_c| / decay)   (radial)

Adds strength^2 a a^T to the covariance: a rank-one term that correlates every pair. This is the main confound for correlation networks.

## D: time laws

| Law | Definition | Normalisation |
| --- | --- | --- |
| white | i.i.d. N(0, 1) | unit variance |
| random_walk | cumulative sum of N(0, 1) | unit increment variance (no stationary variance) |
| ou | x_t = phi x_{t-1} + sqrt(1 - phi^2) eps_t, stationary start | unit variance |
| power_law | Gaussian, S(f) proportional to f^-alpha, zero mean term removed | unit expected variance (exact formula, not per-sample rescaling) |
| periodic | sqrt(2) sin(2 pi f t + phase), phase uniform per channel | unit variance |
| telegraph | symmetric +1/-1 Markov chain, flip probability p per step | unit variance |

Two cautions built into the tests:

- Two independent random walks, or two independent slowly drifting AR(1) series, show sample correlations far larger than 1/sqrt(T). Later phases must use increments, an effective sample size, or surrogate-data nulls.
- Periodic channels with the same frequency have zero ensemble covariance, yet within one realisation they correlate as cos(phase_i - phase_j).

## E: localised disturbance

    b_i = amplitude exp(-|r_i - r_0| / footprint),   r_0 = position of the centre qubit
    h(t) = sum_k Theta(t - t_k) exp(-(t - t_k) / tau)

Burst times are a fixed list plus optional Poisson events. The planted region is the set of qubits with b_i / amplitude >= region_cut. Bursts are transient, so they are reported separately and not folded into the ground-truth covariance.

## F: anomalies

| Kind | Effect | Covariance added |
| --- | --- | --- |
| heavy_tail | amplitude x unit-variance Student-t(df) noise on chosen qubits | amplitude^2 on their diagonal |
| telegraph | amplitude x telegraph signal, one each or one shared | diagonal, or a block if shared |
| hidden_coupling | chosen qubits share an extra white source | amplitude^2 on their block |
| regime_change | spatial field switches to a second SpatialSpec at change_time | ground truth has a before and after covariance |

## Observation layer

| Kind | Output |
| --- | --- |
| identity | y = xi |
| additive | y = xi + sigma_m eps |
| binary | y ~ Bernoulli(clip(p0 + kappa xi^2, 0, 1)) |

The binary layer is a stand-in for per-shot error events. It is not derived from a physical error model.

## Ground truth

`Dataset.truth.covariance` is the lag-0 covariance of the stationary parts (spatial + common + additive anomalies). For random-walk laws it refers to increments; for periodic laws it is the ensemble covariance. The localised disturbance is described by its loadings, profile, burst times and region mask.

## Reproducibility

A scenario's master seed feeds named streams (`topology`, `spatial`, `common`, `local`, `anomaly-k`, `regime_after`, `observation`). Each stream depends only on the seed and its name, so changing one component never changes the numbers drawn for another. `Scenario.config_hash` names saved datasets.
