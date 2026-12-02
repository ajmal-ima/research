# Phase 4 validation report

55 of 63 pass marks met; 8 missed. Pass marks were committed before the run (see git history of `src/qnge/experiments/registry.py`). Every value is a mean over repeats with a 95% interval in the summary tables.

## Pass marks

| Experiment | Check | Value | Target | Result |
| --- | --- | --- | --- | --- |
| E1 | std of r x sqrt(T), N=16, T=100 | 1.003 | within 10% of 1 | pass |
| E1 | std of r x sqrt(T), N=16, T=300 | 0.997 | within 10% of 1 | pass |
| E1 | std of r x sqrt(T), N=16, T=1000 | 0.998 | within 10% of 1 | pass |
| E1 | std of r x sqrt(T), N=16, T=3000 | 0.985 | within 10% of 1 | pass |
| E1 | std of r x sqrt(T), N=16, T=10000 | 0.993 | within 10% of 1 | pass |
| E1 | std of r x sqrt(T), N=36, T=100 | 1.002 | within 10% of 1 | pass |
| E1 | std of r x sqrt(T), N=36, T=300 | 1.004 | within 10% of 1 | pass |
| E1 | std of r x sqrt(T), N=36, T=1000 | 0.997 | within 10% of 1 | pass |
| E1 | std of r x sqrt(T), N=36, T=3000 | 0.999 | within 10% of 1 | pass |
| E1 | std of r x sqrt(T), N=36, T=10000 | 1.000 | within 10% of 1 | pass |
| E1 | std of r x sqrt(T), N=64, T=100 | 1.003 | within 10% of 1 | pass |
| E1 | std of r x sqrt(T), N=64, T=300 | 1.004 | within 10% of 1 | pass |
| E1 | std of r x sqrt(T), N=64, T=1000 | 0.998 | within 10% of 1 | pass |
| E1 | std of r x sqrt(T), N=64, T=3000 | 1.000 | within 10% of 1 | pass |
| E1 | std of r x sqrt(T), N=64, T=10000 | 1.001 | within 10% of 1 | pass |
| E1 | runs with any false edge at FDR 0.05, N=16, T=100 | 0.040 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E1 | runs with any false edge at FDR 0.05, N=16, T=300 | 0.035 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E1 | runs with any false edge at FDR 0.05, N=16, T=1000 | 0.065 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E1 | runs with any false edge at FDR 0.05, N=16, T=3000 | 0.030 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E1 | runs with any false edge at FDR 0.05, N=16, T=10000 | 0.055 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E1 | runs with any false edge at FDR 0.05, N=36, T=100 | 0.050 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E1 | runs with any false edge at FDR 0.05, N=36, T=300 | 0.055 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E1 | runs with any false edge at FDR 0.05, N=36, T=1000 | 0.040 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E1 | runs with any false edge at FDR 0.05, N=36, T=3000 | 0.035 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E1 | runs with any false edge at FDR 0.05, N=36, T=10000 | 0.050 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E1 | runs with any false edge at FDR 0.05, N=64, T=100 | 0.065 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E1 | runs with any false edge at FDR 0.05, N=64, T=300 | 0.050 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E1 | runs with any false edge at FDR 0.05, N=64, T=1000 | 0.050 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E1 | runs with any false edge at FDR 0.05, N=64, T=3000 | 0.025 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E1 | runs with any false edge at FDR 0.05, N=64, T=10000 | 0.030 | <= 0.05 (+0.031 Monte Carlo) | pass |
| E2 | mean abs. relative error of fitted length, c=0.5, T=3000, l=0.5 | 0.068 | < 0.15 | pass |
| E2 | mean abs. relative error of fitted length, c=0.5, T=3000, l=1 | 0.031 | < 0.15 | pass |
| E2 | mean abs. relative error of fitted length, c=0.5, T=3000, l=2 | 0.028 | < 0.15 | pass |
| E3 | strength where detection reaches 50% (theory s* = 0.055) | 0.062 | within one grid step (0.10) of s* | pass |
| E3 | max relative error of mean top eigenvalue vs BBP prediction (spike > 1.5x threshold) | 0.002 | < 0.05 | pass |
| E3 | best edge F1 after common-mode correction, strength=0.5 | 0.696 | >= 0.8 | miss |
| E3 | best edge F1 after common-mode correction, strength=1 | 0.688 | >= 0.8 | miss |
| E3 | best edge F1 after common-mode correction, strength=1.5 | 0.694 | >= 0.8 | miss |
| E4 | region precision, amplitude=2 | 0.791 | >= 0.8 | miss |
| E4 | region recall, amplitude=2 | 0.189 | >= 0.8 | miss |
| E4 | region precision, amplitude=4 | 0.497 | >= 0.8 | miss |
| E4 | region recall, amplitude=4 | 0.923 | >= 0.8 | pass |
| E4 | region precision, amplitude=8 | 0.273 | >= 0.8 | miss |
| E4 | region recall, amplitude=8 | 0.999 | >= 0.8 | pass |
| E5 | change located within one window, w=200 | 1.000 | >= 0.9 | pass |
| E5 | false-alarm rate on unchanged data, w=200 | 0.000 | <= 0.05 | pass |
| E5 | change located within one window, w=500 | 1.000 | >= 0.9 | pass |
| E5 | false-alarm rate on unchanged data, w=500 | 0.000 | <= 0.05 | pass |
| E5 | change located within one window, w=1000 | 1.000 | >= 0.9 | pass |
| E5 | false-alarm rate on unchanged data, w=1000 | 0.000 | <= 0.05 | pass |
| E6 | pairwise false-positive rate, white, fisher_teff | 0.049 | <= 0.075 | pass |
| E6 | pairwise false-positive rate, white, surrogate | 0.040 | <= 0.075 | pass |
| E6 | pairwise false-positive rate, ou_0.9, fisher_teff | 0.051 | <= 0.075 | pass |
| E6 | pairwise false-positive rate, ou_0.9, surrogate | 0.041 | <= 0.075 | pass |
| E6 | pairwise false-positive rate, ou_0.98, fisher_teff | 0.060 | <= 0.075 | pass |
| E6 | pairwise false-positive rate, ou_0.98, surrogate | 0.042 | <= 0.075 | pass |
| E6 | pairwise false-positive rate, power_law_1, fisher_teff | 0.069 | <= 0.075 | pass |
| E6 | pairwise false-positive rate, power_law_1, surrogate | 0.039 | <= 0.075 | pass |
| E6 | pairwise false-positive rate, periodic, fisher_teff | 0.587 | <= 0.075 | miss |
| E6 | pairwise false-positive rate, periodic, surrogate | 0.038 | <= 0.075 | pass |
| E8 | heavy-tailed qubit ranked first by kurtosis | 1.000 | >= 0.9 | pass |
| E8 | shared-fluctuator pair among the top 2 distance-adjusted residuals | 1.000 | >= 0.9 | pass |
| E8 | hidden-coupling pair among the top 2 distance-adjusted residuals | 1.000 | >= 0.9 | pass |

## Runtime

| Experiment | Trials | Mean seconds per trial | Total CPU seconds |
| --- | --- | --- | --- |
| E1 | 3000 | 0.197 | 591 |
| E2 | 7200 | 0.137 | 990 |
| E3a | 1600 | 0.044 | 71 |
| E3b | 2400 | 0.149 | 358 |
| E4 | 800 | 0.143 | 114 |
| E5 | 600 | 0.133 | 80 |
| E6 | 4800 | 0.015 | 74 |
| E7 | 2800 | 0.216 | 604 |
| E8 | 200 | 0.145 | 29 |

## Figures

![e1-independent](figures/e1-independent.png)

![e2-length](figures/e2-length.png)

![e3-common-mode](figures/e3-common-mode.png)

![e4-local](figures/e4-local.png)

![e6-temporal](figures/e6-temporal.png)

![e7-observation](figures/e7-observation.png)

## Reported values without a pass mark

| Experiment | Check | Value |
| --- | --- | --- |
| E3 | edge F1 with no correction (Pearson), strength=0.5 | 0.174 |
| E3 | edge F1 with no correction (Pearson), strength=1 | 0.174 |
| E3 | edge F1 with no correction (Pearson), strength=1.5 | 0.174 |
| E6 | pairwise false-positive rate, white, fisher_naive | 0.050 |
| E6 | pairwise false-positive rate, white, differenced_teff | 0.049 |
| E6 | pairwise false-positive rate, ou_0.9, fisher_naive | 0.526 |
| E6 | pairwise false-positive rate, ou_0.9, differenced_teff | 0.050 |
| E6 | pairwise false-positive rate, ou_0.98, fisher_naive | 0.773 |
| E6 | pairwise false-positive rate, ou_0.98, differenced_teff | 0.051 |
| E6 | pairwise false-positive rate, power_law_1, fisher_naive | 0.620 |
| E6 | pairwise false-positive rate, power_law_1, differenced_teff | 0.050 |
| E6 | pairwise false-positive rate, random_walk, fisher_naive | 0.927 |
| E6 | pairwise false-positive rate, random_walk, fisher_teff | 0.223 |
| E6 | pairwise false-positive rate, random_walk, surrogate | 0.194 |
| E6 | pairwise false-positive rate, random_walk, differenced_teff | 0.051 |
| E6 | pairwise false-positive rate, periodic, fisher_naive | 0.958 |
| E6 | pairwise false-positive rate, periodic, differenced_teff | 0.597 |
| E7 | edge F1, identity 0, T=3000 | 0.708 |
| E7 | edge F1, identity 0, T=10000 | 0.613 |
| E7 | edge F1, additive 0.5, T=3000 | 0.762 |
| E7 | edge F1, additive 0.5, T=10000 | 0.642 |
| E7 | edge F1, additive 1, T=3000 | 0.840 |
| E7 | edge F1, additive 1, T=10000 | 0.728 |
| E7 | edge F1, additive 2, T=3000 | 0.323 |
| E7 | edge F1, additive 2, T=10000 | 0.779 |
| E7 | edge F1, binary 0.02, T=3000 | 0.001 |
| E7 | edge F1, binary 0.02, T=10000 | 0.001 |
| E7 | edge F1, binary 0.1, T=3000 | 0.001 |
| E7 | edge F1, binary 0.1, T=10000 | 0.004 |
| E7 | edge F1, binary 0.5, T=3000 | 0.004 |
| E7 | edge F1, binary 0.5, T=10000 | 0.135 |

## E8 anomalies

- heavy tail top: 1.000 (95% CI 1.000 to 1.000)
- telegraph pair top2: 1.000 (95% CI 1.000 to 1.000)
- coupled pair top2: 1.000 (95% CI 1.000 to 1.000)
- telegraph pair is edge: 1.000 (95% CI 1.000 to 1.000)
- coupled pair is edge: 1.000 (95% CI 1.000 to 1.000)

Full per-grid-point tables are in `summary/`, and every trial is in `raw/` with its seed.
