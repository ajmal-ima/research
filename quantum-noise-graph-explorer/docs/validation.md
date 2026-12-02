# Phase 4: what the validation experiments show

Eight experiments, 200 seeded repeats per grid point, 23,400 trials in all (about 2,900 CPU seconds, 12 minutes on 4 cores). The pass marks were committed in `src/qnge/experiments/registry.py` before the run, and they have not been changed since. **55 of 63 pass marks were met and 8 were missed.** The generated tables and figures are in [`reports/phase4/REPORT.md`](../reports/phase4/REPORT.md). Reproduce them with:

```bash
python -m qnge.experiments.runner --profile full --repeats 200 --out reports/phase4
python -m qnge.experiments.report --dir reports/phase4
```

All numbers below are means over repeats. The 95% intervals are in `reports/phase4/summary/`.

## Results that met their pass marks

| Experiment | Finding |
| --- | --- |
| E1, independent noise | Std of r × sqrt(T) stayed between 0.985 and 1.004 for every N in {16, 36, 64} and T from 100 to 10,000. At 5% FDR, between 2.5% and 6.5% of runs showed any edge at all, consistent with the nominal rate. |
| E2, spatial noise | At T = 3000 and c = 0.5, the fitted correlation length was off by 6.8%, 3.1% and 2.8% on average for l = 0.5, 1 and 2. The error shrinks as T grows. |
| E3a, common-mode spike | Detection reached 50% at strength 0.062, against a BBP threshold of 0.055. Above the threshold, the mean top eigenvalue matched the BBP prediction to within 0.2%. |
| E5, regime change | The change was located within one window in 100% of runs for windows of 200, 500 and 1000 steps, with no false alarms on unchanged data. The change planted here is large (correlation length 0.5 to 3), so this is an easy case. |
| E6, temporal laws | For white, AR(1) and 1/f noise, the corrected tests kept the per-pair false-positive rate between 3.9% and 6.9%. The naive test ran at 53% to 77%. |
| E8, anomalies | The heavy-tailed qubit, the shared fluctuator and the hidden coupling were each found in all 200 runs. The amplitudes were generous, so this shows the method works when the signal is clear, not where it stops working. |

## Results that missed

**E3b, spatial edges under a common mode (3 misses).** The best F1 after correction was 0.69 to 0.70, against a mark of 0.8. Partial correlation was the best estimator, and it reached 0.83 with no common mode. But its ROC AUC stayed at 0.998 at every strength. It ranks true neighbours above everything else almost perfectly. The F1 loss comes from how the truth was defined: only pairs with planted correlation above 0.1 count as true, so the test is penalised for finding real but weaker correlations. That is a flaw in the pass mark, not only in the method. Removing the top mode is genuinely weak, with AUC 0.78 to 0.88. The leading principal component absorbs part of the smooth spatial field along with the common mode.

**E4, finding a disturbed region (4 misses).** No amplitude met both marks. At amplitude 2, precision was 0.79 and recall 0.19; at 4 they were 0.50 and 0.92; at 8 they were 0.27 and 1.00. Precision falls as the amplitude rises because the burst footprint is a smooth exponential. Qubits outside the planted region (loading below 30% of the peak) still pick up correlated bursts, and they join the detected component. Recall needs strong bursts because only about six bursts occur in each run. A sharper region definition, or a detector that weights by burst size, would be the next thing to try.

**E6, periodic noise with the T_eff test (1 miss).** The per-pair false-positive rate was 59%. Two sinusoids at the same frequency are coherent over a whole record: their sample correlation is cos(phase difference), which is not sampling noise, so no effective-sample-size correction can remove it. Phase surrogates handle it (3.8%). For random walks, only differencing works (5.1%). The T_eff test (22%) and surrogates (19%) both fail there, because the series are not stationary. The random-walk rows carried no pass mark.

## Observation layer (E7, no pass mark)

| Observation | Edge AUC, T = 3000 | Edge AUC, T = 10000 |
| --- | --- | --- |
| Latent signal | 0.995 | 1.000 |
| Additive noise, sigma_m = 1 | 0.956 | 0.993 |
| Additive noise, sigma_m = 2 | 0.778 | 0.914 |
| Binary events, kappa = 0.02 | 0.502 | 0.502 |
| Binary events, kappa = 0.5 | 0.581 | 0.678 |

With rare binary error events, the spatial structure is close to invisible at these record lengths. Additive measurement noise costs some recovery, and more data buys most of it back.

## A lesson about the scoring itself

F1 against a thresholded truth set misled us twice. In E2 and E7, F1 fell as T grew, and in E7 it even rose when measurement noise was added. Both effects have the same cause: more data, or less noise, lets the test find real correlations below the 0.1 cut, and the score counts them as false. ROC AUC, which scores the ranking over all thresholds, behaved as expected in every case. Later phases will report AUC alongside F1, and the pass marks will stay as they were committed, with this caveat attached.

## What this does and does not show

It shows that, on the project's own synthetic models, the pipeline controls false edges, recovers spatial scales and spectral thresholds accurately, and fails in specific, explainable ways. It does not show anything about real devices. The models, the planted structures and the amplitudes were all chosen here. Each experiment uses one or a few settings, not a full sweep of the parameter space.
