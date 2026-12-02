# Quantum Noise Graph Explorer: summary

*An independent computational research project by Ajmal.* Numbers in brackets refer to [references.md](references.md).

## The question

Noise on neighbouring qubits is often correlated. Charge noise has been seen to correlate across hundreds of micrometres [1], particle impacts produce bursts that hit a whole chip [2, 3], and spin-qubit arrays show correlations that fade with distance [6, 7]. Correlated errors matter because error correction works best when errors are independent.

In finance and neuroscience, a standard way to study many co-varying signals is to build a correlation network: one node per signal, one edge per significant correlation [14–18]. This project asks a narrow question: **if you apply that toolbox to qubit noise, how well does it recover structure you know is there, and where does it fail?**

## How it works

1. **Simulate** noise for each qubit on a chain, ring, lattice or random graph. The signal is a sum of a spatial field that nearby qubits share, a common mode felt by all, localised bursts, and planted anomalies. Each part follows one of six time laws (white, slow drift, 1/f, random walk, periodic, telegraph). An observation layer can add measurement noise or reduce the signal to binary error events. Because the structure is planted, every answer can be checked.
2. **Build the network.** Estimate correlations (Pearson, Spearman, Ledoit-Wolf shrinkage [26], partial correlation with the graphical lasso [27], or with the top modes removed). Test every pair, with a correction for autocorrelation or with phase-randomised surrogates [29], and control the false-discovery rate [28].
3. **Analyse it.** Degree and clustering [21], communities [19, 20, 16], the eigenvalue spectrum against the Marchenko-Pastur range for pure noise [24, 15], correlation against physical distance, and change over time in rolling windows.
4. **Validate** with eight experiments, 200 seeded repeats each. The pass marks were committed before the run.

Two graphs are kept apart throughout. The **physical graph** is how the qubits are laid out. The **correlation graph** is estimated from noise. They can differ, and a correlation edge never shows that one qubit causes noise in another.

## What it found

55 of 63 pre-registered pass marks were met. Details are in [validation.md](validation.md).

**Works well**

- On independent noise, false edges stay at the nominal rate for every size tested (16 to 64 qubits, 100 to 10,000 steps).
- The correlation length of a spatial field is recovered to within about 3 to 7% at 3,000 steps.
- A common mode is detected close to the theoretical threshold [25]: 50% detection at strength 0.062 against a predicted 0.055, with the top eigenvalue matching theory to within 0.2%.
- A planted change in correlation length is located within one window every time. A heavy-tailed qubit, a shared fluctuator and a hidden coupling are each found in all runs. Both of these planted signals were strong, so these are easy cases.

**Fails, and why**

- **Slowly drifting noise fools the naive test.** Independent qubits with 1/f or AR(1) noise produced false edges in 53 to 77% of pairs. Correcting for autocorrelation brings this back to about 5%. Random walks need differencing.
- **Periodic noise is not fixed by that correction.** Two tones at the same frequency correlate within one record by chance of phase (59% false edges). Phase surrogates handle it (4%).
- **A common mode hides spatial structure.** Partial correlation ranks true neighbours almost perfectly (ROC AUC 0.998), but its F1 score stays near 0.7. That gap is partly a flaw in how "true" edges were defined, which the write-up states rather than changes. Removing the top mode is weaker (AUC 0.78 to 0.88).
- **Finding a disturbed region** trades precision against recall. No burst amplitude met both marks.
- **Binary error events** hide almost all spatial structure at these record lengths (AUC about 0.5 to 0.68).

One lesson about scoring: F1 against a thresholded truth set misled twice, because more data reveals real but weak correlations that the score counts as wrong. ROC AUC behaved as expected throughout.

## Closest existing work

Harper and Flammia learned a graphical model of correlated noise on a real 39-qubit processor [11], and error-correction experiments analyse pairwise correlations of detection events [13]. Both start from quantum measurements on real hardware. This project is purely classical and statistical, works on synthetic signals, and is not a substitute for either. Measurements of correlation against distance in spin qubits [6, 7] are the closest real counterpart to the distance-decay curves here.

## Limits

- Classical, phenomenological noise. No quantum dynamics are simulated, and parameters are not fitted to any device, so nothing here is a statement about real hardware.
- Real labs rarely see a clean per-qubit noise trace. The observation layer narrows that gap but does not close it.
- Validation is circular by design: recovering planted structure shows the methods work under the project's own assumptions.
- No novelty is claimed. The methods are standard; the contribution is an open, tested bench that shows where they work and where they fail on qubit-like noise.

## Try it

- Interactive dashboard: [qngres.streamlit.app](https://qngres.streamlit.app/) (details in [dashboard.md](dashboard.md)), or run `streamlit run dashboard/app.py`.
- Code, tests and every result: this folder. `pytest` runs 166 tests in about 15 seconds.
