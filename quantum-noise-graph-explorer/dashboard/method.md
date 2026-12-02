### What this dashboard does

1. **Simulate.** A noise signal is generated for every qubit on a chain, ring, lattice or random graph. It is the sum of up to four parts: a spatial field that nearby qubits share, a common mode felt by every qubit, bursts that hit one region, and planted anomalies. Each part has a chosen time law (white, slow drift, 1/f, random walk, periodic or telegraph). An optional observation layer adds measurement noise or turns the signal into binary error events.
2. **Estimate.** The correlation between every pair of qubits is computed with the chosen estimator.
3. **Test.** Each pair gets a p-value. The default test corrects for autocorrelation with an effective sample size. Phase-randomised surrogates are a slower alternative. Benjamini-Hochberg control keeps the expected share of false edges at q.
4. **Build and analyse the network.** Kept pairs become edges. The dashboard then shows degree and clustering, the eigenvalue spectrum against the Marchenko-Pastur range expected for independent white noise, communities, correlation against physical distance, and change over time in rolling windows.

### How to read it

- **Two graphs, two meanings.** The physical graph (dotted grey) is the chip layout. The correlation graph (coloured) is estimated from noise. Shared edges are where they agree.
- **Correlation is not causation.** An edge means two noise signals move together. A common source, a slow drift or a shared periodic tone can all produce one.
- **Every number has sampling error.** Change the random seed to see how much a result moves between runs of the same model.

### Limits

The noise models are phenomenological. They mimic qualitative features reported for real devices, but they are not calibrated to any device, and nothing here is a measurement. The validation results (55 of 63 pre-registered pass marks met, with the misses explained) are in the project's `docs/validation.md`.

### Methods used

Pearson and Spearman correlation; Ledoit-Wolf shrinkage; partial correlation and the graphical lasso; Fisher's z test with Bartlett's effective sample size; phase-randomised surrogates; Benjamini-Hochberg false-discovery control; the Mantegna minimum spanning tree (1999); Onnela weighted clustering (2005); Marchenko-Pastur bounds; the correlation-matrix community method of MacMahon and Garlaschelli (2015). See `docs/network-methods.md` for details.

*An independent computational research project by Ajmal. Source code: [github.com/ajmal-ima/research](https://github.com/ajmal-ima/research/tree/main/quantum-noise-graph-explorer).*
