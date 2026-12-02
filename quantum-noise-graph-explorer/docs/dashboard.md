# The dashboard

Live at **[qngres.streamlit.app](https://qngres.streamlit.app/)** (Streamlit Community Cloud). To run it locally:

```bash
pip install -e ".[dashboard]"
streamlit run dashboard/app.py
```

![Network tab](img/dashboard-network.png)

## Layout

The **sidebar** has two groups. *Noise* picks one of the nine preset scenarios. Under *Adjust the noise* you can change the seed, the record length, the shared spatial fraction c, the correlation length, the time law, the common-mode strength and the observation layer. Switching preset restores that preset's own values. *Network* picks the preprocessing, the estimator, the significance test and the rule for keeping edges.

The **tiles** across the top give the qubit count, record length, mean noise variance, mean |r| over all pairs, edge count, connected components and the number of eigenvalues above the Marchenko-Pastur edge.

| Tab | Shows |
| --- | --- |
| Network | Qubits at their physical positions, coloured by variance, autocorrelation time, kurtosis, degree or community. Edge width follows abs(r); blue is positive and red negative. Physical links are dotted grey. Hover a node or an edge midpoint for its statistics, p-value and confidence interval. Planted anomalies and disturbed regions get a dark outline. A table of all kept edges can be downloaded as CSV. |
| Correlation matrix | The estimated matrix next to the planted one on the same diverging scale, ordered by index or by community, with the edge ROC AUC. |
| Over time | Selected qubit signals, and rolling-window change, top eigenvalue and edge overlap, with the sampling-noise level and any planted change marked. |
| Statistics | The distribution of correlations against what independent noise would give, the eigenvalue spectrum against Marchenko-Pastur, variance per qubit, correlation against distance with the fitted length, community summary, and plain cautions for the current settings. |
| Compare | A second preset analysed with the same network settings, side by side. |
| Method | A short explanation of the pipeline, its limits, and the current settings as JSON. |

![Statistics tab](img/dashboard-statistics.png)

## Design choices

- **Drawing dense graphs.** Past about 3N straight edges a drawing turns into a solid mesh, so by default the Network tab draws only the strongest 3N kept edges and says so under the figure. The slider shows more. Statistics always use every kept edge.
- **Colour.** Magnitudes use one blue hue from light to dark. Signed correlation uses red and blue around a neutral grey. The heatmaps can stretch their scale to the data, but both matrices always share one scale.
- **Caching.** Simulation and analysis are cached by the exact scenario and settings, so moving between tabs does not recompute.
- **Separation.** `qnge.explore` and `qnge.plots` hold all computation and figures and do not import Streamlit. `dashboard/app.py` only lays them out. The tests cover both, plus headless runs of the app with Streamlit's testing API.

## Deployment

The app is meant for Streamlit Community Cloud with `quantum-noise-graph-explorer/dashboard/app.py` as the entry point and `dashboard/requirements.txt` for packages. If the `qnge` package is not installed, the app adds `src/` to the import path itself. It is deployed at https://qngres.streamlit.app/ and linked from the project page.

## Limits

Everything shown is simulated. A preset with a large N, a long record and the surrogate test takes a few seconds per change; the other settings respond in well under a second on a laptop.
