"""Build a correlation network for every scenario preset and print a summary.

Usage:
    python scripts/network_summary.py

For each preset the network is built twice, with the naive Fisher test
(T samples) and with the effective-sample-size correction, both at a 5%
false-discovery rate. The gap between the two shows how much apparent
structure comes from autocorrelation alone.
"""

from __future__ import annotations

from pathlib import Path

from qnge.analysis import metrics, spectral
from qnge.config import load_scenario
from qnge.network.pipeline import NetworkConfig, analyse
from qnge.simulation.generate import generate

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    head = f"{'scenario':16s} {'edges naive':>11s} {'edges T_eff':>11s} {'components':>10s} {'modes>MP':>8s} {'phys recall':>11s}"
    print(head)
    print("-" * len(head))
    for cfg in sorted((ROOT / "configs" / "scenarios").glob("*.toml")):
        ds = generate(load_scenario(cfg))
        naive = analyse(ds.observed, NetworkConfig(significance="fisher"))
        corr = analyse(ds.observed, NetworkConfig(significance="fisher_teff"))
        s = metrics.summary(corr.graph)
        sp = spectral.spectrum(corr.corr, corr.n_steps_used)
        cmp = metrics.compare_with_physical(corr.graph, ds.layout.graph)
        print(f"{ds.scenario.name:16s} {naive.graph.number_of_edges():11d} {s['edges']:11d} "
              f"{s['components']:10d} {sp.n_signal:8d} {cmp['phys_recall']:11.2f}")


if __name__ == "__main__":
    main()
