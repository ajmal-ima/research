"""Turn runner output into figures and a Markdown report.

    python -m qnge.experiments.report --dir reports/phase4

Reads summary/*.csv and criteria.csv; writes figures/*.png and REPORT.md.
Error bars are 95% normal-approximation intervals of the mean over repeats.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qnge.experiments.registry import E3_N, E3_T, EXPERIMENTS, bbp_threshold_strength  # noqa: E402

# Categorical slots in fixed order (reference palette, light mode).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9.5,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
        "lines.linewidth": 2.0, "lines.markersize": 5,
    })


def _err(ax, x, df, col, color, label, marker="o"):
    m = df[f"{col}_mean"].to_numpy()
    lo, hi = df[f"{col}_ci_low"].to_numpy(), df[f"{col}_ci_high"].to_numpy()
    ax.errorbar(x, m, yerr=[m - lo, hi - m], color=color, marker=marker, capsize=2.5,
                elinewidth=1.0, label=label)


def _save(fig, path: Path, legend_ax=None, ncol: int = 4) -> None:
    """Save; with legend_ax, one shared legend goes in a row under the panels."""
    if legend_ax is not None:
        h, l = legend_ax.get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, fontsize=8.5)
        fig.tight_layout(rect=(0, 0.09, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_e1(s: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    for i, (n, g) in enumerate(s.groupby("n")):
        g = g.sort_values("t")
        _err(axes[0], g["t"], g, "sd_r_sqrt_t", SERIES[i], f"N = {n}")
        _err(axes[1], g["t"], g, "any_false_edge", SERIES[i], f"N = {n}")
    axes[0].axhline(1.0, color=MUTED, lw=1, ls="--")
    axes[0].set(xscale="log", xlabel="time steps T", ylabel="std of r  x  sqrt(T)",
                title="Sample correlations shrink as 1/sqrt(T)")
    axes[1].axhline(0.05, color=MUTED, lw=1, ls="--")
    axes[1].set(xscale="log", xlabel="time steps T", ylabel="share of runs with any edge",
                title="False networks stay at the 5% rate")
    _save(fig, out / "e1-independent.png", legend_ax=axes[0], ncol=3)


def fig_e2(s: pd.DataFrame, out: Path) -> None:
    sub = s[s.c == 0.5]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for i, (l, g) in enumerate(sub.groupby("length")):
        g = g.sort_values("t")
        _err(ax, g["t"], g, "length_rel_err", SERIES[i], f"l = {l}")
    ax.axhline(0, color=MUTED, lw=1, ls="--")
    ax.set(xscale="log", xlabel="time steps T", ylabel="relative error of fitted length",
           title="Correlation length, c = 0.5")
    ax.legend()
    _save(fig, out / "e2-length.png")


def fig_e3(s3a: pd.DataFrame, s3b: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    g = s3a.sort_values("strength")
    _err(axes[0], g["strength"], g, "detected", SERIES[0], "observed")
    s_star = bbp_threshold_strength(E3_N, E3_T)
    axes[0].axvline(s_star, color=MUTED, lw=1, ls="--")
    axes[0].text(s_star * 1.1, 0.08, "BBP threshold", color=MUTED, fontsize=8.5)
    axes[0].set(xlabel="common-mode strength", ylabel="share of runs with a spike",
                title="Spike detection")
    methods = ["pearson", "remove_modes", "partial"]
    names = {"pearson": "Pearson (no correction)", "remove_modes": "top mode removed", "partial": "partial correlation"}
    for i, m in enumerate(methods):
        gg = s3b[s3b.method == m].sort_values("strength")
        _err(axes[1], gg["strength"], gg, "edge_f1", SERIES[i], names[m])
        _err(axes[2], gg["strength"], gg, "edge_auc", SERIES[i], names[m])
    axes[1].axhline(0.8, color=MUTED, lw=1, ls="--")
    axes[1].set(xlabel="common-mode strength", ylabel="edge F1 (pass mark 0.8)", ylim=(0, 1.05),
                title="Edge F1 vs neighbour set")
    axes[2].set(xlabel="common-mode strength", ylabel="ROC AUC over all thresholds", ylim=(0.5, 1.02),
                title="Ranking of true edges")
    _save(fig, out / "e3-common-mode.png", legend_ax=axes[1], ncol=3)


def fig_e4(s: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    g = s.sort_values("amplitude")
    _err(ax, g["amplitude"], g, "region_precision", SERIES[0], "precision")
    _err(ax, g["amplitude"], g, "region_recall", SERIES[1], "recall")
    ax.axhline(0.8, color=MUTED, lw=1, ls="--")
    ax.set(xscale="log", xlabel="burst amplitude", ylabel="score", ylim=(0, 1.05),
           title="Finding the disturbed region")
    ax.minorticks_off()
    ax.set_xticks(g["amplitude"], [f"{a:g}" for a in g["amplitude"]])
    ax.legend()
    _save(fig, out / "e4-local.png")


def fig_e6(s: pd.DataFrame, out: Path) -> None:
    laws = list(dict.fromkeys(s["law"]))
    tests = ["fisher_naive", "fisher_teff", "surrogate", "differenced_teff"]
    names = {"fisher_naive": "naive Fisher", "fisher_teff": "Fisher with T_eff",
             "surrogate": "phase surrogates", "differenced_teff": "differenced + T_eff"}
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    x = np.arange(len(laws))
    for i, t in enumerate(tests):
        g = s[s.test == t].set_index("law").loc[laws]
        m = np.clip(g["pairwise_fpr_mean"].to_numpy(), 1e-3, None)
        lo = np.clip(g["pairwise_fpr_ci_low"].to_numpy(), 1e-3, None)
        hi = g["pairwise_fpr_ci_high"].to_numpy()
        ax.errorbar(x + (i - 1.5) * 0.16, m, yerr=[m - lo, hi - m], fmt="o", color=SERIES[i],
                    markersize=6, elinewidth=1.0, capsize=2, label=names[t])
    ax.axhline(0.05, color=TEXT, lw=1, ls="--")
    ax.text(len(laws) - 0.5, 0.056, "nominal 5%", color=TEXT, fontsize=8, ha="right", va="bottom")
    ax.set_xticks(x, [l.replace("_", " ") for l in laws])
    ax.set(ylabel="false-positive rate per pair", yscale="log", ylim=(1e-3, 1.5),
           title="Independent qubits: how often a pair looks correlated")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _save(fig, out / "e6-temporal.png")


def fig_e7(s: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=False)
    s = s.copy()
    s["label"] = [("latent" if o == "identity" else f"{o} {lv:g}") for o, lv in zip(s.obs, s.level)]
    labels = list(dict.fromkeys(s["label"]))
    x = np.arange(len(labels))
    for k, (col, ylab, title, ylim) in enumerate([
        ("edge_auc", "ROC AUC over all thresholds", "Ranking of true edges", (0.4, 1.02)),
        ("edge_f1", "edge F1 vs edges with |rho| > 0.1", "Edge F1 at FDR 5%", (0, 1.05)),
    ]):
        ax = axes[k]
        for i, (t, g) in enumerate(s.groupby("t")):
            g = g.set_index("label").loc[labels]
            m = g[f"{col}_mean"].to_numpy()
            lo, hi = g[f"{col}_ci_low"].to_numpy(), g[f"{col}_ci_high"].to_numpy()
            ax.errorbar(x + (i - 0.5) * 0.2, m, yerr=[m - lo, hi - m], fmt="o", color=SERIES[i],
                        markersize=6, elinewidth=1.0, capsize=2, label=f"T = {int(t)}")
        ax.set_xticks(x, labels, rotation=30, ha="right")
        ax.set(ylabel=ylab, ylim=ylim, title=title)
    axes[0].axhline(0.5, color=MUTED, lw=1, ls="--")
    axes[0].text(len(labels) - 0.6, 0.51, "chance", color=MUTED, fontsize=8, ha="right", va="bottom")
    axes[1].legend()
    _save(fig, out / "e7-observation.png")


def _fmt(v) -> str:
    if isinstance(v, float):
        if np.isnan(v):
            return "n/a"
        return f"{v:.3f}" if abs(v) < 100 else f"{v:.0f}"
    return str(v)


def write_report(d: Path) -> None:
    summ = {k: pd.read_csv(d / "summary" / f"{k}.csv") for k in EXPERIMENTS if (d / "summary" / f"{k}.csv").exists()}
    raw_rt = {k: pd.read_csv(d / "raw" / f"{k}.csv")["runtime_s"] for k in summ}
    crit = pd.read_csv(d / "criteria.csv")
    figs = d / "figures"
    figs.mkdir(exist_ok=True)
    _style()
    fig_e1(summ["E1"], figs)
    fig_e2(summ["E2"], figs)
    fig_e3(summ["E3a"], summ["E3b"], figs)
    fig_e4(summ["E4"], figs)
    fig_e6(summ["E6"], figs)
    fig_e7(summ["E7"], figs)

    marks = crit[crit.passed.notna()]
    n_pass = int((marks.passed == True).sum())  # noqa: E712
    n_fail = int((marks.passed == False).sum())  # noqa: E712
    lines = ["# Phase 4 validation report", "",
             f"{n_pass} of {n_pass + n_fail} pass marks met; {n_fail} missed. "
             "Pass marks were committed before the run (see git history of "
             "`src/qnge/experiments/registry.py`). Every value is a mean over repeats with a "
             "95% interval in the summary tables.", "",
             "## Pass marks", "", "| Experiment | Check | Value | Target | Result |", "| --- | --- | --- | --- | --- |"]
    for _, c in marks.iterrows():
        lines.append(f"| {c.experiment} | {c.description} | {c.value:.3f} | {c.target} | {'pass' if c.passed else 'miss'} |")
    lines += ["", "## Runtime", "", "| Experiment | Trials | Mean seconds per trial | Total CPU seconds |", "| --- | --- | --- | --- |"]
    for k, rt in raw_rt.items():
        lines.append(f"| {k} | {len(rt)} | {rt.mean():.3f} | {rt.sum():.0f} |")
    lines += ["", "## Figures", ""]
    for f in sorted(figs.glob("*.png")):
        lines.append(f"![{f.stem}](figures/{f.name})")
        lines.append("")
    lines += ["## Reported values without a pass mark", "", "| Experiment | Check | Value |", "| --- | --- | --- |"]
    for _, c in crit[crit.passed.isna()].iterrows():
        lines.append(f"| {c.experiment} | {c.description} | {c.value:.3f} |")
    lines += ["", "## E8 anomalies", ""]
    e8 = summ["E8"].iloc[0]
    for col in ["heavy_tail_top", "telegraph_pair_top2", "coupled_pair_top2", "telegraph_pair_is_edge", "coupled_pair_is_edge"]:
        lines.append(f"- {col.replace('_', ' ')}: {e8[f'{col}_mean']:.3f} "
                     f"(95% CI {e8[f'{col}_ci_low']:.3f} to {e8[f'{col}_ci_high']:.3f})")
    lines += ["", "Full per-grid-point tables are in `summary/`, and every trial is in `raw/` with its seed.", ""]
    (d / "REPORT.md").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("reports/phase4"))
    write_report(ap.parse_args().dir)


if __name__ == "__main__":
    main()
