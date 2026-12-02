"""Run validation experiments: grid x repeats -> tidy tables.

Seeds are derived from (experiment key, grid point, repeat), so any single
trial can be re-run on its own and gives the same numbers.

    python -m qnge.experiments.runner --profile full --repeats 200 --out reports/phase4
"""

from __future__ import annotations

import argparse
import math
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from qnge.experiments.registry import EXPERIMENTS


def trial_seed(key: str, point: int, rep: int) -> int:
    return (zlib.crc32(key.encode()) % 1000) * 1_000_000 + point * 1000 + rep


def _run_one(args: tuple[str, int, dict, int]) -> dict:
    key, point, params, rep = args
    seed = trial_seed(key, point, rep)
    t0 = time.perf_counter()
    out = EXPERIMENTS[key].trial(params, seed)
    return {"experiment": key, "point": point, "repeat": rep, "seed": seed, **params, **out,
            "runtime_s": time.perf_counter() - t0}


def run(keys: list[str], profile: str, repeats: int, workers: int | None = None) -> dict[str, pd.DataFrame]:
    tasks = []
    for key in keys:
        for i, params in enumerate(EXPERIMENTS[key].grid(profile)):
            tasks += [(key, i, params, r) for r in range(repeats)]
    workers = workers or os.cpu_count() or 1
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_run_one, tasks, chunksize=4))
    else:
        rows = [_run_one(t) for t in tasks]
    df = pd.DataFrame(rows)
    return {k: df[df.experiment == k].dropna(axis=1, how="all").reset_index(drop=True) for k in keys}


def summarise(raw: pd.DataFrame, key: str) -> pd.DataFrame:
    """Mean, standard deviation and a normal-approximation 95% interval of
    each metric over repeats, per grid point."""
    params = list(EXPERIMENTS[key].grid("full")[0].keys())
    skip = {"experiment", "point", "repeat", "seed", *params}
    metric_cols = [c for c in raw.columns if c not in skip and pd.api.types.is_numeric_dtype(raw[c])]
    rows = []
    for vals, g in raw.groupby(params, sort=False):
        vals = vals if isinstance(vals, tuple) else (vals,)
        row = dict(zip(params, vals))
        row["repeats"] = len(g)
        for c in metric_cols:
            x = g[c].to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            m = x.mean() if x.size else float("nan")
            sd = x.std(ddof=1) if x.size > 1 else float("nan")
            half = 1.96 * sd / math.sqrt(x.size) if x.size > 1 else float("nan")
            row[f"{c}_mean"], row[f"{c}_sd"] = m, sd
            row[f"{c}_ci_low"], row[f"{c}_ci_high"] = m - half, m + half
        rows.append(row)
    return pd.DataFrame(rows)


def recompute_criteria(out: Path, keys: list[str]) -> pd.DataFrame:
    """Re-evaluate the fixed pass marks on saved summaries (no new trials)."""
    rows = []
    for key in keys:
        summ = pd.read_csv(out / "summary" / f"{key}.csv")
        rows += [asdict(c) for c in EXPERIMENTS[key].criteria(summ)]
    df = pd.DataFrame(rows)
    df.to_csv(out / "criteria.csv", index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["quick", "full"], default="full")
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--only", nargs="*", default=list(EXPERIMENTS))
    ap.add_argument("--out", type=Path, default=Path("reports/phase4"))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--criteria-only", action="store_true", help="re-evaluate pass marks on saved summaries")
    args = ap.parse_args()
    if args.criteria_only:
        recompute_criteria(args.out, args.only)
        return

    (args.out / "raw").mkdir(parents=True, exist_ok=True)
    (args.out / "summary").mkdir(parents=True, exist_ok=True)
    crit_rows = []
    for key in args.only:
        t0 = time.perf_counter()
        raw = run([key], args.profile, args.repeats, args.workers)[key]
        summ = summarise(raw, key)
        raw.to_csv(args.out / "raw" / f"{key}.csv", index=False)
        summ.to_csv(args.out / "summary" / f"{key}.csv", index=False)
        crits = EXPERIMENTS[key].criteria(summ)
        crit_rows += [asdict(c) for c in crits]
        npass = sum(c.passed is True for c in crits)
        nfail = sum(c.passed is False for c in crits)
        print(f"{key:4s} {len(raw):6d} trials  {time.perf_counter() - t0:7.1f} s  pass {npass}  fail {nfail}", flush=True)
    pd.DataFrame(crit_rows).to_csv(args.out / "criteria.csv", index=False)


if __name__ == "__main__":
    main()
