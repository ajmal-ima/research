"""Generate a dataset for every scenario file in configs/scenarios/.

Usage:
    python scripts/make_datasets.py [--out results/datasets] [--repeats 1]

Each file is written as <name>-<config hash>.npz. With --repeats R the
seeds seed, seed + 1, ..., seed + R - 1 are generated. Re-running with the
same configs reproduces the same files bit for bit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qnge.config import load_scenario
from qnge.simulation.generate import generate

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--configs", type=Path, default=ROOT / "configs" / "scenarios")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "datasets")
    ap.add_argument("--repeats", type=int, default=1)
    args = ap.parse_args()

    for cfg in sorted(args.configs.glob("*.toml")):
        base = load_scenario(cfg)
        for r in range(args.repeats):
            sc = base.with_seed(base.seed + r)
            ds = generate(sc)
            path = ds.save(args.out / f"{sc.name}-{sc.config_hash}.npz")
            print(f"{cfg.name:24s} seed={sc.seed:<4d} n={ds.n:<3d} T={ds.n_steps:<6d} -> {path}")


if __name__ == "__main__":
    main()
