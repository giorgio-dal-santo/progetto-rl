"""Shared command line and reporting for the three studies."""
import argparse
import csv
from pathlib import Path

import numpy as np

from studies.common import MAPS, OUT, heatmap_grid, curves, uniform_catch


def run_study(label, values, one_run, title, xlabel):
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=40000)
    args = parser.parse_args()
    if args.seeds < 1 or args.episodes < 2:
        parser.error("seeds must be positive and episodes at least 2")
    Path(OUT).mkdir(parents=True, exist_ok=True)
    table, rows = [], [[] for _ in values]
    print(title)
    for name in MAPS:
        for i, value in enumerate(values):
            runs = [one_run(name, value, seed, args.episodes) for seed in range(args.seeds)]
            rows[i].append(np.mean([r["p"] for r in runs], axis=0))
            for seed, result in enumerate(runs):
                table.append(dict(study=label, map=name, value=value, seed=seed,
                                  catch=float(result["catch"]), entropy=float(result["entropy"]),
                                  drift=float(result["drift"]) if "drift" in result else ""))
            c = np.array([r["catch"] for r in runs])
            print(f"{name} {value}: catch {c.mean():.3f} ± {c.std():.3f}", flush=True)
    heatmap_grid(rows, [f"{xlabel}={v}" for v in values], f"{label}_heatmaps.png", title)
    if len(values) > 1:
        curves(table, label, values, xlabel, f"{label}_curves.png")
    with open(Path(OUT) / f"{label}_runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
