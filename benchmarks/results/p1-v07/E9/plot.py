"""Matched formula/network update and solve costs from CSV only."""
import argparse
import csv
from pathlib import Path
import sys
from statistics import median
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_common import plt, save
parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data.csv"))
parser.add_argument("--output", type=Path, default=Path(__file__).parent)
args = parser.parse_args()
with args.data.open(newline="") as stream:
    rows = list(csv.DictReader(stream))
if not rows or any(r["converged"].lower() != "true" for r in rows):
    raise ValueError("Matched converged data required; inspect nonconverged cases in CSV")
fig, axes = plt.subplots(1, 2)
for panel, mode in zip(axes, ("update", "solve")):
    selected = [r for r in rows if (r["metric"] == "converged_solve") == (mode == "solve")]
    grouped = {}
    for r in selected:
        key = (r["solver"], r["width"], r["depth"], r["metric"])
        grouped.setdefault(key, {}).setdefault(int(r["N"]), {})[r["law"]] = float(r["seconds"])
    ratios = {}
    for (solver, width, depth, metric), sizes in grouped.items():
        ordered = sorted(sizes.items())
        if any(set(pair) != {"formula", "network"} for _, pair in ordered):
            raise ValueError("Incomplete formula/network pairing")
        for n, pair in ordered:
            ratios.setdefault(solver, {}).setdefault(n, []).append(pair["network"]/pair["formula"])
    for solver, sizes in ratios.items():
        n = sorted(sizes)
        panel.plot(n, [median(sizes[k]) for k in n], marker="o", label=f"{solver}: architecture median")
        panel.fill_between(n, [min(sizes[k]) for k in n], [max(sizes[k]) for k in n],
                           alpha=0.2, label=f"{solver}: architecture min–max")
    panel.set(xlabel="Wall-normal nodes N", ylabel="Network time / formula time",
              title=f"KrakeNN matched constant-law {mode}")
    panel.legend()
save(fig, args.output)
