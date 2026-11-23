"""Render both destinations using only the canonical CSV."""
import argparse
import csv
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_common import plt, save

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data.csv"))
parser.add_argument("--output", type=Path, default=Path(__file__).parent)
args = parser.parse_args()
with args.data.open(newline="") as stream:
    rows = list(csv.DictReader(stream))
if not rows:
    raise ValueError("Empty evidence dataset")
fig, ax = plt.subplots()
for solver in dict.fromkeys(r["solver"] for r in rows):
    points = {}
    for row in rows:
        if row["solver"] == solver:
            h = float(row["step"])
            points[h] = max(points.get(h, 0), float(row["relative_error"]))
    ordered = sorted(points.items())
    ax.loglog([h for h, _ in ordered], [error for _, error in ordered], marker="o", label=solver)
ax.set(xlabel="Dimensionless weight perturbation h", ylabel="Worst-direction relative derivative error", title="KrakeNN network-weight adjoints")
ax.legend()
save(fig, args.output)
