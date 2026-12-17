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
for label in dict.fromkeys(r["comparison"] for r in rows):
    selected = sorted((r for r in rows if r["comparison"] == label), key=lambda r: float(r["h_over_H"]))
    ax.loglog([float(r["h_over_H"]) for r in selected], [float(r["velocity_relative_L2_gap"]) for r in selected], marker="o", label=label)
ax.set(xlabel="h / H", ylabel="Relative velocity L2 gap", title="KrakeNN network-law channel velocities")
ax.legend()
save(fig, args.output)
