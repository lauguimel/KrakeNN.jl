"""Render the documented future loss-history schema; never invent a history."""
import argparse
import csv
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_common import plt, save

p = argparse.ArgumentParser()
p.add_argument("--data", type=Path, default=Path(__file__).with_name("data.csv"))
p.add_argument("--output", type=Path, default=Path(__file__).parent)
a = p.parse_args()
with a.data.open(newline="") as stream:
    rows = list(csv.DictReader(stream))
if not rows:
    raise ValueError("X10 requires measured fixture and showcase histories")
fig, ax = plt.subplots()
for case in sorted({r["case"] for r in rows}):
    subset = sorted((r for r in rows if r["case"] == case), key=lambda r: int(r["iteration"]))
    initial = float(subset[0]["loss"])
    if initial <= 0:
        raise ValueError("Initial loss must be positive for normalization")
    ax.semilogy([int(r["iteration"]) for r in subset], [float(r["loss"])/initial for r in subset], marker="o", label=f"KrakeNN {case}")
ax.set(xlabel="Optimization iteration", ylabel="Loss / initial loss")
ax.legend()
save(fig, a.output)
