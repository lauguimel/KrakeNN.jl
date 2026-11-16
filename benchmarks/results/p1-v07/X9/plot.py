"""Draw normalized FV3D errors stored in the canonical long-form table."""
import argparse
import csv
from collections import defaultdict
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
groups = defaultdict(list)
grid_sizes = {}
for r in rows:
    if r["metric"].rsplit("/", 1)[-1] == "N":
        grid_sizes[(r["benchmark"], r["metric"].rsplit("/", 1)[0], r["index"])] = float(r["value"])
for r in rows:
    metric = r["metric"]
    if metric.rsplit("/", 1)[-1] in {"eu2", "eT2", "grad_rel", "theta_rel_l2"}:
        groups[(r["benchmark"], metric)].append(r)
fig, axes = plt.subplots(1, 2)
for (benchmark, metric), subset in sorted(groups.items()):
    subset.sort(key=lambda r: r["index"])
    case = metric.rsplit("/", 1)[0]
    grid = [grid_sizes.get((benchmark, case, r["index"])) for r in subset]
    if all(n is not None for n in grid):
        axes[0].loglog([1/n for n in grid], [float(r["value"]) for r in subset], marker="o", label=f"KrakeNN {benchmark}: {metric}")
    else:
        axes[1].semilogy(range(1, len(subset)+1), [float(r["value"]) for r in subset], marker="o", label=f"KrakeNN {benchmark}: {metric}")
failures = [r["benchmark"] for r in rows if r["metric"] == "process_exit" and r["value"] != "0"]
if failures:
    fig.suptitle("Failed checks retained: " + ", ".join(failures))
axes[0].set(xlabel="Dimensionless grid spacing 1/N", ylabel="Dimensionless MMS error")
axes[1].set(xlabel="Measurement index within upstream case", ylabel="Dimensionless parity error")
for ax in axes:
    if ax.lines:
        ax.legend()
save(fig, a.output)
