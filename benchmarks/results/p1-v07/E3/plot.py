"""Direct solver convergence and factor-reuse costs, both destinations."""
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
    raise ValueError("Empty evidence")
fig, axes = plt.subplots(1, 2)
for n in dict.fromkeys(r["N"] for r in rows):
    residual = [r for r in rows if r["N"] == n and r["metric"] == "residual"]
    scale = float(residual[0]["value"])
    axes[0].semilogy([int(r["index"]) for r in residual],
                     [float(r["value"])/scale for r in residual], marker="o", label=f"N={n}")
    costs = [r for r in rows if r["N"] == n and r["metric"] == "hot_over_forward"]
    axes[1].plot(range(len(costs)), [float(r["value"]) for r in costs], marker="o", label=f"N={n}")
    axes[1].set_xticks(range(len(costs)),
        [r["parameter_map"]+"\n"+r["objective"] for r in costs], rotation=45, ha="right")
axes[0].set(xlabel="Newton iteration", ylabel="Residual / initial residual", title="KrakeNN direct cuDSS cavity")
axes[1].set(ylabel="Hot gradient time / forward time", title="KrakeNN reused factorization")
for ax in axes:
    ax.legend()
save(fig, args.output)
