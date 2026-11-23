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

fig, axes = plt.subplots(1, 2)
for method in sorted({r["method"] for r in rows}):
    group = sorted((r for r in rows if r["method"] == method), key=lambda r: float(r["h_over_H"]))
    h = [float(r["h_over_H"]) for r in group]
    # A linear error axis keeps a measured zero at zero without adding a floor.
    axes[0].semilogx(h, [float(r["near_wall_error"]) for r in group], marker="o", label=f"KrakeNN {method}")
    axes[1].plot(h, [float(r["u_ratio"]) for r in group], marker="o", label=f"KrakeNN {method}")
axes[0].set(xlabel="h/H", ylabel="Near-wall $C_{xy}$ error")
axes[1].set(xlabel="h/H", ylabel="$u_{max}/u_{max,analytic}$")
failed = [r for r in rows if r["finite"].lower() != "true"]
if failed:
    axes[0].set_title("Nonfinite: " + ", ".join(f'{r["method"]}, Ny={r["ny"]}' for r in failed))
for ax in axes:
    ax.legend()
save(fig, args.output)
