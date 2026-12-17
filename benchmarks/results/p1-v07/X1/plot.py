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
for re in sorted({r["Re"] for r in rows}, key=float):
    for profile, ax in zip(("u_vert", "v_horiz"), axes):
        group = sorted((r for r in rows if r["Re"] == re and r["profile"] == profile), key=lambda r: float(r["coord"]))
        ax.plot([float(r["coord"]) for r in group], [float(r["velocity"]) for r in group], label=f"KrakeNN Re={re}")
        ax.plot([float(r["coord"]) for r in group], [float(r["reference"]) for r in group], linestyle="--", label=f"Ghia Re={re}")
axes[0].set(xlabel="y/L", ylabel="$u/U_{lid}$")
axes[1].set(xlabel="x/L", ylabel="$v/U_{lid}$")
for ax in axes:
    ax.legend()
save(fig, args.output)
