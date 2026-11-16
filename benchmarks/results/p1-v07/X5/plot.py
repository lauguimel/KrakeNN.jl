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

fig, axes = plt.subplots(2, 4)
for name in sorted({r["model"] for r in rows}):
    for flow, ax, quantity, label in (("shear", axes[0, 0], "N1", "$N_1/G$"), ("extension", axes[0, 1], "Cxx", "$C_{xx}$")):
        group = sorted((r for r in rows if r["model"] == name and r["flow"] == flow), key=lambda r: float(r["control"]))
        ax.plot([float(r["control"]) for r in group], [float(r[quantity]) for r in group], label=f"KrakeNN {name}")
        ax.set(xlabel="Wi" if flow == "shear" else "$\\lambda \\dot\\epsilon$", ylabel=label)
    group = sorted((r for r in rows if r["model"] == name and r["flow"] == "channel"), key=lambda r: float(r["y_over_H"]))
    axes[0, 2].plot([float(r["y_over_H"]) for r in group], [float(r["trace_C"]) for r in group], label=f"KrakeNN {name}")
    axes[0, 3].plot([float(r["y_over_H"]) for r in group], [float(r["u_over_U"]) for r in group], label=f"KrakeNN {name}")
for ax, name in zip(axes[1, :], ("oldroydb", "fenep", "giesekus", "ptt")):
    group = [r for r in rows if r["model"] == name and r["flow"] == "crossslot"]
    xs = sorted({float(r["x_over_L"]) for r in group})
    ys = sorted({float(r["y_over_H"]) for r in group})
    values = {(float(r["x_over_L"]), float(r["y_over_H"])): float(r["trace_C"]) for r in group}
    image = ax.pcolormesh(xs, ys, [[values[(x,y)] for x in xs] for y in ys], shading="nearest")
    fig.colorbar(image, ax=ax, label="tr C")
    ax.set(xlabel="x/L", ylabel="y/H", title=f"KrakeNN {name}")
axes[0, 2].set(xlabel="y/H", ylabel="tr C")
axes[0, 3].set(xlabel="y/H", ylabel="$u/U_{analytic,max}$")
for ax in axes[0, :]:
    ax.legend()
save(fig, args.output)
