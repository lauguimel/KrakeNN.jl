"""Midplane view of the exported 3D field; no simulation or external data."""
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
    raise ValueError("Empty field")
mid = sorted({int(r["k"]) for r in rows})[len({r["k"] for r in rows}) // 2]
plane = [r for r in rows if int(r["k"]) == mid]
fluid = [r for r in plane if r["solid"].lower() == "false"]
wall = [r for r in plane if r["solid"].lower() == "true"]
fig, ax = plt.subplots()
field = ax.scatter([float(r["x_over_L"]) for r in fluid],
                   [float(r["y_over_L"]) for r in fluid],
                   c=[float(r["dJ_dnu_lattice"]) for r in fluid], marker="s")
if wall:
    ax.scatter([float(r["x_over_L"]) for r in wall],
               [float(r["y_over_L"]) for r in wall], marker="x", label="Solid")
fig.colorbar(field, ax=ax, label="dJ / dν (lattice viscosity)")
ax.set(xlabel="x / L", ylabel="y / L", aspect="equal",
       title="KrakeNN 3D LBM viscosity sensitivity: midplane")
save(fig, args.output)
