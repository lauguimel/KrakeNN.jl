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
series = sorted((r for r in rows if r["case"] != "smoke_R8"), key=lambda r: float(r["blockage"]))
ax.plot([float(r["blockage"]) for r in series], [float(r["Cd"]) for r in series], marker="o", label="KrakeNN, Re = 20")
ax.set(xlabel="Blockage D/W", ylabel="Drag coefficient $C_D$", title="Confined STL sphere")
ax.legend()
save(fig, args.output)
