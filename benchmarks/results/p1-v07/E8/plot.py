"""CPU/GPU parity errors by explicitly recorded scope."""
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
fig, ax = plt.subplots()
labels = {
    "LBM DenseNet forward parity": "LBM2D forward",
    "LBM DenseNet gradient parity": "LBM2D network gradient",
    "GNF3D GPU forward parity": "LBM3D forward",
    "GNF3D GPU product parity": "LBM3D operator products",
    "GNF3D GPU gradient parity": "LBM3D network gradients",
    "DenseNet CPU/GPU gradient parity": "FV network gradient",
    "C4 GPU parity": "FV cavity gradients",
    "FV transposed solve": "FV transposed solve",
}
worst = {}
for row in rows:
    if row["scope"] == "gated":
        label = labels[row["check"]]
        ratio = float(row["relative_error"])/float(row["bound"])
        worst[label] = max(worst.get(label, 0), ratio)
# A linear axis retains exactly zero errors without a fabricated floor.
ax.barh(list(worst), list(worst.values()))
ax.set(xlabel="Worst recorded relative error / bound",
       title="KrakeNN CPU/GPU checks (Float64)")
save(fig, args.output)
