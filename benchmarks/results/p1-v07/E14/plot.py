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

valid = [r for r in rows if r["status"] == "ok" and r["kernel_id"] != "copy_d2d"]
if not valid:
    raise ValueError("No successful throughput measurements")
fig, axes = plt.subplots(1, 2)
for precision, ax in zip(("Float64", "Float32"), axes):
    groups = sorted({(r["gpu_name"], r["kernel_id"], r["law"]) for r in valid if r["precision"] == precision})
    for hardware, kernel, law in groups:
        group = sorted((r for r in valid if r["precision"] == precision and r["gpu_name"] == hardware and r["kernel_id"] == kernel and r["law"] == law), key=lambda r: float(r["cells"]))
        ax.loglog([float(r["cells"]) for r in group], [float(r["MLUPS"]) for r in group], marker="o", label=f"KrakeNN {hardware}, {kernel}, {law}")
    ax.set(xlabel="Lattice cells", ylabel="Million updates / s", title=precision)
    ax.legend()
save(fig, args.output)
