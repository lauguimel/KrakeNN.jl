"""Measured ONNX errors and FV gradient agreement from one CSV."""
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
for model in dict.fromkeys(r["model"] for r in rows if r["metric"] == "import"):
    sub = [r for r in rows if r["model"] == model and r["metric"] == "import"]
    axes[0].plot([int(r["sample"]) for r in sub],
                 [float(r["relative_error"]) for r in sub], marker="o", label=model)
axes[0].set(xlabel="Reference sample", ylabel="Absolute error / max(|reference|, 1)",
            title="KrakeNN ONNX import")
axes[0].legend()
checks = [r for r in rows if r["metric"] == "contraction_vs_duals"]
axes[1].bar(["FV contraction vs duals"], [float(r["relative_error"]) for r in checks])
converged = all(r["value"].lower() == "true" for r in rows if r["metric"] == "converged")
axes[1].set(ylabel="Relative weight-gradient gap",
            title=f"KrakeNN CPU FV solve: converged={converged}")
save(fig, args.output)
