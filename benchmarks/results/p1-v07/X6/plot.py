import argparse
import csv
import math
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
rows.sort(key=lambda r: float(r["Wi"]))
wi = [float(r["Wi"]) for r in rows]
valid = [r["finite"].lower() == "true" and math.isfinite(float(r["Cd"])) for r in rows]
# NaN breaks a curve at a failed run; its failed status is explicitly named below.
axes[0].plot(wi, [float(r["Cd"]) if ok else math.nan for r, ok in zip(rows, valid)], marker="o", label="KrakeNN finite runs")
axes[0].plot(wi, [float(r["Cd_reference"]) for r in rows], marker="s", linestyle="--", label="RheoTool")
axes[1].plot(wi, [float(r["relative_error"]) if ok else math.nan for r, ok in zip(rows, valid)], marker="o", label="KrakeNN / RheoTool − 1")
axes[0].set(xlabel="Wi", ylabel="$C_D$")
axes[1].set(xlabel="Wi", ylabel="Relative drag error")
failed_wi = [str(r["Wi"]) for r, ok in zip(rows, valid) if not ok]
if failed_wi:
    axes[0].set_title("Failed runs at Wi = " + ", ".join(failed_wi))
for ax in axes:
    ax.legend()
save(fig, args.output)
