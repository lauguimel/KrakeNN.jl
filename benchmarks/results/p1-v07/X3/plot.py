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
summary = [r for r in rows if r["kind"] == "summary"]
for dims in sorted({r["dims"] for r in summary}):
    group = sorted((r for r in summary if r["dims"] == dims), key=lambda r: float(r["Ra"]))
    axes[0].loglog([float(r["Ra"]) for r in group], [float(r["Nu"]) for r in group], marker="o", label=f"KrakeNN {dims}D")
    axes[0].loglog([float(r["Ra"]) for r in group], [float(r["Nu_reference"]) for r in group], linestyle="--", label=f"Reference {dims}D")
fields = [r for r in rows if r["kind"] == "field"]
if fields:
    xs = sorted({float(r["x_over_L"]) for r in fields})
    ys = sorted({float(r["y_over_H"]) for r in fields})
    lookup = {(float(r["x_over_L"]), float(r["y_over_H"])): float(r["temperature"]) for r in fields}
    image = axes[1].imshow([[lookup[(x, y)] for x in xs] for y in ys], origin="lower", extent=(min(xs), max(xs), min(ys), max(ys)))
    fig.colorbar(image, ax=axes[1], label="$(T-T_c)/(T_h-T_c)$")
axes[0].set(xlabel="Ra", ylabel="Nu")
axes[1].set(xlabel="x/L", ylabel="y/H", title="KrakeNN temperature")
axes[0].legend()
save(fig, args.output)
