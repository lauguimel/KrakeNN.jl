"""Show heat-transfer errors while retaining unconverged cases."""
import argparse
import csv
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_common import plt, save

p = argparse.ArgumentParser()
p.add_argument("--data", type=Path, default=Path(__file__).with_name("data.csv"))
p.add_argument("--output", type=Path, default=Path(__file__).parent)
a = p.parse_args()
with a.data.open(newline="") as stream:
    rows = list(csv.DictReader(stream))
fig, ax = plt.subplots()
for case in sorted({r["case"] for r in rows}):
    subset = sorted((r for r in rows if r["case"] == case), key=lambda r: int(float(r["N"])))
    good = [r for r in subset if r["converged"].lower() in ("true", "1")]
    bad = [r for r in subset if r not in good]
    ax.plot([float(r["N"]) for r in good], [float(r["rel_err"]) for r in good], marker="o", label=f"KrakeNN {case}")
    if bad:
        ax.scatter([float(r["N"]) for r in bad], [float(r["rel_err"]) for r in bad], marker="x", label=f"{case}: not converged")
ax.set(xlabel="Grid size N", ylabel="(Nu − Nu reference) / Nu reference")
ax.legend()
save(fig, a.output)
