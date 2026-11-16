"""Render the measured complete gradient / forward cost, without old headline values."""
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
for solver in sorted({r["solver"] for r in rows}):
    subset = sorted((r for r in rows if r["solver"] == solver), key=lambda r: int(r["N"]))
    valid = [r for r in subset if r["forward_converged"].lower() == "true" and r["adjoint_converged"].lower() == "true"]
    invalid = [r for r in subset if r not in valid]
    ax.plot([int(r["N"]) for r in valid], [float(r["gradient_over_forward"]) for r in valid], marker="o", label=f"KrakeNN {solver}")
    if invalid:
        ax.scatter([int(r["N"]) for r in invalid], [float(r["gradient_over_forward"]) for r in invalid], marker="x", label=f"{solver}: not converged")
ax.axhline(1, linestyle=":", label="One forward solve")
ax.set(xlabel="Grid size N (N³ nodes)", ylabel="Complete gradient time / forward time")
ax.legend()
save(fig, a.output)
