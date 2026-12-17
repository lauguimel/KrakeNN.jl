"""Release-generated FV/reference comparison; historical numbers are not used."""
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
if not rows or any(r["converged"].lower() != "true" for r in rows):
    raise ValueError("E4 requires both converged cases for the comparison figure")
fig, ax = plt.subplots()
ax.plot([1/float(r["Ny"]) for r in rows], [float(r["relative_mean_rise_gap"]) for r in rows],
        marker="o", label="Coupled FV vs segregated thermal LBM")
ax.set(xlabel="h / H", ylabel="Relative mean fluid-temperature-rise gap",
       title="KrakeNN heated six-cylinder cell")
ax.legend()
save(fig, args.output)
