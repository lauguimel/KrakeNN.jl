"""Draw late-window electroconvection growth from canonical histories only."""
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
final = {}
for row in rows:
    final[float(row["T"])] = float(row["growth_rate_late"])
fig, ax = plt.subplots()
controls = sorted(final)
ax.plot(controls, [final[t] for t in controls], marker="o", label="KrakeNN late-window fit")
ax.axhline(0, linestyle=":")
ax.set(xlabel="Dimensionless electric control T", ylabel="Growth rate per lattice cycle")
ax.legend()
save(fig, a.output)
