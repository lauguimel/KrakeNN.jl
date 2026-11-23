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

fields = [r for r in rows if r["kind"] == "field"]
history = sorted((r for r in rows if r["kind"] == "history"), key=lambda r: float(r["iteration"]))
laws = [r for r in rows if r["kind"] == "law"]
fig = plt.figure()
geometry = fig.add_subplot(231, projection="3d")
# Geometry is subsampled for light vector output; all cells remain in data.csv.
coarse = fields[::max(1, len(fields)//1500)]
x = [float(r["x_m"])/1000 for r in coarse]
y = [float(r["y_m"])/1000 for r in coarse]
geometry.plot_trisurf(x, y, [float(r["bed_m"]) for r in coarse])
geometry.plot_trisurf(x, y, [float(r["surface_m"]) for r in coarse])
geometry.set(xlabel="x (km)", ylabel="y (km)", zlabel="Elevation (m)", title="Pine Island bed and surface")
misfit = fig.add_subplot(232)
for key, label in (("rms_grounded", "grounded"), ("rms_floating", "floating")):
    misfit.plot([float(r["iteration"]) for r in history], [float(r[key]) for r in history], label=f"KrakeNN {label}")
for mask, label in ((2, "grounded"), (3, "floating")):
    valid = [r for r in fields if float(r["mask"]) == mask and float(r["observed_valid"]) > 0.5]
    if valid:
        baseline = (sum((float(r["weertman_m_per_year"]) - float(r["observed_m_per_year"]))**2 for r in valid)/len(valid))**0.5
        misfit.axhline(baseline, linestyle="--", label=f"Weertman {label}")
misfit.set(xlabel="Iteration", ylabel="RMS speed error (m/year)")
misfit.legend()
loss = fig.add_subplot(233)
loss.semilogy([float(r["iteration"]) for r in history], [float(r["loss"]) for r in history], label="KrakeNN")
loss.set(xlabel="Iteration", ylabel="Loss")
loss.legend()
xs = sorted({float(r["x_m"]) for r in fields})
ys = sorted({float(r["y_m"]) for r in fields})
for number, quantity, title in ((234, "weertman_m_per_year", "Weertman speed"), (235, "learned_m_per_year", "KrakeNN learned speed")):
    ax = fig.add_subplot(number)
    lookup = {(float(r["x_m"]), float(r["y_m"])): float(r[quantity]) for r in fields}
    image = ax.pcolormesh([xx/1000 for xx in xs], [yy/1000 for yy in ys],
                          [[lookup[(xx,yy)] for xx in xs] for yy in ys], shading="nearest")
    fig.colorbar(image, ax=ax, label="m/year")
    ax.set(xlabel="x (km)", ylabel="y (km)", title=title)
ax = fig.add_subplot(236)
for n in sorted({r["N_kPa"] for r in laws}, key=float):
    group = sorted((r for r in laws if r["N_kPa"] == n), key=lambda r: float(r["speed_m_per_year"]))
    ax.plot([float(r["speed_m_per_year"]) for r in group], [float(r["F_trained"]) for r in group], label=f"KrakeNN N={float(n):.0f} kPa")
ax.set(xlabel="Speed (m/year)", ylabel="Basal traction (kPa)")
ax.legend()
save(fig, args.output)
