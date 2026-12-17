#!/usr/bin/env python3
r"""Figure of the KrakeNN docs example "Carreau law fitted with the lattice Boltzmann solver".

Reads the CSV files written by ``lbm_carreau_fit.jl`` (folder given as the first
argument, default ``output/`` next to this script) and draws three panels on the
dark #1b1b1f page background:

- left: speed of the measured flow at the largest driving force (reduced
  units), solids in grey, the dashed line marks the profile of the middle panel;
- middle: velocity across the channel on that line for the three forces,
  measured points, hidden law (dashed), start (dotted), fit (solid);
- right: viscosity ratio against reduced shear rate, hidden law, start and fit;
  the shaded band is the range of shear rates present in the flows.

    conda run -n kraken-v0-3-figures python plot_lbm_carreau_fit.py <out_dir>

Styling: the shared ``krakendark`` layer if it can be found (``$KRAKENDARK_DIR``,
a repo ``viz/``, or the kraken-doc skill ``assets/``), else a plain dark style.
"""
from __future__ import annotations

import argparse
import csv
import os
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
DARK = "#1b1b1f"
ACCENT = "#ff6b6b"
COOL = "#4ea1d3"
LIGHT = "0.85"


def _try_krakendark():
    candidates = []
    env = os.environ.get("KRAKENDARK_DIR")
    if env:
        candidates.append(pathlib.Path(env))
    for d in [HERE, *HERE.parents]:
        candidates += [d / "viz", d / "assets"]
    candidates.append(pathlib.Path.home() / ".claude" / "skills" / "kraken-doc" / "assets")
    for c in candidates:
        if (c / "krakendark.py").exists():
            sys.path.insert(0, str(c))
            try:
                import krakendark as kd  # noqa: E402
                return kd
            except Exception:
                return None
    return None


def _fallback_style():
    plt.rcParams.update({
        "figure.facecolor": DARK, "axes.facecolor": DARK, "savefig.facecolor": DARK,
        "text.color": "0.92", "axes.labelcolor": "0.92", "axes.edgecolor": "0.55",
        "xtick.color": "0.85", "ytick.color": "0.85", "axes.titlecolor": "0.92",
        "font.family": "serif", "figure.dpi": 130,
    })


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in rows[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir", nargs="?", default=str(HERE / "output"))
    ap.add_argument("-o", "--output",
                    default=str(HERE.parents[1] / "src" / "assets" / "figures" / "examples" / "lbm_carreau_fit.png"))
    args = ap.parse_args()
    d = pathlib.Path(args.out_dir)
    field = read_csv(d / "lbm_carreau_fit_field.csv")
    prof = read_csv(d / "lbm_carreau_fit_profile.csv")
    law = read_csv(d / "lbm_carreau_fit_law.csv")

    kd = _try_krakendark()
    if kd is not None:
        kd.apply()
        grid = kd.grid
        legend = kd.dark_legend
        tex = kd.tex
    else:
        _fallback_style()
        grid = lambda ax: ax.grid(True, color="0.45", alpha=0.4, lw=0.6)  # noqa: E731
        legend = lambda ax, **kw: ax.legend(facecolor=DARK, edgecolor="0.5", labelcolor="0.9", **kw)  # noqa: E731
        tex = lambda s: s  # noqa: E731

    import numpy as np
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True,
                                        gridspec_kw={"width_ratios": [1.5, 1.0, 1.1]})

    # ---- speed map of the measured flow (largest force)
    xs = sorted(set(field["x"])); ys = sorted(set(field["y"]))
    nx, ny = len(xs), len(ys)
    sp = np.array(field["speed_true"]).reshape(ny, nx)
    so = np.array(field["solid"]).reshape(ny, nx) > 0.5
    spm = np.ma.masked_where(so, sp)
    dx = xs[1] - xs[0]
    ext = (xs[0] - dx / 2, xs[-1] + dx / 2, ys[0] - dx / 2, ys[-1] + dx / 2)
    im = ax0.imshow(spm, origin="lower", extent=ext, cmap="magma", interpolation="nearest", aspect="equal")
    ax0.imshow(np.ma.masked_where(~so, np.ones_like(sp)), origin="lower", extent=ext, cmap="Greys",
               vmin=0, vmax=3, interpolation="nearest", aspect="equal")
    xp = prof["x"][0]                        # x of the profile column
    ax0.axvline(xp, color=COOL, ls="--", lw=1.4)
    cb = fig.colorbar(im, ax=ax0, shrink=0.85, pad=0.02)
    cb.set_label("speed (reduced units)")
    ax0.set_xlabel(r"$x$"); ax0.set_ylabel(r"$y$")
    ax0.set_title(tex("Measured flow, largest force"))

    # ---- velocity profiles on the dashed line, one per force
    forces = sorted(set(int(f) for f in prof["force"]))
    shades = ["0.55", "0.75", "0.95"]
    for k, f in enumerate(forces):
        idx = [i for i, ff in enumerate(prof["force"]) if int(ff) == f]
        y = [prof["y"][i] for i in idx]
        ax1.plot([prof["ux_true"][i] for i in idx], y, "--", color=LIGHT, lw=1.3,
                 label="hidden law" if k == 0 else None)
        ax1.plot([prof["ux_start"][i] for i in idx], y, ":", color="0.6", lw=1.3,
                 label="start" if k == 0 else None)
        ax1.plot([prof["ux_fit"][i] for i in idx], y, "-", color=ACCENT, lw=2.0,
                 label="KrakeNN, fitted law" if k == 0 else None)
        ax1.plot([prof["ux_data"][i] for i in idx], y, "o", ms=4.5, color=COOL, mec=shades[k % 3], mew=0.6,
                 label="measured" if k == 0 else None, zorder=5)
    ax1.set_xlabel(r"velocity $u_x$ (reduced)")
    ax1.set_ylabel(r"$y$")
    ax1.set_title(tex("Profiles, three forces"))
    grid(ax1)
    legend(ax1, loc="lower right", fontsize=9)

    # ---- viscosity law
    g = law["gamma_star"]
    inflow = [gi for gi, fl in zip(g, law["in_flow"]) if fl > 0.5]
    if inflow:
        ax2.axvspan(min(inflow), max(inflow), color=COOL, alpha=0.13, lw=0, label="shear rates in the flows")
    ax2.plot(g, law["nu_true"], "--", color=LIGHT, lw=1.6, label="hidden law")
    ax2.plot(g, law["nu_start"], ":", color="0.6", lw=1.4, label="start")
    ax2.plot(g, law["nu_fit"], "-", color=ACCENT, lw=2.2, label="KrakeNN, fitted law")
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel(r"shear rate $\dot\gamma^*$")
    ax2.set_ylabel(r"viscosity $\nu/\nu_0$")
    ax2.set_title(tex("Carreau law"))
    grid(ax2)
    legend(ax2, loc="lower left", fontsize=9)

    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=DARK)
    print(f"written {out}")


if __name__ == "__main__":
    main()
