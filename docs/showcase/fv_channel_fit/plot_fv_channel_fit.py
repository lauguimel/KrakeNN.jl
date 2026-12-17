#!/usr/bin/env python3
r"""Figure of the KrakeNN docs example "Viscosity law fitted in a 2D channel".

Reads the CSV files written by ``fv_channel_fit.jl`` (folder given as the first
argument, default ``output/`` next to this script) and draws two panels on the
dark #1b1b1f page background:

- left: velocity across the channel, measured points (with their noise level),
  the profile of the hidden law (dashed) and the fitted profile (solid);
- right: viscosity against shear rate, hidden law (dashed), start law (dotted),
  fitted network (solid); the shaded band is the range of shear rates present in
  the flow, where the law is constrained.

    conda run -n kraken-v0-3-figures python plot_fv_channel_fit.py <out_dir> \
        -o ../../src/assets/figures/examples/fv_channel_fit.png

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
                    default=str(HERE.parents[1] / "src" / "assets" / "figures" / "examples" / "fv_channel_fit.png"))
    args = ap.parse_args()
    d = pathlib.Path(args.out_dir)
    prof = read_csv(d / "fv_channel_fit_profile.csv")
    data = read_csv(d / "fv_channel_fit_data.csv")
    law = read_csv(d / "fv_channel_fit_law.csv")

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)

    # ---- velocity profile across the channel
    ax1.plot(prof["u_true"], prof["y"], "--", color=LIGHT, lw=1.6, label="hidden law")
    ax1.plot(prof["u_start"], prof["y"], ":", color="0.6", lw=1.4, label="start (Newtonian)")
    ax1.plot(prof["u_fit"], prof["y"], "-", color=ACCENT, lw=2.2, label="KrakeNN, fitted network")
    ax1.errorbar(data["u_data"], data["y"], xerr=data["sigma"], fmt="o", ms=6, color=COOL,
                 mec="0.92", mew=0.8, elinewidth=1.0, capsize=0, label="measured points", zorder=5)
    ax1.set_xlabel(r"velocity $u$")
    ax1.set_ylabel(r"height $y$")
    ax1.set_ylim(0, 1)
    umax = max(max(prof["u_true"]), max(prof["u_fit"]), max(data["u_data"]))
    ax1.set_xlim(0, 1.45 * umax)            # room for the legend on the right
    ax1.set_title(tex("Velocity across the channel"))
    grid(ax1)
    legend(ax1, loc="upper right", fontsize=10).set_zorder(10)

    # ---- viscosity law
    g = law["gamma"]
    inflow = [gi for gi, f in zip(g, law["in_flow"]) if f > 0.5]
    if inflow:
        ax2.axvspan(min(inflow), max(inflow), color=COOL, alpha=0.13, lw=0,
                    label="shear rates in the flow")
    ax2.plot(g, law["nu_true"], "--", color=LIGHT, lw=1.6, label="hidden law")
    ax2.plot(g, law["nu_start"], ":", color="0.6", lw=1.4, label="start")
    ax2.plot(g, law["nu_fit"], "-", color=ACCENT, lw=2.2, label="KrakeNN, fitted network")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"shear rate $\dot\gamma$")
    ax2.set_ylabel(r"viscosity $\nu$")
    ax2.set_title(tex("Viscosity law"))
    grid(ax2)
    legend(ax2, loc="lower left", fontsize=10)

    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=DARK)
    print(f"written {out}")


if __name__ == "__main__":
    main()
