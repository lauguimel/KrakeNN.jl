#!/usr/bin/env python3
r"""Figure of the KrakeNN docs example "Cylinder radius found from its drag, with a .krk file".

Reads the CSV and TOML files written by ``krk_radius_fit.jl`` (folder given as
the first argument, default ``output/`` next to this script) and draws two
panels on the dark #1b1b1f page background:

- left: drag coefficient against radius (sweep points), each with a short
  tangent of slope dCd/dR from the adjoint; the measured drag (horizontal line)
  and the Newton iterates (numbered);
- right: the channel with the start circle (dotted), the hidden one (dashed)
  and the fitted one (solid).

    conda run -n kraken-v0-3-figures python plot_krk_radius_fit.py <out_dir>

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
                    default=str(HERE.parents[1] / "src" / "assets" / "figures" / "examples" / "krk_radius_fit.png"))
    args = ap.parse_args()
    d = pathlib.Path(args.out_dir)
    sweep = read_csv(d / "krk_radius_fit_sweep.csv")
    its = read_csv(d / "krk_radius_fit_iterations.csv")
    import tomllib
    with open(d / "krk_radius_fit_summary.toml", "rb") as f:
        summ = tomllib.load(f)
    case, meas, fit = summ["case"], summ["measurement"], summ["fit"]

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

    from matplotlib.patches import Circle, Rectangle
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [1.0, 1.25]})

    # ---- Cd(R) with adjoint tangents
    ok = [i for i, o in enumerate(sweep["ok"]) if o > 0.5]
    R = [sweep["R"][i] for i in ok]
    Cd = [sweep["Cd"][i] for i in ok]
    g = [sweep["dCd_dR"][i] for i in ok]
    ax1.plot(R, Cd, "o", color=LIGHT, ms=5, label="drag coefficient (sweep)")
    w = 0.6 * (R[1] - R[0]) if len(R) > 1 else 0.1
    for k, (r, c, s) in enumerate(zip(R, Cd, g)):
        ax1.plot([r - w / 2, r + w / 2], [c - s * w / 2, c + s * w / 2], "-", color=COOL, lw=2.0,
                 label="slope from the adjoint" if k == 0 else None)
    ax1.axhline(meas["Cd_measured"], color="0.6", ls=":", lw=1.3, label="measured drag")
    ax1.plot(its["R"], its["Cd"], "s-", color=ACCENT, ms=6, lw=1.0, mec="0.92", mew=0.6,
             label="KrakeNN, Newton iterates", zorder=6)
    last = None
    for k, (r, c) in enumerate(zip(its["R"], its["Cd"])):
        if k < 4 and (last is None or abs(r - last) > 0.02):  # skip labels of iterates that overlap
            ax1.annotate(str(k), xy=(r, c), xytext=(4, -12), textcoords="offset points", color=ACCENT, fontsize=9)
            last = r
    ax1.set_xlabel(r"radius $R$ (lattice nodes)")
    ax1.set_ylabel(r"drag coefficient $C_d$")
    ax1.set_title(tex("Drag against radius"))
    grid(ax1)
    legend(ax1, loc="upper left", fontsize=9)

    # ---- geometry
    Nx, Ny, cx, cy = case["Nx"], case["Ny"], case["cx"], case["cy"]
    ax2.add_patch(Rectangle((0, 0), Nx, Ny, fill=False, ec="0.85", lw=1.2))
    ax2.plot([0, Nx], [0, 0], color="0.85", lw=3); ax2.plot([0, Nx], [Ny, Ny], color="0.85", lw=3)
    yy = [Ny * k / 40 for k in range(41)]
    ax2.plot([2.0 * 4 * y * (Ny - y) / Ny**2 for y in yy], yy, color=COOL, lw=1.4)
    ax2.annotate("inflow", xy=(0.4, Ny - 2.2), color=COOL, fontsize=10)
    ax2.annotate("outflow", xy=(Nx - 6.5, Ny - 2.2), color="0.8", fontsize=10)
    ax2.add_patch(Circle((cx, cy), fit["R_start"], fill=False, ec="0.6", ls=":", lw=1.6, label="start"))
    ax2.add_patch(Circle((cx, cy), meas["R_true"], fill=False, ec=LIGHT, ls="--", lw=1.6, label="hidden radius"))
    ax2.add_patch(Circle((cx, cy), fit["R"], fill=True, fc=DARK, ec=ACCENT, lw=2.2, alpha=0.9,
                         label="KrakeNN, fitted radius"))
    ax2.set_xlim(-1, Nx + 1); ax2.set_ylim(-1, Ny + 1)
    ax2.set_aspect("equal")
    ax2.set_xlabel(r"$x$ (lattice nodes)"); ax2.set_ylabel(r"$y$")
    ax2.set_title(tex("Channel and cylinder"))
    legend(ax2, loc="lower right", fontsize=9)

    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=DARK)
    print(f"written {out}")


if __name__ == "__main__":
    main()
