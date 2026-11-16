"""Figures of the die identifiability twin from the CSV/TOML of die_gap_eta.jl.

    python plot_die_gap_eta.py <out_dir> [<fig_dir>]

Panels: (a) conditional interval of fit (i) along log h at log s = 0;
(b)-(d) objective contours in the (log s, log h) plane for (ii) dp of all flow
rates, (ii) dp subsets (power-law only, one flow rate), (iii) dp + profile,
with the fitted point, the Hessian eigenvectors and the valley slope;
(e) exponent m per flow rate; (f) R1 sweep dp(h) with topology changes.
Contour levels: Delta Phi = 1.15 and 3.09 (Delta chi^2 = 2.30, 6.18, i.e. the
68 % and 95 % regions of two Gaussian parameters); for the 1D conditional
profile, Delta Phi = 0.5 and 2 (1 and 2 sigma). Phi = chi^2 / 2.
"""
import csv
import sys
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LEVELS_2D = [1.15, 3.09]
LEVELS_1D = [0.5, 2.0]


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        try:
            out[k] = np.array([float(v) for v in vals])
        except ValueError:
            out[k] = np.array(vals)
    return out


def grid(c, col):
    ls = np.unique(c["logs"])
    lh = np.unique(c["logh"])
    z = np.full((len(lh), len(ls)), np.nan)
    for x, y, v in zip(c["logs"], c["logh"], c[col]):
        z[np.searchsorted(lh, y), np.searchsorted(ls, x)] = v
    return ls, lh, z


def contour_panel(ax, c, col, fit, truth, colour, label):
    ls, lh, z = grid(c, col)
    dz = z - np.nanmin(z)
    ax.contour(ls, lh, dz, levels=LEVELS_2D, colors=colour, linestyles=["-", "--"])
    ax.plot([], [], color=colour, label=label)
    if fit is not None:
        x0, y0 = fit["logs_hat"], fit["logh_hat"]
        ax.plot(x0, y0, "o", color=colour, ms=4)
        lam = np.asarray(fit["eigenvalues"])
        for vec, l in ((fit["eigvec_weak"], lam[0]), (fit["eigvec_stiff"], lam[1])):
            v = np.asarray(vec)
            r = min(0.15, 1.0 / np.sqrt(max(l, 1e-300)))
            ax.annotate("", xy=(x0 + r * v[0], y0 + r * v[1]), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", color=colour, lw=0.8))
        m = fit["valley_m"]
        if np.isfinite(m) and abs(m) > 1e-12:
            xs = np.array([ls[0], ls[-1]])
            ax.plot(xs, y0 + (xs - x0) / m, ":", color=colour, lw=0.8)
            ax.text(0.02, 0.96 - 0.07 * contour_panel.k, f"{label}: m = {m:.2f}, slope 1/m = {1/m:.2f}",
                    transform=ax.transAxes, fontsize=7, color=colour, va="top")
            contour_panel.k += 1
    ax.plot(truth[0], truth[1], "k*", ms=7)
    ax.set_xlim(ls[0], ls[-1])
    ax.set_ylim(lh[0], lh[-1])


contour_panel.k = 0


def main():
    out = Path(sys.argv[1])
    fig_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else out
    fig_dir.mkdir(parents=True, exist_ok=True)
    summ = tomllib.loads((out / "fit_summary.toml").read_text()) if (out / "fit_summary.toml").exists() else {}
    truth = None
    for v in summ.values():
        if isinstance(v, dict) and "logh_truth" in v:
            truth = (v["logs_truth"], v["logh_truth"])
            break

    fig, axs = plt.subplots(2, 3, figsize=(13, 8))
    ax = axs[0, 0]
    if (out / "conditional.csv").exists():
        c = read_csv(out / "conditional.csv")
        ok = c["failed"] == 0
        for col, colour, lab in (("phi_dp", "C0", "dp"), ("phi_dp_profile", "C3", "dp + profile")):
            phi = c[col][ok] - np.nanmin(c[col][ok])
            ax.plot(c["logh"][ok], phi, color=colour, label=f"(i) {lab}")
        for lv in LEVELS_1D:
            ax.axhline(lv, color="0.6", lw=0.6, ls="--")
        if truth:
            ax.axvline(truth[1], color="k", lw=0.8)
        ax.set_ylim(0, 6)
        ax.set_xlabel("log h/h0 (log s = 0, law frozen)")
        ax.set_ylabel("Phi - min Phi")
        ax.set_title("(a) conditional interval, fit (i)", fontsize=9)
        ax.legend(fontsize=7)

    if (out / "contour.csv").exists() and truth:
        c = read_csv(out / "contour.csv")
        panels = ((axs[0, 1], [("phi_dp_all", "ii_dp_all", "C0", "dp, all Q")], "(b) fit (ii), dp only"),
                  (axs[0, 2], [("phi_dp_powerlaw", "ii_dp_powerlaw", "C1", "dp, power-law Q"),
                               ("phi_dp_single", "ii_dp_single", "C2", "dp, one Q"),
                               ("phi_dp_all", "ii_dp_all", "C0", "dp, all Q")], "(c) dp subsets (R4)"),
                  (axs[1, 0], [("phi_profile", None, "C4", "profile only"),
                               ("phi_dp_all", "ii_dp_all", "C0", "dp, all Q")], "(d) dp vs profile"))
        for ax, specs, title in panels:
            contour_panel.k = 0
            for col, fname, colour, lab in specs:
                contour_panel(ax, c, col, summ.get(fname) if fname else None, truth, colour, lab)
            ax.set_title(title, fontsize=9)
        # (iii): dp + profile summed
        c["phi_iii"] = c["phi_dp_all"] + c["phi_profile"]
        ax = axs[1, 0]
        contour_panel(ax, c, "phi_iii", summ.get("iii_dp_profile"), truth, "C3", "(iii) dp + profile")
        for ax in (axs[0, 1], axs[0, 2], axs[1, 0]):
            ax.set_xlabel("log s")
            ax.set_ylabel("log h/h0")
            ax.legend(fontsize=6, loc="lower right")

    ax = axs[1, 1]
    if (out / "sens.csv").exists():
        s = read_csv(out / "sens.csv")
        ax.semilogx(s["wi_out"], s["m_exponent"], "o-", ms=3, label="m = -(dlnDp/dlnh)/(dlnDp/dlns)")
        ax.axhline(3.0, color="0.5", ls="--", lw=0.7, label="Newtonian plateau, 3")
        ax.axhline(1.6, color="0.5", ls=":", lw=0.7, label="power law n = 0.3, 2n+1 = 1.6")
        ax.set_xlabel("outlet Weissenberg lambda 6 U_out / h_out")
        ax.set_ylabel("m")
        ax.set_title("(e) exponent per flow rate", fontsize=9)
        ax.legend(fontsize=7)

    ax = axs[1, 2]
    if (out / "sweep.csv").exists():
        w = read_csv(out / "sweep.csv")
        for gi, geom in enumerate(np.unique(w["geom"])):
            for si, U in enumerate(np.unique(w["speed_mm_s"])):
                sel = (w["geom"] == geom) & (w["speed_mm_s"] == U) & (w["converged"] == 1)
                h = w["h_over_h0"][sel]
                dp = w["dp_lat"][sel]
                ref = dp[np.argmin(abs(h - 1.0))]
                ax.plot(h, dp / ref, ["-", "--"][gi % 2], color=f"C{si}", lw=0.9,
                        label=f"{geom}, {U:g} mm/s")
                topo = w["topology_id"][sel]
                ch = np.nonzero(np.diff(topo))[0]
                ax.plot(h[ch], dp[ch] / ref, "|", color=f"C{si}", ms=8)
        ax.set_xlabel("h/h0")
        ax.set_ylabel("dp / dp(h0)")
        ax.set_title("(f) R1 sweep (| = topology change)", fontsize=9)
        ax.legend(fontsize=6)

    fig.tight_layout()
    fig.savefig(fig_dir / "die_gap_eta.png", dpi=180)
    fig.savefig(fig_dir / "die_gap_eta.pdf")
    print("wrote", fig_dir / "die_gap_eta.png")


if __name__ == "__main__":
    main()
