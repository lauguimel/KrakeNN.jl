"""Matplotlib-only rendering; measured inputs come exclusively from data.csv."""
from pathlib import Path
import tomllib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler

with Path(__file__).with_name("tokens.toml").open("rb") as stream:
    _style = tomllib.load(stream)["figure"]
plt.rcParams.update({
    "figure.figsize": (_style["width"], _style["height"]),
    "font.size": _style["font_size"],
    "font.family": _style["font_family"],
    "lines.linewidth": _style["line_width"],
    "axes.prop_cycle": cycler(color=_style["colors"]),
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def save(fig, directory):
    """Write identical vector content for the paper and documentation."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    grids = [ax.get_subplotspec().get_topmost_subplotspec().get_gridspec() for ax in fig.axes
             if ax.get_subplotspec() is not None]
    if grids:
        grid = max(grids, key=lambda item: item.nrows * item.ncols)
        if grid.nrows * grid.ncols > 1:
            fig.set_size_inches(_style["panel_width"] * grid.ncols,
                                _style["panel_height"] * grid.nrows)
    for ax in fig.axes:
        for collection in ax.collections:
            collection.set_rasterized(False)
    fig.tight_layout()
    fig.savefig(directory / "paper.pdf", bbox_inches="tight")
    fig.savefig(directory / "docs.svg", bbox_inches="tight")
    plt.close(fig)
