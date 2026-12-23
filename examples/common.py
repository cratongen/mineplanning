"""Shared Okabe-Ito Matplotlib figure style for mineplanning examples and documentation."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import matplotlib as mpl

if "ipykernel" not in sys.modules:
    mpl.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

INK = "#1A1A1A"
GRAY = "#737373"
LIGHT = "#D9D9D9"
ACCENT = "#0072B2"
HIGHLIGHT = "#D55E00"
TEAL = "#009E73"
AMBER = "#E69F00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
SERIES = [ACCENT, HIGHLIGHT, TEAL, AMBER, PURPLE, SKY, GRAY]

mpl.rcParams.update(
    {
        "figure.dpi": 110,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": INK,
        "axes.edgecolor": GRAY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": LIGHT,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.7,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "image.cmap": "cividis",
    }
)

SAVED: list[Path] = []


def save(fig, name: str, out_dir: Path | None = None) -> Path | None:
    """Save `name`.png next to the calling script (or in `out_dir`)."""
    if "ipykernel" in sys.modules:
        return None
    if out_dir is None:
        caller = inspect.currentframe().f_back.f_globals["__file__"]
        out_dir = Path(caller).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    SAVED.append(path)
    return path
