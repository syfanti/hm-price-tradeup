"""Shared chart style, close to the class tutorial's paper and green."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

PAPER = "#fffcf7"
INK = "#221c16"
MUTED = "#5e574e"
GREEN = "#1b4d3e"
LINE = "#e3d9cc"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Segoe UI",
            "font.size": 11,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "semibold",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
