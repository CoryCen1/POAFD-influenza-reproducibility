# -*- coding: utf-8 -*-
"""Flat, publication-ready matplotlib style for KBS/Elsevier figures."""

from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# Muted, colorblind-friendly palette (flat sci style)
COLOR_INK = "#2D3436"
COLOR_MUTED = "#636E72"
COLOR_GRID = "#E9ECEF"
COLOR_BG = "#FFFFFF"

METHOD_COLORS = {
    "POAFD": "#2166AC",
    "Wavelet": "#D95F02",
    "EMD": "#1B9E77",
    "VMD": "#7570B3",
}

DECOMP_ROW_COLORS = {
    "original": COLOR_INK,
    "trend": "#2166AC",
    "seasonal": "#1B9E77",
    "high": "#C44E52",
    "residual": "#7570B3",
}

HEATMAP_CMAP = "Blues"
DEFAULT_DPI = 600


def configure_sci_style(dpi: int = DEFAULT_DPI) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": COLOR_BG,
            "axes.facecolor": COLOR_BG,
            "savefig.facecolor": COLOR_BG,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "axes.edgecolor": "#B2BEC3",
            "axes.linewidth": 0.8,
            "axes.labelcolor": COLOR_INK,
            "axes.titlecolor": COLOR_INK,
            "xtick.color": COLOR_MUTED,
            "ytick.color": COLOR_MUTED,
            "text.color": COLOR_INK,
            "grid.color": COLOR_GRID,
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.6,
            "lines.markersize": 4.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": dpi,
        }
    )


def style_axes(ax: Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B2BEC3")
    ax.spines["bottom"].set_color("#B2BEC3")
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="-", alpha=1.0, zorder=0)
        ax.set_axisbelow(True)


def style_legend(ax: Axes, loc: str = "upper right", ncol: int = 1) -> None:
    leg = ax.legend(loc=loc, frameon=False, ncol=ncol, handlelength=1.6, borderpad=0.4)
    if leg is not None:
        for line in leg.get_lines():
            line.set_linewidth(1.8)


def heatmap_text_color(value: float, vmax: float) -> str:
    return "white" if value > 0.55 * vmax else COLOR_INK


def save_figure_bundle(fig: Figure, save_base: str, dpi: int = DEFAULT_DPI) -> None:
    fig.savefig(save_base + ".png", dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(save_base + ".pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(save_base + ".svg", bbox_inches="tight", pad_inches=0.08)
