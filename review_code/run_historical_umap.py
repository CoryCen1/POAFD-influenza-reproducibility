# -*- coding: utf-8 -*-
"""UMAP visualization of epidemic activity organization.

This script revises only the embedding visualization strategy. It does not
modify experimental data or regenerate model outputs. Points are colored by the
continuous next-week ILI (%) value to emphasize smooth epidemic activity
organization rather than discrete class separability.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler
from umap import UMAP


ROOT = Path(__file__).resolve().parent / "assets"
RAW_FILE = ROOT / "historical_rawdata.xlsx"
OUT_DIR = Path(__file__).resolve().parent / "outputs/historical_umap"


WINDOW = 52
REGIONS = ["ILI% N"]
REGION_TAG = {"ILI% N": "ILI_N", "ILI% S": "ILI_S"}
RANDOM_STATE = 42
DPI = 450

UMAP_CONFIG = {
    "n_neighbors": 30,
    "min_dist": 0.30,
    "metric": "euclidean",
    "random_state": RANDOM_STATE,
}

COLORS = {
    "ink": "#1F2933",
    "muted": "#5A6772",
    "grid": "#DCE3EA",
    "contour": "#34495E",
}


def set_publication_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9.0,
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.edgecolor": COLORS["muted"],
            "axes.linewidth": 0.8,
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "text.color": COLORS["ink"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": DPI,
        }
    )


def build_continuous_samples(df, region):
    assert region == "ILI% N"
    cached=np.load(ROOT/"historical_embedding_inputs.npz",allow_pickle=False)
    return cached["raw"],cached["poafd"],cached["y"]


def fit_umap(x: np.ndarray) -> np.ndarray:
    x_std = StandardScaler().fit_transform(x)
    reducer = UMAP(**UMAP_CONFIG)
    return reducer.fit_transform(x_std)


def density_contour(ax: plt.Axes, z: np.ndarray) -> None:
    """Draw subtle KDE contours without hiding scatter points."""
    if len(z) < 20:
        return

    x_min, x_max = np.percentile(z[:, 0], [1, 99])
    y_min, y_max = np.percentile(z[:, 1], [1, 99])
    pad_x = 0.08 * max(x_max - x_min, 1e-6)
    pad_y = 0.08 * max(y_max - y_min, 1e-6)
    x_grid = np.linspace(x_min - pad_x, x_max + pad_x, 110)
    y_grid = np.linspace(y_min - pad_y, y_max + pad_y, 110)
    xx, yy = np.meshgrid(x_grid, y_grid)

    scaled = StandardScaler().fit_transform(z)
    kde = KernelDensity(kernel="gaussian", bandwidth=0.32).fit(scaled)
    grid_scaled = StandardScaler().fit(z).transform(np.column_stack([xx.ravel(), yy.ravel()]))
    dens = np.exp(kde.score_samples(grid_scaled)).reshape(xx.shape)

    levels = np.quantile(dens, [0.72, 0.84, 0.92])
    if np.unique(levels).size < 2:
        return
    ax.contour(
        xx,
        yy,
        dens,
        levels=levels,
        colors=COLORS["contour"],
        linewidths=[0.45, 0.55, 0.65],
        alpha=0.32,
        zorder=1,
    )


def clean_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLORS["muted"])
    ax.spines["bottom"].set_color(COLORS["muted"])
    ax.grid(True, color=COLORS["grid"], linewidth=0.55, alpha=0.75)
    ax.set_axisbelow(True)
    ax.set_xlabel("UMAP dimension 1")
    ax.set_ylabel("UMAP dimension 2")


def scatter_panel(
    ax: plt.Axes,
    z: np.ndarray,
    intensity: np.ndarray,
    title: str,
    vmin: float,
    vmax: float,
) -> matplotlib.collections.PathCollection:
    density_contour(ax, z)
    sc = ax.scatter(
        z[:, 0],
        z[:, 1],
        c=intensity,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        s=18,
        alpha=0.76,
        edgecolors="white",
        linewidths=0.20,
        zorder=2,
    )
    ax.set_title(title, fontweight="bold", pad=5)
    clean_axis(ax)
    return sc


def plot_region(region: str, z_raw: np.ndarray, z_poafd: np.ndarray, y_next: np.ndarray) -> None:
    set_publication_style()
    tag = REGION_TAG[region]
    vmin, vmax = np.percentile(y_next, [2, 98])

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.95), constrained_layout=True)
    layout_engine = fig.get_layout_engine()
    if layout_engine is not None:
        layout_engine.set(rect=(0.0, 0.075, 1.0, 0.815))
    sc = scatter_panel(
        axes[0],
        z_raw,
        y_next,
        "Raw rolling-window representation",
        float(vmin),
        float(vmax),
    )
    scatter_panel(
        axes[1],
        z_poafd,
        y_next,
        "POAFD IF+Energy representation",
        float(vmin),
        float(vmax),
    )

    cbar = fig.colorbar(sc, ax=axes, shrink=0.88, pad=0.018)
    cbar.set_label("Next-week influenza activity intensity (ILI%)")
    cbar.outline.set_linewidth(0.6)

    fig.suptitle(
        f"UMAP view of multiscale epidemic activity organization ({region})",
        fontsize=10.3,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.025,
        "Continuous color indicates next-week activity; contours summarize sample density and do not imply discrete clusters.",
        ha="center",
        fontsize=7.3,
        color=COLORS["muted"],
    )

    fig.savefig(OUT_DIR / f"umap_activity_embedding_{tag}.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"umap_activity_embedding_{tag}.pdf", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_excel(RAW_FILE).sort_values(['year','week']).reset_index(drop=True)
    summary_rows: list[dict[str, float | str | int]] = []

    for region in REGIONS:
        print(f"[INFO] Building continuous UMAP embedding for {region}")
        x_raw, x_poafd, y_next = build_continuous_samples(df, region)
        z_raw = fit_umap(x_raw)
        z_poafd = fit_umap(x_poafd)
        plot_region(region, z_raw, z_poafd, y_next)
        summary_rows.append(
            {
                "Region": region,
                "n_samples": len(y_next),
                "next_week_ILI_min": float(np.min(y_next)),
                "next_week_ILI_median": float(np.median(y_next)),
                "next_week_ILI_max": float(np.max(y_next)),
                "umap_n_neighbors": UMAP_CONFIG["n_neighbors"],
                "umap_min_dist": UMAP_CONFIG["min_dist"],
                "umap_metric": UMAP_CONFIG["metric"],
                "random_state": RANDOM_STATE,
            }
        )

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "umap_activity_embedding_summary.csv", index=False)
    print(f"[DONE] Outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
