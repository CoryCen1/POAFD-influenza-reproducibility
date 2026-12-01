"""Produce Figure 2 from the 2024 visualization configuration in the source project."""
import argparse
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator


STAGING = Path(__file__).resolve().parent
ROOT = STAGING
(STAGING/"outputs").mkdir(exist_ok=True)


def export_components():
    raise RuntimeError("This entry redraws archived component values; use assets/Figure_2_components.csv.")


def plot(curves):
    parts = ("trend", "seasonal", "high_frequency")
    labels = ("Trend", "Seasonal / subannual", "High frequency")
    colors = ("#206088", "#087F6A", "#9B5115")
    models = curves["method"].drop_duplicates().tolist()
    with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig = plt.figure(figsize=(7.55, 5.55))
        grid = fig.add_gridspec(4, 4, height_ratios=(1.30, 1, 1, 1),
                               left=0.128, right=0.982, bottom=0.105, top=0.925,
                               hspace=0.46, wspace=0.12)
        raw = fig.add_subplot(grid[0, :])
        subset = curves.loc[curves["method"].eq(models[0])]
        raw.plot(subset["week"], subset["observed"], color="#222C37", lw=1.35)
        raw.set(ylabel="ILI visits (%)", title="Observed northern China ILI%, 2024",
                xlim=(1, 52), xticks=(1, 13, 26, 39, 52))
        raw.title.set_fontweight("bold")
        raw.yaxis.set_major_locator(MaxNLocator(nbins=3))
        raw.grid(axis="y", lw=0.45, color="#D5DCE2")
        raw.tick_params(direction="out", length=2.4, pad=2)

        for row, (part, label, color) in enumerate(zip(parts, labels, colors), 1):
            first = None
            ymin, ymax = curves[part].min(), curves[part].max()
            margin = 0.10 * (ymax - ymin)
            for col, method in enumerate(models):
                ax = fig.add_subplot(grid[row, col], sharey=first)
                if first is None:
                    first = ax
                    ax.set_ylabel(label, fontsize=8.5)
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
                sample = curves.loc[curves["method"].eq(method)]
                ax.plot(sample["week"], sample[part], lw=1.16, color=color)
                ax.set(xlim=(1, 52), ylim=(ymin-margin, ymax+margin), xticks=(1, 26, 52))
                ax.grid(axis="y", lw=0.45, color="#D5DCE2")
                ax.tick_params(direction="out", length=2.4, pad=2,
                               labelbottom=(row == 3), labelleft=(col == 0))
                if row == 1:
                    ax.set_title(method, fontsize=8.8, weight="bold")
                if part != "trend" and ymin < 0 < ymax:
                    ax.axhline(0, color="#AAB4BE", lw=0.55, zorder=0)
        fig.supxlabel("Surveillance week in 2024", y=0.030, fontsize=9)
        fig.text(0.02, 0.39, "Component level (percentage points)",
                 ha="center", va="center", rotation=90, fontsize=8.5, color="#445363")
        fig.savefig(STAGING / "outputs/Figure_2_components.pdf")
        fig.savefig(STAGING / "outputs/Figure_2_components.png", dpi=220)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-data", action="store_true",
                        help="Recalculate the curves from the original 2024 study input.")
    args = parser.parse_args()
    data_file = STAGING / "assets/Figure_2_components.csv"
    if args.rebuild_data:
        curves = export_components()
        curves.to_csv(data_file, index=False)
    else:
        curves = pd.read_csv(data_file)
    plot(curves)


if __name__ == "__main__":
    main()

