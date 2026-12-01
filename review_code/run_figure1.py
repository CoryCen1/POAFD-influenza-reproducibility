"""Render Figure 1, a schematic of the revised forecasting protocol."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parent / "outputs"
EXTERNAL_COUNTRIES = "Mexico and Canada"
INK = "#182433"
MUTED = "#4A5966"
EDGE = "#C8D2DC"
ACCENT = ["#285B83", "#007D78", "#70488B", "#995719"]
FILL = ["#E8F0F7", "#E6F3F0", "#F2ECF7", "#F6EFE7"]


def box(ax, x, y, w, h, fill, edge=EDGE, linewidth=0.7):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.11",
        facecolor=fill, edgecolor=edge, linewidth=linewidth))


def text(ax, x, y, value, *, size=8.4, weight="normal", color=INK, ha="left"):
    ax.text(x, y, value, fontsize=size, weight=weight, color=color, ha=ha,
            va="center", fontfamily="DejaVu Sans")


def card(ax, x, y, i, title):
    box(ax, x, y, 3.55, 2.04, "#FBFCFD", EDGE)
    label_x, label_y = x + 0.16, y + 1.68
    box(ax, label_x, label_y, 0.26, 0.24, ACCENT[i], ACCENT[i])
    text(ax, label_x + 0.13, label_y + 0.12, "abcd"[i],
         size=8, weight="bold", color="white", ha="center")
    text(ax, x + 0.49, label_y + 0.12, title, size=10.8, weight="bold")


def row(ax, x, y, i, left, right, *, width=3.23, size=8.1):
    box(ax, x, y, width, 0.38, FILL[i], "none")
    text(ax, x + 0.12, y + 0.19, left, size=size, weight="bold", color=ACCENT[i])
    text(ax, x + 1.00, y + 0.19, right, size=size)


def flow(ax, x1, x2, y):
    ax.add_patch(FancyArrowPatch(
        (x1, y), (x2, y), arrowstyle="-|>", mutation_scale=9,
        linewidth=1.1, color="#728392", shrinkA=0, shrinkB=0))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig = plt.figure(figsize=(7.78, 4.66), facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set(xlim=(0, 7.78), ylim=(0, 4.66))
        ax.axis("off")
        xl, xr, ytop, ybot = 0.12, 4.10, 2.46, 0.15
        card(ax, xl, ytop, 0, "Surveillance series")
        card(ax, xr, ytop, 1, "Chronological evaluation")
        card(ax, xl, ybot, 2, "POAFD representation")
        card(ax, xr, ybot, 3, "China forecast comparison")

        row(ax, xl + 0.16, ytop + 1.08, 0, "Primary", "Northern and southern China ILI%")
        row(ax, xl + 0.16, ytop + 0.62, 0, "External", "Mexico and Canada")
        text(ax, xl + 0.28, ytop + 0.30, "External outcome: influenza positivity",
             size=8.1, color=MUTED)

        row(ax, xr + 0.16, ytop + 1.08, 1, "Split", "Train, validate and test by target year")
        row(ax, xr + 0.16, ytop + 0.62, 1, "Input", "52 observed weeks through origin  $t$")
        text(ax, xr + 0.28, ytop + 0.30, "Predict next-week change  $y_{t+1}-y_t$",
             size=8.1, color=MUTED)

        row(ax, xl + 0.16, ybot + 1.08, 2, "Group", "Trend, seasonal and high frequency")
        row(ax, xl + 0.16, ybot + 0.62, 2, "Describe", "Instantaneous frequency and energy")
        text(ax, xl + 0.28, ybot + 0.30, "Output: 52 weeks × 6 input channels",
             size=8.1, color=MUTED)

        row(ax, xr + 0.16, ybot + 1.08, 3, "Fitted", "IF+Energy, Energy-only, RawTransformer", size=7.5)
        row(ax, xr + 0.16, ybot + 0.62, 3, "Reference", "Persistence and Lag52")
        text(ax, xr + 0.28, ybot + 0.30, "Score reconstructed levels at matched weeks",
             size=8.1, color=MUTED)

        flow(ax, xl + 3.61, xr - 0.05, ytop + 1.02)
        flow(ax, xl + 3.61, xr - 0.05, ybot + 1.02)
        ax.plot((5.875, 5.875, 1.895), (ytop, 2.32, 2.32),
                color="#728392", lw=1.05)
        ax.add_patch(FancyArrowPatch(
            (1.895, 2.32), (1.895, ybot + 2.055), arrowstyle="-|>",
            mutation_scale=8, linewidth=1.05, color="#728392"))
        fig.savefig(OUT / "Figure_1_workflow.pdf")
        fig.savefig(OUT / "Figure_1_workflow.png", dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-countries", nargs="+", default=["Mexico", "Canada"])
    args = parser.parse_args()
    EXTERNAL_COUNTRIES = " and ".join(args.external_countries)
    main()

