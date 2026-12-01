# -*- coding: utf-8 -*-
"""
Create 2024 decomposition comparison figures for Overleaf material.

Methods compared (fair grouping protocol):
  1. POAFD — up to 35 atoms (POAFD_N_RAW)
  2. Wavelet — 35 Haar wavelet-packet leaf components
  3. EMD — up to 35 IMFs
  4. VMD — K=35 modes
  All non-POAFD methods map components to Trend / Seasonal / High via the same
  POAFD frequency thresholds (0.8 / 1.5 / 4.0 cycles/year).

Outputs:
  review_code/outputs/decomposition/
"""

from __future__ import annotations
from pathlib import Path

import os
import warnings
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import fft, signal
from scipy.interpolate import CubicSpline
from vmdpy import VMD  # type: ignore[reportMissingImports]

import POAFD_2024_ILI_example_overleaf as poafd_example
import figure_style_sci as sci

warnings.filterwarnings("ignore")

RAW_FILE_PATH = str(Path(__file__).resolve().parents[2] / 'assets/historical_rawdata.xlsx')
OUT_DIR = str(Path(__file__).resolve().parents[2] / 'outputs/decomposition')

REGIONS = ["ILI% N", "ILI% S"]
SLUG_MAP = {"ILI% N": "ILI_N", "ILI% S": "ILI_S"}
FS = 52
N_COMPONENTS = int(poafd_example.POAFD_N_RAW)  # 35 — aligned with POAFD Kmax

# Short labels for figures / barplots (aligned with manuscript wording)
METHOD_ORDER = ["POAFD", "Wavelet", "EMD", "VMD"]
METHOD_KEY_FROM_RESULT = {
    "POAFD code method": "POAFD",
    "Wavelet (Haar WPD)": "Wavelet",
    "EMD": "EMD",
    "VMD": "VMD",
}

# FFT peak detection on aggregated seasonal curves (N=52 => 1 cyc/week resolution).
SEASONAL_FFT_FMIN = poafd_example.FREQ_TREND_MAX
SEASONAL_FFT_FMAX = poafd_example.FREQ_SUBANNUAL_MAX
PEAK_HEIGHT_RATIO = 0.15
PEAK_PROMINENCE_RATIO = 0.10
PEAK_MIN_DISTANCE_BINS = 1
METHOD_COLORS = sci.METHOD_COLORS
FREQ_BIN_LABELS = {
    1.0: "annual\n(1 cyc/yr)",
    2.0: "semi-annual\n(2 cyc/yr)",
    3.0: "tri-annual\n(3 cyc/yr)",
    4.0: "quad-annual\n(4 cyc/yr)",
}
FIGURE_EXPORT_DPI = sci.DEFAULT_DPI


def freq_axis_label(f: float) -> str:
    return f"{f:.0f} cyc/yr"


def save_figure_bundle(fig: plt.Figure, save_base: str, dpi: int = FIGURE_EXPORT_DPI) -> None:
    sci.save_figure_bundle(fig, save_base, dpi=dpi)


@dataclass
class DecompResult:
    method: str
    trend: np.ndarray
    seasonal: np.ndarray
    high: np.ndarray
    reconstruction: np.ndarray
    residual: np.ndarray
    info: str

    @property
    def rmse(self) -> float:
        return float(np.sqrt(np.mean(self.residual**2)))

    @property
    def max_abs_residual(self) -> float:
        return float(np.max(np.abs(self.residual)))


def dominant_freq(x: np.ndarray, fs: int = FS) -> float:
    x = np.asarray(x, dtype=float)
    if len(x) < 4 or np.allclose(x, x[0]):
        return 0.0
    yf = fft.fft(x - np.mean(x))
    xf = fft.fftfreq(len(x), 1 / fs)
    pos = xf > 0
    amps = np.abs(yf[pos])
    if amps.size == 0:
        return 0.0
    return float(xf[pos][np.argmax(amps)])


def group_components_by_frequency(components: list[np.ndarray], baseline: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Map each component to T/S/H using POAFD frequency bands (shared_poafd_config)."""
    n = len(components[0]) if components else len(baseline or [])
    trend = np.zeros(n, dtype=float)
    seasonal = np.zeros(n, dtype=float)
    high = np.zeros(n, dtype=float)
    counts = {"trend": 0, "seasonal": 0, "high": 0}

    if baseline is not None:
        trend += np.asarray(baseline, dtype=float)
        counts["trend"] += 1

    for comp in components:
        comp = np.asarray(comp, dtype=float)
        fd = abs(dominant_freq(comp))
        if fd < poafd_example.FREQ_TREND_MAX:
            trend += comp
            counts["trend"] += 1
        elif fd <= poafd_example.FREQ_ANNUAL_MAX:
            seasonal += comp
            counts["seasonal"] += 1
        elif fd <= poafd_example.FREQ_SUBANNUAL_MAX:
            seasonal += comp
            counts["seasonal"] += 1
        else:
            high += comp
            counts["high"] += 1
    return trend, seasonal, high, counts


def poafd_decomposition(y: np.ndarray) -> DecompResult:
    d = poafd_example.poafd_decompose_window(y)
    recon = d["trend"] + d["seasonal"] + d["high"]
    return DecompResult(
        method="POAFD code method",
        trend=np.asarray(d["trend"], dtype=float),
        seasonal=np.asarray(d["seasonal"], dtype=float),
        high=np.asarray(d["high"], dtype=float),
        reconstruction=recon,
        residual=y - recon,
        info=f"K={d['idx_counts']['K']}, T/S/H={d['idx_counts']['n_T']}/{d['idx_counts']['n_S']}/{d['idx_counts']['n_H']}",
    )


def _haar_merge(approx: np.ndarray, detail: np.ndarray) -> np.ndarray:
    n = len(approx)
    out = np.empty(2 * n, dtype=float)
    out[0::2] = (approx + detail) / np.sqrt(2)
    out[1::2] = (approx - detail) / np.sqrt(2)
    return out


def _haar_split(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(data) % 2:
        data = np.r_[data, data[-1]]
    approx = (data[0::2] + data[1::2]) / np.sqrt(2)
    detail = (data[0::2] - data[1::2]) / np.sqrt(2)
    return approx, detail


def _wpd_leaf_paths(level: int) -> list[str]:
    if level <= 0:
        return [""]
    paths: list[str] = []
    for child in _wpd_leaf_paths(level - 1):
        paths.append(child + "a")
        paths.append(child + "d")
    return paths


def _wpd_decompose_tree(y_pad: np.ndarray, level: int) -> dict[str, np.ndarray]:
    nodes: dict[str, np.ndarray] = {"": y_pad.astype(float).copy()}

    def _split(path: str, depth: int) -> None:
        if depth == 0:
            return
        approx, detail = _haar_split(nodes[path])
        nodes[path + "a"] = approx
        nodes[path + "d"] = detail
        _split(path + "a", depth - 1)
        _split(path + "d", depth - 1)

    _split("", level)
    return nodes


def _wpd_reconstruct_leaf(nodes: dict[str, np.ndarray], active_path: str, level: int) -> np.ndarray:
    def _rec(path: str, depth: int) -> np.ndarray:
        if depth == 0:
            ref = nodes[path]
            return ref.copy() if path == active_path else np.zeros_like(ref)
        ca = _rec(path + "a", depth - 1)
        cd = _rec(path + "d", depth - 1)
        return _haar_merge(ca, cd)

    return _rec("", level)


def wavelet_packet_components(y: np.ndarray, n_components: int = N_COMPONENTS) -> list[np.ndarray]:
    """Haar wavelet-packet leaf reconstructions (target n_components, default 35)."""
    y = np.asarray(y, dtype=float)
    n_orig = len(y)
    leaf_target = 1
    while leaf_target < n_components:
        leaf_target *= 2
    pad_len = max(n_orig, leaf_target)
    p2 = 1
    while p2 < pad_len:
        p2 *= 2
    pad_len = p2
    y_pad = np.full(pad_len, y[-1] if n_orig else 0.0)
    y_pad[:n_orig] = y

    level = int(round(np.log2(pad_len)))
    nodes = _wpd_decompose_tree(y_pad, level)
    paths = _wpd_leaf_paths(level)[:n_components]
    components = [_wpd_reconstruct_leaf(nodes, p, level)[:n_orig] for p in paths]
    while len(components) < n_components:
        components.append(np.zeros(n_orig, dtype=float))
    return components[:n_components]


def haar_dwt_components(y: np.ndarray, level: int = 3) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return approximation and same-length detail reconstructions from a Haar DWT."""
    y = np.asarray(y, dtype=float)
    n_orig = len(y)
    coeffs: list[np.ndarray] = []
    lengths = [n_orig]
    current = y.copy()

    for _ in range(level):
        if len(current) % 2:
            current = np.r_[current, current[-1]]
        lengths.append(len(current) // 2)
        approx = (current[0::2] + current[1::2]) / np.sqrt(2)
        detail = (current[0::2] - current[1::2]) / np.sqrt(2)
        coeffs.append(detail)
        current = approx

    def reconstruct(approx: np.ndarray | None, detail_list: list[np.ndarray | None]) -> np.ndarray:
        cur = np.zeros_like(current) if approx is None else approx.copy()
        for lev in range(level - 1, -1, -1):
            det = np.zeros_like(coeffs[lev]) if detail_list[lev] is None else detail_list[lev]
            out = np.empty(cur.size * 2, dtype=float)
            out[0::2] = (cur + det) / np.sqrt(2)
            out[1::2] = (cur - det) / np.sqrt(2)
            cur = out[: lengths[lev]]
        return cur[:n_orig]

    approx_rec = reconstruct(current, [None] * level)
    detail_recs = []
    for i in range(level):
        detail_list: list[np.ndarray | None] = [None] * level
        detail_list[i] = coeffs[i]
        detail_recs.append(reconstruct(None, detail_list))
    return approx_rec, detail_recs


def wavelet_decomposition(y: np.ndarray, n_components: int = N_COMPONENTS) -> DecompResult:
    components = wavelet_packet_components(y, n_components=n_components)
    trend, seasonal, high, counts = group_components_by_frequency(components)
    recon = trend + seasonal + high
    return DecompResult(
        method="Wavelet (Haar WPD)",
        trend=trend,
        seasonal=seasonal,
        high=high,
        reconstruction=recon,
        residual=y - recon,
        info=f"components={len(components)}, T/S/H={counts['trend']}/{counts['seasonal']}/{counts['high']}",
    )


def extrema_count(x: np.ndarray) -> int:
    maxima = signal.argrelextrema(x, np.greater)[0]
    minima = signal.argrelextrema(x, np.less)[0]
    return int(len(maxima) + len(minima))


def envelope_spline(x: np.ndarray, extrema_idx: np.ndarray, n: int) -> np.ndarray:
    pts = np.unique(np.r_[0, extrema_idx, n - 1])
    if len(pts) < 2:
        return np.full(n, float(np.mean(x)))
    if len(pts) < 4:
        return np.interp(np.arange(n), pts, x[pts])
    return CubicSpline(pts, x[pts], bc_type="natural")(np.arange(n))


def extract_imf(residue: np.ndarray, max_sift: int = 50, tol: float = 0.05) -> np.ndarray:
    h = residue.astype(float).copy()
    n = len(h)
    for _ in range(max_sift):
        maxima = signal.argrelextrema(h, np.greater)[0]
        minima = signal.argrelextrema(h, np.less)[0]
        if len(maxima) + len(minima) < 2:
            break
        upper = envelope_spline(h, maxima, n)
        lower = envelope_spline(h, minima, n)
        mean_env = 0.5 * (upper + lower)
        new_h = h - mean_env
        denom = np.sum(h**2) + 1e-12
        sd = float(np.sum((h - new_h) ** 2) / denom)
        h = new_h
        zero_crossings = np.sum(np.diff(np.signbit(h)) != 0)
        if abs(extrema_count(h) - zero_crossings) <= 1 and sd < tol:
            break
    return h


def emd_decomposition(y: np.ndarray, max_imfs: int = N_COMPONENTS) -> DecompResult:
    residue = y.astype(float).copy()
    imfs: list[np.ndarray] = []
    for _ in range(max_imfs):
        if extrema_count(residue) < 2:
            break
        imf = extract_imf(residue)
        if np.allclose(imf, 0):
            break
        imfs.append(imf)
        residue = residue - imf
        if extrema_count(residue) < 2:
            break
    trend, seasonal, high, counts = group_components_by_frequency(imfs, baseline=residue)
    recon = trend + seasonal + high
    return DecompResult(
        method="EMD",
        trend=trend,
        seasonal=seasonal,
        high=high,
        reconstruction=recon,
        residual=y - recon,
        info=f"IMFs={len(imfs)} (max={max_imfs}), T/S/H={counts['trend']}/{counts['seasonal']}/{counts['high']}",
    )


def vmd_decomposition(y: np.ndarray, k: int = N_COMPONENTS) -> DecompResult:
    y = y.astype(float)
    mean_y = float(np.mean(y))
    centered = y - mean_y
    modes, _, _omega = VMD(centered, alpha=2000, tau=0, K=k, DC=0, init=1, tol=1e-7)
    modes = np.asarray(modes, dtype=float)
    components = [modes[i] for i in range(modes.shape[0])]
    trend, seasonal, high, counts = group_components_by_frequency(components)
    trend = trend + mean_y
    recon = trend + seasonal + high
    return DecompResult(
        method="VMD",
        trend=trend,
        seasonal=seasonal,
        high=high,
        reconstruction=recon,
        residual=y - recon,
        info=f"K={k}, T/S/H={counts['trend']}/{counts['seasonal']}/{counts['high']}",
    )


def plot_comparison(y: np.ndarray, weeks: np.ndarray, region: str, results: list[DecompResult], save_base: str) -> None:
    sci.configure_sci_style()
    n_rows = 5
    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=4,
        figsize=(7.2, 6.8),
        sharex=True,
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.16, right=0.99, top=0.90, bottom=0.08, wspace=0.16, hspace=0.22)

    method_titles = ["POAFD", "Wavelet", "EMD", "VMD"]
    row_titles = [
        "Original",
        "Trend / low frequency",
        "Seasonal / mid frequency",
        "High frequency",
        "Residual",
    ]
    row_color_keys = ["original", "trend", "seasonal", "high", "residual"]
    row_colors = [sci.DECOMP_ROW_COLORS[k] for k in row_color_keys]

    for col, result in enumerate(results):
        axes[0, col].set_title(method_titles[col], fontsize=9, pad=6, color=sci.COLOR_INK)

        panel_values = [y, result.trend, result.seasonal, result.high, result.residual]

        for row in range(n_rows):
            ax = axes[row, col]
            sci.style_axes(ax, grid_axis="y")
            if row >= 3:
                ax.axhline(0.0, color=sci.COLOR_GRID, lw=0.9, zorder=0)

            ax.plot(
                weeks,
                panel_values[row],
                color=row_colors[row],
                lw=1.5 if row == 0 else 1.3,
                solid_capstyle="round",
            )

            if row == n_rows - 1:
                ax.text(
                    0.97,
                    0.92,
                    f"RMSE={result.rmse:.3f}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=7,
                    color=sci.COLOR_MUTED,
                )

            if col == 0:
                ax.set_ylabel("ILI%", fontsize=8.5)
            if row < n_rows - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Week of 2024", fontsize=8.5)

    for row, title in enumerate(row_titles):
        pos = axes[row, 0].get_position()
        y_mid = 0.5 * (pos.y0 + pos.y1)
        fig.text(0.02, y_mid, title, fontsize=8.5, ha="left", va="center", color=sci.COLOR_INK)

    fig.suptitle(
        f"2024 decomposition comparison for {region}",
        fontsize=10.5,
        y=0.98,
        color=sci.COLOR_INK,
    )
    save_figure_bundle(fig, save_base)
    plt.close(fig)


def seasonal_fft_spectrum(seasonal: np.ndarray, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    """Magnitude spectrum of mean-centered aggregated seasonal signal (positive freqs)."""
    x = np.asarray(seasonal, dtype=float) - float(np.mean(seasonal))
    yf = fft.fft(x)
    xf = fft.fftfreq(len(x), 1 / fs)
    pos = xf > 0
    return xf[pos].astype(float), np.abs(yf[pos]).astype(float)


def find_seasonal_spectrum_peaks(
    freqs: np.ndarray,
    amps: np.ndarray,
    fmin: float = SEASONAL_FFT_FMIN,
    fmax: float = SEASONAL_FFT_FMAX,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Detect significant peaks in the seasonal frequency band."""
    band = (freqs > fmin) & (freqs <= fmax)
    freqs_b = freqs[band]
    amps_b = amps[band]
    if amps_b.size == 0 or np.max(amps_b) <= 0:
        return np.array([], dtype=float), np.array([], dtype=float), {
            "n_peaks": 0,
            "dominant_freq": np.nan,
            "band_max_amp": 0.0,
        }

    amp_ref = float(np.max(amps_b))
    peak_idx, props = signal.find_peaks(
        amps_b,
        height=PEAK_HEIGHT_RATIO * amp_ref,
        prominence=PEAK_PROMINENCE_RATIO * amp_ref,
        distance=PEAK_MIN_DISTANCE_BINS,
    )
    peak_freqs = freqs_b[peak_idx]
    peak_amps = amps_b[peak_idx]
    prominences = props.get("prominences", np.zeros_like(peak_amps))
    meta = {
        "n_peaks": int(len(peak_freqs)),
        "dominant_freq": float(peak_freqs[np.argmax(peak_amps)]) if len(peak_freqs) else np.nan,
        "band_max_amp": amp_ref,
        "prominences": prominences,
    }
    return peak_freqs, peak_amps, meta


def analyze_aggregated_seasonal_fft(
    region: str,
    results: list[DecompResult],
) -> tuple[list[dict], list[dict]]:
    """FFT peak analysis on one aggregated seasonal curve per method."""
    peak_rows: list[dict] = []
    summary_rows: list[dict] = []

    for result in results:
        method_short = METHOD_KEY_FROM_RESULT[result.method]
        freqs, amps = seasonal_fft_spectrum(result.seasonal)
        peak_freqs, peak_amps, meta = find_seasonal_spectrum_peaks(freqs, amps)
        prominences = meta.get("prominences", np.zeros_like(peak_amps))

        order = np.argsort(-peak_amps) if len(peak_amps) else np.array([], dtype=int)
        for rank, idx in enumerate(order, start=1):
            peak_rows.append(
                {
                    "region": region,
                    "year": 2024,
                    "method": result.method,
                    "method_short": method_short,
                    "peak_rank": rank,
                    "freq_cyc_per_week": float(peak_freqs[idx]),
                    "amplitude": float(peak_amps[idx]),
                    "prominence": float(prominences[idx]) if len(prominences) else np.nan,
                    "height_ratio": float(peak_amps[idx] / meta["band_max_amp"]) if meta["band_max_amp"] else np.nan,
                }
            )

        summary_rows.append(
            {
                "region": region,
                "year": 2024,
                "method": result.method,
                "method_short": method_short,
                "n_peaks": meta["n_peaks"],
                "peak_freqs_cyc_per_week": ",".join(f"{f:.1f}" for f in np.sort(peak_freqs)),
                "dominant_freq_cyc_per_week": meta["dominant_freq"],
                "seasonal_std": float(np.std(result.seasonal)),
                "fft_band_max_amp": meta["band_max_amp"],
                "peak_height_ratio_threshold": PEAK_HEIGHT_RATIO,
                "peak_prominence_ratio_threshold": PEAK_PROMINENCE_RATIO,
            }
        )

    return peak_rows, summary_rows


def _seasonal_band_spectrum(result: DecompResult) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    method_short = METHOD_KEY_FROM_RESULT[result.method]
    freqs, amps = seasonal_fft_spectrum(result.seasonal)
    peak_freqs, peak_amps, meta = find_seasonal_spectrum_peaks(freqs, amps)
    band = (freqs > SEASONAL_FFT_FMIN) & (freqs <= SEASONAL_FFT_FMAX)
    meta = {**meta, "method_short": method_short}
    return freqs[band], amps[band], peak_freqs, peak_amps, meta


def _annotate_fft_points(ax, freqs_b: np.ndarray, amps_b: np.ndarray, peak_freqs: np.ndarray, color: str) -> None:
    peak_set = set(np.round(peak_freqs, 6))
    for f, a in zip(freqs_b, amps_b):
        is_peak = round(float(f), 6) in peak_set
        ax.plot(
            f,
            a,
            "o",
            color=sci.COLOR_INK if is_peak else color,
            ms=5.5 if is_peak else 4.5,
            mew=0.6 if is_peak else 0.0,
            zorder=5,
        )


def plot_seasonal_fft_spectrum(
    region: str,
    results: list[DecompResult],
    save_base: str,
) -> None:
    """Four-panel FFT spectrum of aggregated seasonal curves (one panel per method)."""
    sci.configure_sci_style()
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.2), constrained_layout=True)
    axes_flat = axes.ravel()

    for ax, result in zip(axes_flat, results):
        freqs_b, amps_b, peak_freqs, _, meta = _seasonal_band_spectrum(result)
        color = METHOD_COLORS[meta["method_short"]]
        ax.fill_between(freqs_b, amps_b, alpha=0.10, color=color, zorder=1)
        ax.plot(freqs_b, amps_b, color=color, lw=1.6, marker="o", ms=4.5, zorder=3)
        _annotate_fft_points(ax, freqs_b, amps_b, peak_freqs, color)
        sci.style_axes(ax, grid_axis="y")
        ax.set_title(f"{meta['method_short']}", fontsize=9)
        ax.set_xlabel("Frequency (cycles/year)")
        ax.set_ylabel("|FFT| amplitude")
        ax.set_xticks(freqs_b)
        ax.set_xticklabels([freq_axis_label(f) for f in freqs_b])
        ax.set_xlim(SEASONAL_FFT_FMIN, SEASONAL_FFT_FMAX + 0.15)

    fig.suptitle(f"Seasonal-band FFT amplitude — {region}", fontsize=10, y=1.02)
    save_figure_bundle(fig, save_base)
    plt.close(fig)


def plot_seasonal_fft_overlay(region: str, results: list[DecompResult], save_base: str) -> None:
    """Overlay all methods on one axes (absolute + normalized insets)."""
    sci.configure_sci_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)

    for ax, normalize in zip(axes, [False, True]):
        for result in results:
            freqs_b, amps_b, peak_freqs, _, meta = _seasonal_band_spectrum(result)
            method_short = meta["method_short"]
            color = METHOD_COLORS[method_short]
            yplot = amps_b / np.max(amps_b) if normalize and np.max(amps_b) > 0 else amps_b
            ax.plot(
                freqs_b,
                yplot,
                color=color,
                lw=1.6,
                marker="o",
                ms=4.5,
                label=method_short,
                zorder=3,
            )
            if len(peak_freqs):
                peak_mask = np.isin(np.round(freqs_b, 6), np.round(peak_freqs, 6))
                ax.scatter(
                    freqs_b[peak_mask],
                    yplot[peak_mask],
                    s=28,
                    c=sci.COLOR_INK,
                    zorder=4,
                    edgecolors="white",
                    linewidths=0.5,
                )

        ax.set_xticks(freqs_b)
        ax.set_xticklabels([freq_axis_label(f) for f in freqs_b])
        ax.set_xlabel("Frequency (cycles/year)")
        ax.set_ylabel("Normalized |FFT| amplitude" if normalize else "|FFT| amplitude")
        ax.set_title("Normalized" if normalize else "Absolute amplitude", fontsize=9)
        sci.style_axes(ax, grid_axis="y")
        sci.style_legend(ax)
        ax.set_xlim(SEASONAL_FFT_FMIN, SEASONAL_FFT_FMAX + 0.15)

    fig.suptitle(f"Seasonal-band FFT amplitude profile — {region}", fontsize=10, y=1.03)
    save_figure_bundle(fig, save_base)
    plt.close(fig)


def plot_seasonal_fft_energy_bars(region: str, results: list[DecompResult], save_base: str) -> None:
    """Grouped bar chart: |FFT| amplitude at integer seasonal frequencies."""
    sci.configure_sci_style()
    freqs_ref = None
    amp_matrix = []
    labels = []
    for result in results:
        freqs_b, amps_b, _, _, meta = _seasonal_band_spectrum(result)
        if freqs_ref is None:
            freqs_ref = freqs_b
        amp_matrix.append(amps_b)
        labels.append(meta["method_short"])

    amp_matrix = np.asarray(amp_matrix, dtype=float)
    n_methods, n_freqs = amp_matrix.shape
    x = np.arange(n_freqs, dtype=float)
    width = 0.17
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2) * width

    fig, ax = plt.subplots(figsize=(6.6, 3.2), constrained_layout=True)
    for i, (label, offset) in enumerate(zip(labels, offsets)):
        color = METHOD_COLORS[label]
        ax.bar(
            x + offset,
            amp_matrix[i],
            width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([FREQ_BIN_LABELS.get(float(f), freq_axis_label(f)) for f in freqs_ref], fontsize=8)
    ax.set_ylabel("|FFT| amplitude")
    ax.set_title(f"Seasonal-band FFT amplitude — {region}", fontsize=9.5)
    sci.style_axes(ax, grid_axis="y")
    sci.style_legend(ax, ncol=2)
    save_figure_bundle(fig, save_base)
    plt.close(fig)


def plot_seasonal_fft_heatmap(
    seasonal_results_by_region: dict[str, list[DecompResult]],
    save_base: str,
) -> None:
    """Heatmap of normalized seasonal-band FFT amplitude share."""
    sci.configure_sci_style()
    rows = []
    row_labels = []
    col_labels = None

    for region in REGIONS:
        for result in seasonal_results_by_region[region]:
            freqs_b, amps_b, _, _, meta = _seasonal_band_spectrum(result)
            norm = amps_b / np.sum(amps_b) if np.sum(amps_b) > 0 else amps_b
            rows.append(norm)
            row_labels.append(f"{region} · {meta['method_short']}")
            if col_labels is None:
                col_labels = [freq_axis_label(f) for f in freqs_b]

    mat = np.asarray(rows, dtype=float)
    vmax = float(np.max(mat)) if mat.size else 1.0
    fig, ax = plt.subplots(figsize=(5.2, 4.8), constrained_layout=True)
    im = ax.imshow(mat, aspect="auto", cmap=sci.HEATMAP_CMAP, vmin=0.0, vmax=vmax)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=8)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7.5)
    ax.set_title("Seasonal-band FFT amplitude share", fontsize=9.5)
    ax.tick_params(top=False, bottom=True, left=True, right=False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j,
                i,
                f"{mat[i, j]:.0%}",
                ha="center",
                va="center",
                fontsize=7.5,
                color=sci.heatmap_text_color(mat[i, j], vmax),
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label("Normalized amplitude share within seasonal band", fontsize=8)
    cbar.outline.set_visible(False)
    save_figure_bundle(fig, save_base)
    plt.close(fig)


def plot_seasonal_fft_overlay_combined(
    seasonal_results_by_region: dict[str, list[DecompResult]],
    save_base: str,
) -> None:
    """2 rows (ILI% N, ILI% S) × 2 cols (absolute, normalized) seasonal-band FFT overlay."""
    sci.configure_sci_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), constrained_layout=True)
    panel_specs = [
        ("ILI% N", False),
        ("ILI% N", True),
        ("ILI% S", False),
        ("ILI% S", True),
    ]

    for ax, (region, normalize) in zip(axes.ravel(), panel_specs):
        results = seasonal_results_by_region[region]
        freqs_ref = None
        for result in results:
            freqs_b, amps_b, peak_freqs, _, meta = _seasonal_band_spectrum(result)
            freqs_ref = freqs_b
            method_short = meta["method_short"]
            color = METHOD_COLORS[method_short]
            yplot = amps_b / np.max(amps_b) if normalize and np.max(amps_b) > 0 else amps_b
            ax.plot(freqs_b, yplot, color=color, lw=1.6, marker="o", ms=4.5, label=method_short, zorder=3)
            if len(peak_freqs):
                peak_mask = np.isin(np.round(freqs_b, 6), np.round(peak_freqs, 6))
                ax.scatter(
                    freqs_b[peak_mask],
                    yplot[peak_mask],
                    s=28,
                    c=sci.COLOR_INK,
                    zorder=4,
                    edgecolors="white",
                    linewidths=0.5,
                )

        ax.set_xticks(freqs_ref)
        ax.set_xticklabels([freq_axis_label(f) for f in freqs_ref])
        ax.set_xlabel("Frequency (cycles/year)")
        ax.set_ylabel("Normalized |FFT| amplitude" if normalize else "|FFT| amplitude")
        panel_title = f"{region} · normalized" if normalize else f"{region} · absolute"
        ax.set_title(panel_title, fontsize=8.5)
        sci.style_axes(ax, grid_axis="y")
        if ax is axes[0, 1]:
            sci.style_legend(ax, loc="center left", ncol=1)
            leg = ax.get_legend()
            if leg is not None:
                leg.set_bbox_to_anchor((1.02, 0.5))
        ax.set_xlim(SEASONAL_FFT_FMIN, SEASONAL_FFT_FMAX + 0.15)

    fig.suptitle("Seasonal-band FFT amplitude profiles (2024)", fontsize=10, y=1.02)
    save_figure_bundle(fig, save_base)
    plt.close(fig)


def plot_decomposition_barplot(
    rmse_by_region: dict[str, dict[str, float]],
    save_base: str,
) -> None:
    """
    Grouped bar chart: reconstruction RMSE after mapping each method to unified T/S/H bands.

    Suggested figure caption (emphasis on adaptive vs fixed-scale decomposition):
    ``Decomposition reconstruction residual RMSE for the 2024 weekly ILI series (north vs south).
    POAFD adapts the basis to the signal; EMD adapts the number and shapes of IMFs; Haar wavelet
    uses fixed dyadic scales; VMD uses a fixed mode count ($K{=}3$). The contrast highlights
    adaptive versus fixed-scale decomposition structures under the same post-processing grouping.''
    """
    n_methods = len(METHOD_ORDER)
    x = np.arange(n_methods, dtype=float)
    width = 0.36
    rmse_n = np.array([rmse_by_region["ILI% N"][m] for m in METHOD_ORDER], dtype=float)
    rmse_s = np.array([rmse_by_region["ILI% S"][m] for m in METHOD_ORDER], dtype=float)

    fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
    bars_n = ax.bar(x - width / 2, rmse_n, width, label=r"ILI\% N", color="#1f77b4", edgecolor="#0d47a1", linewidth=0.6)
    bars_s = ax.bar(x + width / 2, rmse_s, width, label=r"ILI\% S", color="#ff7f0e", edgecolor="#c24100", linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(METHOD_ORDER, fontsize=11)
    ax.set_ylabel(r"Reconstruction RMSE (RMSE of $y-\hat{y}$)", fontsize=10)
    ax.set_title(
        "2024 decomposition comparison — adaptive vs fixed-scale methods",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, axis="y", ls="--", alpha=0.35)

    ymax = float(np.max(np.r_[rmse_n, rmse_s]) * 1.12)
    ax.set_ylim(0.0, max(ymax, 1e-6))

    caption_note = (
        f"All methods use {N_COMPONENTS} components mapped to T/S/H via POAFD frequency bands "
        f"(<{poafd_example.FREQ_TREND_MAX}, ≤{poafd_example.FREQ_SUBANNUAL_MAX}, else high)"
    )
    fig.text(0.5, -0.02, caption_note, ha="center", fontsize=9, style="italic", color="#444444")

    def _annotate(bars):
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    _annotate(bars_n)
    _annotate(bars_s)

    fig.savefig(save_base + ".png", dpi=300, bbox_inches="tight", pad_inches=0.22)
    fig.savefig(save_base + ".pdf", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_excel(RAW_FILE_PATH).sort_values(["year", "week"]).reset_index(drop=True)
    sub = df[df["year"].eq(2024)].sort_values("week").reset_index(drop=True)
    if len(sub) != 52:
        raise ValueError(f"Expected 52 weeks for 2024, found {len(sub)}")

    manifest_rows = []
    summary_rows = []
    seasonal_fft_peak_rows: list[dict] = []
    seasonal_fft_summary_rows: list[dict] = []
    seasonal_results_by_region: dict[str, list[DecompResult]] = {}
    rmse_by_region: dict[str, dict[str, float]] = {r: {} for r in REGIONS}

    for region in REGIONS:
        y = sub[region].to_numpy(dtype=float)
        weeks = sub["week"].to_numpy(dtype=int)
        slug = SLUG_MAP[region]
        print(f"[RUN] {region} 2024 decomposition comparison")

        results = [
            poafd_decomposition(y),
            wavelet_decomposition(y),
            emd_decomposition(y),
            vmd_decomposition(y),
        ]

        save_base = os.path.join(OUT_DIR, f"decomposition_comparison_2024_{slug}")
        plot_comparison(y, weeks, region, results, save_base)
        manifest_rows.append(
            {
                "region": region,
                "year": 2024,
                "png": save_base + ".png",
                "pdf": save_base + ".pdf",
            }
        )
        for result in results:
            key = METHOD_KEY_FROM_RESULT.get(result.method)
            if key is None:
                raise KeyError(f"Unknown method label for barplot: {result.method!r}")
            rmse_by_region[region][key] = result.rmse
            summary_rows.append(
                {
                    "region": region,
                    "year": 2024,
                    "method": result.method,
                    "method_short": key,
                    "reconstruction_rmse": result.rmse,
                    "max_abs_residual": result.max_abs_residual,
                    "info": result.info,
                }
            )
        print(f"  -> {save_base}.png")

        seasonal_results_by_region[region] = results

        peak_rows, fft_summary_rows = analyze_aggregated_seasonal_fft(region, results)
        seasonal_fft_peak_rows.extend(peak_rows)
        seasonal_fft_summary_rows.extend(fft_summary_rows)

        fft_base = os.path.join(OUT_DIR, f"seasonal_fft_spectrum_2024_{slug}")
        plot_seasonal_fft_spectrum(region, results, fft_base)
        manifest_rows.append({"region": region, "year": 2024, "png": fft_base + ".png", "pdf": fft_base + ".pdf"})
        print(f"  -> {fft_base}.png")

        overlay_base = os.path.join(OUT_DIR, f"seasonal_fft_overlay_2024_{slug}")
        plot_seasonal_fft_overlay(region, results, overlay_base)
        manifest_rows.append({"region": region, "year": 2024, "png": overlay_base + ".png", "pdf": overlay_base + ".pdf"})
        print(f"  -> {overlay_base}.png")

        bars_base = os.path.join(OUT_DIR, f"seasonal_fft_energy_bars_2024_{slug}")
        plot_seasonal_fft_energy_bars(region, results, bars_base)
        manifest_rows.append({"region": region, "year": 2024, "png": bars_base + ".png", "pdf": bars_base + ".pdf"})
        print(f"  -> {bars_base}.png")

    bar_base = os.path.join(OUT_DIR, "decomposition_comparison_barplot_2024")
    plot_decomposition_barplot(rmse_by_region, bar_base)
    manifest_rows.append(
        {
            "region": "ILI% N + ILI% S",
            "year": 2024,
            "png": bar_base + ".png",
            "pdf": bar_base + ".pdf",
        }
    )
    print(f"  -> {bar_base}.png")

    heatmap_base = os.path.join(OUT_DIR, "seasonal_fft_heatmap_2024")
    plot_seasonal_fft_heatmap(seasonal_results_by_region, heatmap_base)
    manifest_rows.append(
        {
            "region": "ILI% N + ILI% S",
            "year": 2024,
            "png": heatmap_base + ".png",
            "pdf": heatmap_base + ".pdf",
        }
    )
    print(f"  -> {heatmap_base}.png")

    pd.DataFrame(manifest_rows).to_csv(os.path.join(OUT_DIR, "manifest.csv"), index=False)
    pd.DataFrame(summary_rows).to_csv(os.path.join(OUT_DIR, "decomposition_summary.csv"), index=False)
    pd.DataFrame(seasonal_fft_peak_rows).to_csv(
        os.path.join(OUT_DIR, "seasonal_fft_peaks_2024.csv"), index=False
    )
    pd.DataFrame(seasonal_fft_summary_rows).to_csv(
        os.path.join(OUT_DIR, "seasonal_fft_peak_summary_2024.csv"), index=False
    )
    print(f"[DONE] outputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
