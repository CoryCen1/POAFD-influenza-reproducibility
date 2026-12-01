# -*- coding: utf-8 -*-
"""
POAFD multi-panel ILI figures for Overleaf (same POAFD + freq bands as
Compare_rolling_IF_energy_TrainValCheck.py).

For each region (ILI% N / ILI% S) and each segment, writes **one** tall figure with
**6** rows (shared time axis):

  1) Original ILI%
  2) Trend T (linear baseline + low–freq POAFD)
  3) Seasonal S
  4) High-frequency H
  5) Original vs T+S+H overlay
  6) Residual (original − (T+S+H))

Segments (each → one PNG + one PDF):
  - 2022, 2023, 2024 (single calendar years, 52 weeks each in this dataset)
  - 2011–2024 contiguous weekly series (all rows with 2011 ≤ year ≤ 2024)

Outputs: review_code/outputs/decomposition/
Files: POAFD_{ILI_N|ILI_S}_{segment}_sixpanel.png/pdf
"""

from __future__ import annotations
from pathlib import Path

import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import fft

warnings.filterwarnings("ignore")

RAW_FILE_PATH = str(Path(__file__).resolve().parents[2] / 'assets/historical_rawdata.xlsx')
SEQ_LEN_REF = 52  # weekly sampling rate for dom-freq labelling (matches training script)

POAFD_N_RAW = 35
POAFD_TOL = 1e-7
POAFD_DIST = 0.05
POAFD_R = 0.85
FREQ_TREND_MAX = 0.8
FREQ_ANNUAL_MAX = 1.5
FREQ_SUBANNUAL_MAX = 4.0
FS = 52
AMP_EPS = 1e-8
IF_CLIP_ABS_MAX = FS / 2.0
IF_SMOOTH_WIN = 3

MIN_POAFD_LEN = 8

OUT_ROOT = str(Path(__file__).resolve().parents[2] / 'outputs')
OUT_DIR = str(Path(__file__).resolve().parents[2] / 'outputs/decomposition')

REGIONS = ["ILI% N", "ILI% S"]
SLUG_MAP = {"ILI% N": "ILI_N", "ILI% S": "ILI_S"}

# (file_tag, year_low, year_high) — year_high None ⇒ single year == year_low
SEGMENTS: list[tuple[str, int, int | None]] = [
    ("2022", 2022, None),
    ("2023", 2023, None),
    ("2024", 2024, None),
    ("2011_2024", 2011, 2024),
]


def moving_avg(x, win):
    if win is None or win <= 1:
        return np.asarray(x, float)
    x = np.asarray(x, float)
    xpad = np.pad(x, (win // 2, win - 1 - win // 2), mode="edge")
    return np.convolve(xpad, np.ones(win) / win, mode="valid")


def get_dom_freq(data, fs=52):
    data = np.asarray(data, float)
    if len(data) < 4:
        return 0.0
    yf = fft.fft(data)
    xf = fft.fftfreq(len(data), 1 / fs)
    idx = np.where(xf > 0)
    amps = np.abs(yf[idx])
    return float(xf[idx][np.argmax(amps)]) if len(amps) > 0 else 0.0


def inst_freq_from_complex(comp, t_grid):
    comp = np.asarray(comp, complex)
    t_grid = np.asarray(t_grid, float)
    N = len(comp)
    mask = np.abs(comp) > AMP_EPS
    dphi = np.gradient(np.unwrap(np.angle(comp)), t_grid)
    if not np.all(mask):
        idx = np.arange(N)
        valid = np.where(mask)[0]
        d2 = dphi.copy()
        if len(valid) >= 2:
            d2[~mask] = np.interp(idx[~mask], idx[valid], d2[valid])
        elif len(valid) == 1:
            d2[~mask] = d2[valid[0]]
        else:
            d2[:] = 0.0
        dphi = d2
    return moving_avg(np.clip(dphi, -IF_CLIP_ABS_MAX, IF_CLIP_ABS_MAX), IF_SMOOTH_WIN)


def weight(n, Order=6):
    if n <= 1:
        return np.ones(max(n, 1))
    y = np.zeros(n)
    Newton = {
        1: np.array([1 / 2, 1 / 2]),
        2: np.array([1 / 6, 4 / 6, 1 / 6]),
        3: np.array([1 / 8, 3 / 8, 3 / 8, 1 / 8]),
        4: np.array([7 / 90, 16 / 45, 2 / 15, 16 / 45, 7 / 90]),
        5: np.array([19 / 288, 25 / 96, 25 / 144, 25 / 144, 25 / 96, 19 / 288]),
        6: np.array([41 / 840, 9 / 35, 9 / 280, 34 / 105, 9 / 280, 9 / 35, 41 / 840]),
    }
    coeffs = Newton[Order]
    k = (n - 1) // Order
    if k > 0:
        for i in range(k):
            y[i * Order : i * Order + Order + 1] += coeffs
    y = y * Order / (n - 1)
    nleft = n - k * Order - 1
    if nleft > 0:
        y[(n - nleft - 1) : n] += Newton[nleft] * nleft / (n - 1)
    return y


def intg(f, g, W=None):
    if W is None:
        W = weight(len(f), 6)
    return np.dot(f.flatten(), np.conj(g.flatten()) * W)


def e_a(a, z):
    val = max(0.0, 1.0 - abs(a) ** 2)
    return np.sqrt(val) / (1.0 - np.conj(a) * z)


def Unit_Disk(dist=0.05, r=0.85):
    grid = np.arange(-r, r + dist, dist)
    re, im = np.meshgrid(grid, grid)
    z = (re + 1j * im).ravel(order="F")
    z = z[np.abs(z) < r]
    z = np.unique(z)
    return z[np.argsort(np.abs(z))]


def POAFD(f, n, t, tol, dist=0.05, r=0.85):
    f = f.flatten()
    t = t.flatten()
    a = np.zeros(n, dtype=complex)
    C = Unit_Disk(dist, r)
    W = weight(len(t), 6)
    f_norm_sq = np.real(intg(f, f, W=W))
    exp_t = np.exp(t * 1j)
    Base = np.zeros((len(C), len(t)), dtype=complex)
    for k in range(len(C)):
        ea = e_a(C[k], exp_t)
        Base[k] = ea / np.sqrt(np.real(intg(ea, ea, W=W)) + 1e-12)
    coef = np.zeros(n, dtype=complex)
    B = np.zeros((n, len(t)), dtype=complex)
    fn = np.zeros_like(f, dtype=complex)
    err = 10.0
    wf = f * W
    S = np.dot(np.conj(Base), wf)
    I = np.argmax(np.abs(S))
    coef[0], a[0], B[0] = S[I], C[I], Base[I]
    fn += coef[0] * B[0]
    bc = 1
    while err >= tol and bc < n:
        fenmu = np.zeros(len(C))
        GS_N = np.zeros((len(C), len(t)), dtype=complex)
        for i in range(bc):
            g = np.dot(Base, np.conj(B[i]) * W)
            fenmu += np.abs(g) ** 2
            GS_N += g[:, None] * B[i]
        mask = fenmu < 0.99999999
        denom = np.full_like(fenmu, np.inf)
        denom[mask] = np.sqrt(1 - fenmu[mask])
        temB = (Base - GS_N) / denom[:, None]
        S = np.dot(np.conj(temB), wf)
        I = np.argmax(np.abs(S))
        if np.abs(S[I]) < 1e-10:
            break
        coef[bc], a[bc], B[bc] = S[I], C[I], temB[I]
        fn += coef[bc] * B[bc]
        err = np.abs(intg(fn - f, fn - f, W=W)) / (f_norm_sq + 1e-12)
        bc += 1
    return fn, err, a, bc, coef, B


def poafd_decompose_window(window_raw: np.ndarray) -> dict:
    """
    Variable-length window: same linear detrend + POAFD on residual as training script.
    """
    window_raw = np.asarray(window_raw, float)
    N = len(window_raw)
    if N < MIN_POAFD_LEN:
        raise ValueError(f"Need length >= {MIN_POAFD_LEN}, got {N}")

    t = np.linspace(0, 2 * np.pi, N, endpoint=False)
    if N > 1:
        sl = (window_raw[-1] - window_raw[0]) / (N - 1)
    else:
        sl = 0.0
    line = sl * np.arange(N) + window_raw[0]
    det = window_raw - line

    if N > 150:
        print(f"    [POAFD] decomposing length N={N} (long series, may take a while)…")
    _, _, _, k, coef, B = POAFD(det, POAFD_N_RAW, t, POAFD_TOL, POAFD_DIST, POAFD_R)
    K = min(k, POAFD_N_RAW)
    comps = [coef[i] * B[i] for i in range(K)]

    idx_T, idx_A, idx_SA = [0], [], []
    for i in range(1, K):
        fd = abs(get_dom_freq(np.real(comps[i]), fs=FS))
        if fd < FREQ_TREND_MAX:
            idx_T.append(i)
        elif fd <= FREQ_ANNUAL_MAX:
            idx_A.append(i)
        elif fd <= FREQ_SUBANNUAL_MAX:
            idx_SA.append(i)
    idx_S = idx_A + idx_SA
    idx_H = sorted(set(range(K)) - set(idx_T) - set(idx_S))

    def sum_real(idxs):
        if not idxs:
            return np.zeros(N, float)
        return np.sum([np.real(comps[ii]) for ii in idxs], axis=0)

    det_T = sum_real(idx_T)
    det_S = sum_real(idx_S)
    det_H = sum_real(idx_H)

    out = {
        "raw": window_raw.copy(),
        "baseline": line,
        "detrended": det,
        "trend": line + det_T,
        "seasonal": det_S,
        "high": det_H,
        "idx_counts": {"K": K, "n_T": len(idx_T), "n_S": len(idx_S), "n_H": len(idx_H)},
    }
    tsh = out["trend"] + out["seasonal"] + out["high"]
    out["tsh_recon"] = tsh
    out["residual"] = window_raw - tsh
    out["recon_err_max"] = float(np.max(np.abs(out["residual"])))
    out["recon_rmse"] = float(np.sqrt(np.mean(out["residual"] ** 2)))
    return out


def x_ticks_from_subframe(sub: pd.DataFrame) -> tuple[list[int], list[str]]:
    """Year boundaries for multi-year; sparse week ticks for single year."""
    n = len(sub)
    if n == 0:
        return [], []
    y0 = int(sub["year"].iloc[0])
    y1 = int(sub["year"].iloc[-1])
    if y0 == y1:
        step = max(1, n // 8)
        ticks = list(range(0, n, step))
        if ticks[-1] != n - 1:
            ticks.append(n - 1)
        labs = [f"W{int(sub['week'].iloc[i])}" for i in ticks]
        return ticks, labs
    ticks, labs = [], []
    yrs = sub["year"].to_numpy(int)
    for i in range(n):
        if i == 0 or yrs[i] != yrs[i - 1]:
            ticks.append(i)
            labs.append(str(yrs[i]))
    if ticks[-1] != n - 1:
        ticks.append(n - 1)
        labs.append(str(yrs[-1]))
    return ticks, labs


def plot_six_panels(
    d: dict,
    region: str,
    segment_label: str,
    x: np.ndarray,
    tick_idx: list[int],
    tick_labs: list[str],
    x_axis_caption: str,
    save_base: str,
) -> None:
    raw = d["raw"]
    nt, ns, nh = d["idx_counts"]["n_T"], d["idx_counts"]["n_S"], d["idx_counts"]["n_H"]

    fig_h = 14.5 if len(raw) < 120 else 16.5
    fig, axes = plt.subplots(6, 1, figsize=(11.0, fig_h), sharex=True,
                             gridspec_kw={"hspace": 0.38, "left": 0.10, "right": 0.97, "top": 0.93, "bottom": 0.06})

    ax1, ax2, ax3, ax4, ax5, ax6 = axes

    ax1.plot(x, raw, "k-", lw=1.7)
    ax1.set_ylabel("ILI%")
    ax1.set_title("1  Original ILI%", fontsize=10, loc="left")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.plot(x, d["trend"], color="#1f77b4", lw=1.35)
    ax2.set_ylabel("ILI%")
    ax2.set_title("2  Trend T (linear + low–freq POAFD)", fontsize=10, loc="left")
    ax2.grid(True, linestyle="--", alpha=0.4)

    ax3.plot(x, d["seasonal"], color="#2ca02c", lw=1.35)
    ax3.set_ylabel("ILI%")
    ax3.set_title("3  Seasonal S", fontsize=10, loc="left")
    ax3.grid(True, linestyle="--", alpha=0.4)

    ax4.plot(x, d["high"], color="#d62728", lw=1.35)
    ax4.set_ylabel("ILI%")
    ax4.set_title("4  High-frequency H", fontsize=10, loc="left")
    ax4.grid(True, linestyle="--", alpha=0.4)

    ax5.plot(x, raw, "k-", lw=1.9, label="Original", zorder=3)
    ax5.plot(x, d["tsh_recon"], "--", color="#e6550d", lw=1.7, label="T + S + H", zorder=2, alpha=0.95)
    ax5.set_ylabel("ILI%")
    ax5.set_title("5  Original vs T+S+H reconstruction", fontsize=10, loc="left")
    ax5.legend(loc="upper right", fontsize=9)
    ax5.grid(True, linestyle="--", alpha=0.4)

    ax6.plot(x, d["residual"], color="#636363", lw=1.1)
    ax6.axhline(0.0, color="k", lw=0.55)
    ax6.set_ylabel("Residual")
    ax6.set_title("6  Residual (original − (T+S+H))", fontsize=10, loc="left")
    ax6.set_xlabel(x_axis_caption)
    ax6.grid(True, linestyle="--", alpha=0.4)

    for ax in axes:
        if tick_idx:
            ax.set_xticks([x[i] for i in tick_idx])
            ax.set_xticklabels(tick_labs, rotation=0, fontsize=8)

    fig.suptitle(
        f"POAFD six-panel — {region} | {segment_label} | "
        f"N={len(raw)}, K={d['idx_counts']['K']}, "
        f"T/S/H counts={nt}/{ns}/{nh} | "
        f"RMSE(recon)={d['recon_rmse']:.4f}, max|res|={d['recon_err_max']:.4f}",
        fontsize=10,
        y=0.985,
    )

    plt.savefig(save_base + ".png", dpi=300)
    plt.savefig(save_base + ".pdf")
    plt.close()


def slice_dataframe(df: pd.DataFrame, y_lo: int, y_hi: int | None) -> pd.DataFrame:
    if y_hi is None:
        sub = df[df["year"] == y_lo].copy()
    else:
        sub = df[(df["year"] >= y_lo) & (df["year"] <= y_hi)].copy()
    return sub.sort_values(["year", "week"]).reset_index(drop=True)


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_excel(RAW_FILE_PATH).sort_values(["year", "week"]).reset_index(drop=True)
    for col in ["year", "week"] + REGIONS:
        if col not in df.columns:
            raise KeyError(f"Missing column: {col}")

    meta_rows = []
    for region in REGIONS:
        slug = SLUG_MAP[region]
        for seg_tag, y_lo, y_hi in SEGMENTS:
            sub = slice_dataframe(df, y_lo, y_hi)
            if len(sub) < MIN_POAFD_LEN:
                print(f"[SKIP] {region} {seg_tag}: only {len(sub)} rows")
                continue
            if y_hi is None and len(sub) != SEQ_LEN_REF:
                print(f"[WARN] {region} {seg_tag}: expected {SEQ_LEN_REF} weeks, got {len(sub)}")

            y = sub[region].values.astype(float)
            seg_title = str(y_lo) if y_hi is None else f"{y_lo}–{y_hi} contiguous"
            print(f"[RUN] {region} | {seg_title} | N={len(y)}")

            d = poafd_decompose_window(y)
            n = len(y)
            x = np.arange(n, dtype=float)
            t_idx, t_lab = x_ticks_from_subframe(sub)
            if y_hi is None:
                x_caption = f"Week index within {y_lo} (0 = first row in file order)"
            else:
                x_caption = "Week index (2011–2024 contiguous, sorted by year, week)"

            base = os.path.join(OUT_DIR, f"POAFD_{slug}_{seg_tag}_sixpanel")
            plot_six_panels(
                d, region, seg_title, x, t_idx, t_lab, x_caption, base
            )
            meta_rows.append(
                {
                    "region": region,
                    "segment": seg_tag,
                    "n_weeks": n,
                    "png": base + ".png",
                    "pdf": base + ".pdf",
                    "recon_rmse": d["recon_rmse"],
                    "recon_err_max": d["recon_err_max"],
                    "K": d["idx_counts"]["K"],
                }
            )
            print(f"  -> {base}.png")

    pd.DataFrame(meta_rows).to_csv(os.path.join(OUT_DIR, "manifest.csv"), index=False)
    print(f"[DONE] {len(meta_rows)} figures -> {OUT_DIR}")


if __name__ == "__main__":
    main()
