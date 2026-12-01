# -*- coding: utf-8 -*-
"""
Compare_rolling_IF_energy_TrainValCheck.py
==========================================
基于 Compare_rolling_IF_energy（revised).py，增加以下诊断输出：

每次 Run 结束后输出：
  1. 训练集 Δy RMSE / y-RMSE / R2
  2. 验证集 Δy RMSE / y-RMSE / R2
  3. 早停触发的 epoch 编号

每个 Group 额外保存：
  4. loss_curve.png：每 epoch 的 train_loss / val_loss 曲线（所有 run 叠加）
  5. train_val_metrics.xlsx：每 run 的训练集 & 验证集详细指标
  6. 控制台打印汇总表
"""

import os, warnings, random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from scipy import fft
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

# ============================================================
# 1. 路径配置
# ============================================================
# Standalone archival defaults are relative to the checkout root. The revised
# reproduction entry points load model definitions without executing this setup.
RAW_FILE_PATH = os.environ.get(
    "POAFD_COMPARE_RAW_FILE_PATH",
    os.path.abspath("review_code/assets/historical_rawdata.xlsx"),
)
BASE_ROOT     = os.environ.get(
    "POAFD_COMPARE_BASE_ROOT",
    os.path.abspath("outputs/legacy_compare"),
)
os.makedirs(BASE_ROOT, exist_ok=True)

time_tag = os.environ.get("POAFD_COMPARE_RUN_TAG", datetime.now().strftime("%Y%m%d_%H%M%S"))
OUT_DIR  = os.path.join(BASE_ROOT, f"Run_{time_tag}")
os.makedirs(OUT_DIR, exist_ok=True)

FINAL_COMPARE_FILE = os.path.join(OUT_DIR, "Final_compare_3models.xlsx")

print(f"\n[INFO] Output dir : {OUT_DIR}")
print(f"[INFO] Final xlsx : {FINAL_COMPARE_FILE}")

# ============================================================
# 2. 设备
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Device = {DEVICE}")

# ============================================================
# 3. 超参数
# ============================================================
SEQ_LEN             = 52
EPOCHS              = 120
LR                  = 1e-3
BATCH_SIZE          = 64
N_RUNS              = 5
TEST_YEAR           = 2025
CLIP_GRAD_NORM      = 1.0
EARLY_STOP_PATIENCE = 15
VAL_YEARS_BEFORE_TEST = 1

GROUPS = [
    dict(name="DY__ENERGY_IF",   zero_chs=[]),
    dict(name="DY__ENERGY_ONLY", zero_chs=[0, 1, 2]),
    dict(name="DY__IF_ONLY",     zero_chs=[3, 4, 5]),
]

# ============================================================
# 4. POAFD 参数
# ============================================================
POAFD_N_RAW        = 35
POAFD_TOL          = 1e-7
POAFD_DIST         = 0.05
POAFD_R            = 0.85
FREQ_TREND_MAX     = 0.8
FREQ_ANNUAL_MAX    = 1.5
FREQ_SUBANNUAL_MAX = 4.0
FS                 = 52
AMP_EPS            = 1e-8
IF_CLIP_ABS_MAX    = FS / 2.0
IF_SMOOTH_WIN      = 3

cache_name = "cache_persistent" if "POAFD_N_RAW" not in os.environ else f"cache_persistent_N{POAFD_N_RAW}"
CACHE_DIR  = os.path.join(BASE_ROOT, cache_name)
os.makedirs(CACHE_DIR, exist_ok=True)
print(f"[INFO] POAFD_N_RAW = {POAFD_N_RAW}")
print(f"[INFO] Cache dir   : {CACHE_DIR}")

# ============================================================
# 5. 工具函数
# ============================================================
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def safe_pearsonr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])

def summarize(arr):
    arr = np.asarray(arr, float)
    return float(np.mean(arr)), float(np.std(arr))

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
    yf  = fft.fft(data)
    xf  = fft.fftfreq(len(data), 1 / fs)
    idx = np.where(xf > 0)
    amps = np.abs(yf[idx])
    return float(xf[idx][np.argmax(amps)]) if len(amps) > 0 else 0.0

def inst_freq_from_complex(comp, t_grid):
    comp   = np.asarray(comp, complex)
    t_grid = np.asarray(t_grid, float)
    N      = len(comp)
    mask   = np.abs(comp) > AMP_EPS
    dphi   = np.gradient(np.unwrap(np.angle(comp)), t_grid)
    if not np.all(mask):
        idx   = np.arange(N)
        valid = np.where(mask)[0]
        d2    = dphi.copy()
        if   len(valid) >= 2: d2[~mask] = np.interp(idx[~mask], idx[valid], d2[valid])
        elif len(valid) == 1: d2[~mask] = d2[valid[0]]
        else:                 d2[:] = 0.0
        dphi = d2
    return moving_avg(np.clip(dphi, -IF_CLIP_ABS_MAX, IF_CLIP_ABS_MAX), IF_SMOOTH_WIN)

# ============================================================
# 6. POAFD 核心
# ============================================================
def weight(n, Order=6):
    if n <= 1:
        return np.ones(max(n, 1))
    y = np.zeros(n)
    Newton = {
        1: np.array([1/2, 1/2]),
        2: np.array([1/6, 4/6, 1/6]),
        3: np.array([1/8, 3/8, 3/8, 1/8]),
        4: np.array([7/90, 16/45, 2/15, 16/45, 7/90]),
        5: np.array([19/288, 25/96, 25/144, 25/144, 25/96, 19/288]),
        6: np.array([41/840, 9/35, 9/280, 34/105, 9/280, 9/35, 41/840]),
    }
    coeffs = Newton[Order]
    k = (n - 1) // Order
    if k > 0:
        for i in range(k):
            y[i * Order: i * Order + Order + 1] += coeffs
    y = y * Order / (n - 1)
    nleft = n - k * Order - 1
    if nleft > 0:
        y[(n - nleft - 1): n] += Newton[nleft] * nleft / (n - 1)
    return y

def intg(f, g, W=None):
    if W is None: W = weight(len(f), 6)
    return np.dot(f.flatten(), np.conj(g.flatten()) * W)

def e_a(a, z):
    val = max(0.0, 1.0 - abs(a) ** 2)
    return np.sqrt(val) / (1.0 - np.conj(a) * z)

def Unit_Disk(dist=0.05, r=0.85):
    grid     = np.arange(-r, r + dist, dist)
    re, im   = np.meshgrid(grid, grid)
    z        = (re + 1j * im).ravel(order="F")
    z        = z[np.abs(z) < r]
    z        = np.unique(z)
    return z[np.argsort(np.abs(z))]

def POAFD(f, n, t, tol, dist=0.05, r=0.85):
    f = f.flatten(); t = t.flatten()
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
    B    = np.zeros((n, len(t)), dtype=complex)
    fn   = np.zeros_like(f, dtype=complex)
    err  = 10.0; wf = f * W
    S = np.dot(np.conj(Base), wf); I = np.argmax(np.abs(S))
    coef[0], a[0], B[0] = S[I], C[I], Base[I]; fn += coef[0] * B[0]; bc = 1
    while err >= tol and bc < n:
        fenmu = np.zeros(len(C)); GS_N = np.zeros((len(C), len(t)), dtype=complex)
        for i in range(bc):
            g = np.dot(Base, np.conj(B[i]) * W)
            fenmu += np.abs(g) ** 2; GS_N += g[:, None] * B[i]
        mask  = fenmu < 0.99999999; denom = np.full_like(fenmu, np.inf)
        denom[mask] = np.sqrt(1 - fenmu[mask])
        temB = (Base - GS_N) / denom[:, None]
        S = np.dot(np.conj(temB), wf); I = np.argmax(np.abs(S))
        if np.abs(S[I]) < 1e-10: break
        coef[bc], a[bc], B[bc] = S[I], C[I], temB[I]; fn += coef[bc] * B[bc]
        err = np.abs(intg(fn - f, fn - f, W=W)) / (f_norm_sq + 1e-12); bc += 1
    return fn, err, a, bc, coef, B

def compute_if6_full(window_raw):
    window_raw = np.asarray(window_raw, float)
    N = len(window_raw)
    if N != SEQ_LEN:
        raise ValueError(f"window={N}, expected {SEQ_LEN}")
    t    = np.linspace(0, 2 * np.pi, N, endpoint=False)
    sl   = (window_raw[-1] - window_raw[0]) / (N - 1)
    det  = window_raw - (sl * np.arange(N) + window_raw[0])
    _, _, _, k, coef, B = POAFD(det, POAFD_N_RAW, t, POAFD_TOL, POAFD_DIST, POAFD_R)
    K    = min(k, POAFD_N_RAW)
    comps = [coef[i] * B[i] for i in range(K)]
    if not comps:
        return np.zeros((SEQ_LEN, 6), float)
    idx_T, idx_A, idx_SA = [0], [], []
    for i in range(1, K):
        f = abs(get_dom_freq(np.real(comps[i]), fs=FS))
        if   f < FREQ_TREND_MAX:     idx_T.append(i)
        elif f <= FREQ_ANNUAL_MAX:   idx_A.append(i)
        elif f <= FREQ_SUBANNUAL_MAX: idx_SA.append(i)
    idx_S = idx_A + idx_SA
    idx_H = sorted(set(range(K)) - set(idx_T) - set(idx_S))
    def agg(idxs):
        if not idxs: return np.zeros(N), np.zeros(N)
        num = np.zeros(N); den = np.zeros(N); E = np.zeros(N)
        for ii in idxs:
            ck = comps[ii]; wk = np.abs(ck) ** 2; ok = inst_freq_from_complex(ck, t)
            num += wk * ok; den += wk; E += wk
        return num / (den + 1e-12), E
    wT, eT = agg(idx_T); wS, eS = agg(idx_S); wH, eH = agg(idx_H)
    feats = np.stack([wT, wS, wH, eT, eS, eH], axis=1).astype(float)
    return np.nan_to_num(feats, nan=0., posinf=0., neginf=0.)

# ============================================================
# 7. 缓存
# ============================================================
class SharedFeatureCache:
    def __init__(self, cache_dir):
        self.mem = {}; self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
    def _path(self, region, origin):
        safe = region.replace("%", "pct").replace(" ", "_")
        return os.path.join(self.cache_dir, f"{safe}_{origin}_seqlen{SEQ_LEN}.npy")
    def get(self, region, origin):
        k = (region, int(origin), SEQ_LEN)
        if k in self.mem: return self.mem[k]
        p = self._path(region, origin)
        if os.path.exists(p):
            arr = np.load(p)
            if arr.shape == (SEQ_LEN, 6): self.mem[k] = arr; return arr
            os.remove(p)
        return None
    def put(self, region, origin, arr):
        k = (region, int(origin), SEQ_LEN); self.mem[k] = arr
        p = self._path(region, origin)
        if not os.path.exists(p): np.save(p, arr)

# ============================================================
# 8. Dataset
# ============================================================
class OneStepDYIFDataset(Dataset):
    def __init__(self, df, region, max_label_idx, cache, zero_chs):
        self.raw     = df[region].values.astype(float)
        self.region  = region
        self.cache   = cache
        self.zero_chs = zero_chs
        self.indices = list(range(SEQ_LEN - 1, max_label_idx))
        if self.indices:
            assert self.indices[-1] + 1 <= max_label_idx
            assert self.indices[-1] + 1 < len(self.raw)
    def __len__(self): return len(self.indices)
    def __getitem__(self, idx):
        o = self.indices[idx]
        w = self.raw[o - SEQ_LEN + 1: o + 1]
        feats = self.cache.get(self.region, o)
        if feats is None:
            try:   feats = compute_if6_full(w)
            except: feats = np.zeros((SEQ_LEN, 6), float)
            self.cache.put(self.region, o, feats)
        if self.zero_chs:
            feats = feats.copy(); feats[:, self.zero_chs] = 0.
        dy = float(self.raw[o + 1] - self.raw[o])
        return torch.FloatTensor(feats), torch.FloatTensor([dy])

# ============================================================
# 9. 模型
# ============================================================
class TransformerIF6(nn.Module):
    def __init__(self):
        super().__init__()
        d = 64
        self.in_proj = nn.Linear(6, d)
        self.pos     = nn.Parameter(torch.randn(1, SEQ_LEN, d))
        self.enc     = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=128,
                                       dropout=0.1, batch_first=True),
            num_layers=2)
        self.head = nn.Linear(d * SEQ_LEN, 1)
    def forward(self, x):
        return self.head(self.enc(self.in_proj(x) + self.pos).flatten(1))

# ============================================================
# 10. 评估辅助：在任意 origin 列表上评估模型（Δy + 重建 y）
# ============================================================
def evaluate_on_origins(model, raw_all, region, origins, cache, zero_chs):
    """
    对给定 origins 列表，使用模型预测 Δy，重建 ŷ = y[origin] + Δy_hat
    返回：
        dy_rmse, dy_mae          — Δy 空间的误差
        y_rmse, y_mae, y_r2, y_r — 重建 y 空间的误差
        true_y_arr, pred_y_arr   — 用于后续画图
    """
    if len(origins) == 0:
        nan = float("nan")
        return nan, nan, nan, nan, nan, nan, np.array([]), np.array([])

    model.eval()
    true_dy, pred_dy = [], []
    true_y,  pred_y  = [], []

    with torch.no_grad():
        for o in origins:
            o  = int(o)
            w  = raw_all[o - SEQ_LEN + 1: o + 1]
            feats = cache.get(region, o)
            if feats is None:
                try:   feats = compute_if6_full(w)
                except: feats = np.zeros((SEQ_LEN, 6), float)
                cache.put(region, o, feats)
            if zero_chs:
                feats = feats.copy(); feats[:, zero_chs] = 0.

            x       = torch.FloatTensor(feats).unsqueeze(0).to(DEVICE)
            dy_hat  = float(model(x).squeeze().cpu())
            y_hat   = raw_all[o] + dy_hat
            y_true  = raw_all[o + 1]
            dy_true = y_true - raw_all[o]

            true_dy.append(dy_true); pred_dy.append(dy_hat)
            true_y.append(y_true);   pred_y.append(y_hat)

    true_dy = np.array(true_dy); pred_dy = np.array(pred_dy)
    true_y  = np.array(true_y);  pred_y  = np.array(pred_y)

    dy_rmse = float(np.sqrt(mean_squared_error(true_dy, pred_dy)))
    dy_mae  = float(mean_absolute_error(true_dy, pred_dy))
    y_rmse  = float(np.sqrt(mean_squared_error(true_y, pred_y)))
    y_mae   = float(mean_absolute_error(true_y, pred_y))
    y_r2    = float(r2_score(true_y, pred_y))
    y_r     = float(safe_pearsonr(true_y, pred_y))

    return dy_rmse, dy_mae, y_rmse, y_mae, y_r2, y_r, true_y, pred_y

# ============================================================
# 11. 训练（返回 loss 历史 + 早停 epoch）
# ============================================================
def train_once(df, region, max_label_idx, cache, zero_chs):
    raw_all = df[region].values.astype(float)

    val_year_start = TEST_YEAR - VAL_YEARS_BEFORE_TEST
    val_start_idx  = df.index[df["year"] >= val_year_start].min()
    if pd.isna(val_start_idx):
        val_start_idx = max_label_idx
    val_start_idx = int(val_start_idx)

    train_ds = OneStepDYIFDataset(df, region, min(val_start_idx, max_label_idx), cache, zero_chs)
    val_ds   = OneStepDYIFDataset(df, region, max_label_idx, cache, zero_chs)
    val_ds.indices = [i for i in val_ds.indices if i >= val_start_idx]

    has_val = len(val_ds) > 0
    if len(train_ds) == 0:
        train_ds = OneStepDYIFDataset(df, region, max_label_idx, cache, zero_chs)
        has_val  = False

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True,  num_workers=0, drop_last=False)
    val_loader   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False, num_workers=0, drop_last=False) if has_val else None

    model   = TransformerIF6().to(DEVICE)
    opt     = optim.Adam(model.parameters(), lr=LR)
    sched   = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    crit    = nn.MSELoss()

    best_val  = float("inf")
    best_state = None
    patience  = 0
    stopped_epoch = EPOCHS

    train_losses, val_losses = [], []

    for epoch in tqdm(range(EPOCHS), leave=False, desc="Training"):
        # --- train ---
        model.train()
        tr_sum, tr_cnt = 0., 0
        for bx, by in train_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_NORM)
            opt.step()
            tr_sum += loss.item() * bx.size(0); tr_cnt += bx.size(0)
        sched.step()
        train_losses.append(tr_sum / max(tr_cnt, 1))

        # --- validate ---
        if has_val:
            model.eval()
            vl_sum, vl_cnt = 0., 0
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.to(DEVICE), by.to(DEVICE)
                    vl_sum += crit(model(bx), by).item() * bx.size(0)
                    vl_cnt += bx.size(0)
            vl = vl_sum / max(vl_cnt, 1)
            val_losses.append(vl)
            if vl < best_val:
                best_val   = vl
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience   = 0
            else:
                patience += 1
                if patience >= EARLY_STOP_PATIENCE:
                    stopped_epoch = epoch + 1
                    break
        else:
            val_losses.append(float("nan"))

    if best_state is not None:
        model.load_state_dict(best_state); model.to(DEVICE)

    # 取出 val_ds 和 train_ds 的 origins 供外部评估
    return model, train_losses, val_losses, stopped_epoch, train_ds.indices, val_ds.indices

# ============================================================
# 12. 测试集滚动预测
# ============================================================
def rolling_test(model, df, col, cache, zero_chs):
    idx_test   = df.index[df["year"] == TEST_YEAR].to_numpy()
    usable     = [i for i in idx_test if (i - 1) >= (SEQ_LEN - 1)]
    last_train = int(df.index[df["year"] < TEST_YEAR].max())
    raw_all    = df[col].values.astype(float)
    true       = df.loc[usable, col].values.astype(float)
    preds      = np.zeros_like(true)

    model.eval()
    with torch.no_grad():
        for j, idx in enumerate(usable):
            o = int(idx - 1)
            assert idx > last_train
            w = raw_all[o - SEQ_LEN + 1: o + 1]
            feats = cache.get(col, o)
            if feats is None:
                try:   feats = compute_if6_full(w)
                except: feats = np.zeros((SEQ_LEN, 6), float)
                cache.put(col, o, feats)
            if zero_chs:
                feats = feats.copy(); feats[:, zero_chs] = 0.
            dy_hat  = float(model(torch.FloatTensor(feats).unsqueeze(0).to(DEVICE)).squeeze().cpu())
            preds[j] = raw_all[o] + dy_hat

    return np.array(usable), true, preds

# ============================================================
# 13. Loss 曲线图（所有 run 叠加）
# ============================================================
def plot_loss_curves(all_train_losses, all_val_losses, gname, save_path):
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = plt.cm.tab10.colors
    for r, (tl, vl) in enumerate(zip(all_train_losses, all_val_losses)):
        epochs = np.arange(1, len(tl) + 1)
        ax.plot(epochs, tl, color=colors[r % 10], lw=1.2, alpha=0.8,
                label=f"Run {r+1} train")
        vl_clean = np.array([v if not np.isnan(v) else np.nan for v in vl])
        ax.plot(epochs, vl_clean, color=colors[r % 10], lw=1.2, alpha=0.8,
                linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (Delta-y scale)")
    ax.set_title(f"{gname} — Train (solid) / Val (dashed) Loss Curves")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

# ============================================================
# 14. 最优 Run 预测图
# ============================================================
def plot_best(true_y, pred_y, weeks, title, save_path, ylabel="ILI%"):
    plt.figure(figsize=(10, 4))
    plt.plot(weeks, true_y, "k-",  lw=2, label="Observed")
    plt.plot(weeks, pred_y, "r--", lw=2, label="Predicted (best run)")
    plt.title(title); plt.xlabel("Week"); plt.ylabel(ylabel)
    plt.legend(); plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout(); plt.savefig(save_path, dpi=200); plt.close()

# ============================================================
# 15. 主运行函数（单 region × 单 group）
# ============================================================
def run_region_group(df, region, group_cfg, out_dir, cache):
    gname    = group_cfg["name"]
    zero_chs = group_cfg["zero_chs"]
    print(f"\n{'='*60}")
    print(f"[Region] {region}  |  Group = {gname}")
    print(f"{'='*60}")
    os.makedirs(out_dir, exist_ok=True)

    max_label_idx = int(df.index[df["year"] < TEST_YEAR].max())
    raw_all       = df[region].values.astype(float)

    # 汇总容器
    test_rmse_list, test_mae_list, test_r2_list, test_pr_list = [], [], [], []
    preds_runs = []
    usable_idx_cache = true_y_cache = None

    all_train_losses, all_val_losses = [], []

    # per-run 训练/验证指标表
    tv_records = []

    for r in range(N_RUNS):
        seed_everything(2026 + r)
        print(f"\n  --- Run {r+1}/{N_RUNS} ---")

        model, tr_losses, vl_losses, stopped_ep, tr_origins, vl_origins = \
            train_once(df, region, max_label_idx, cache, zero_chs)

        all_train_losses.append(tr_losses)
        all_val_losses.append(vl_losses)

        # ---- 评估训练集 ----
        tr_dy_rmse, tr_dy_mae, tr_y_rmse, tr_y_mae, tr_y_r2, tr_y_r, _, _ = \
            evaluate_on_origins(model, raw_all, region, tr_origins, cache, zero_chs)

        # ---- 评估验证集 ----
        vl_dy_rmse, vl_dy_mae, vl_y_rmse, vl_y_mae, vl_y_r2, vl_y_r, _, _ = \
            evaluate_on_origins(model, raw_all, region, vl_origins, cache, zero_chs)

        # ---- 测试集滚动预测 ----
        usable_idx, true_y, pred_y = rolling_test(model, df, region, cache, zero_chs)
        usable_idx_cache = usable_idx; true_y_cache = true_y
        preds_runs.append(pred_y)

        test_rmse = float(np.sqrt(mean_squared_error(true_y, pred_y)))
        test_mae  = float(mean_absolute_error(true_y, pred_y))
        test_r2   = float(r2_score(true_y, pred_y))
        test_pr   = float(safe_pearsonr(true_y, pred_y))
        test_rmse_list.append(test_rmse); test_mae_list.append(test_mae)
        test_r2_list.append(test_r2);    test_pr_list.append(test_pr)

        # ---- 控制台打印 ----
        print(f"  Stopped @ epoch {stopped_ep}/{EPOCHS}")
        print(f"  TRAIN  | Δy-RMSE={tr_dy_rmse:.4f}  y-RMSE={tr_y_rmse:.4f}"
              f"  R2={tr_y_r2:.4f}  r={tr_y_r:.4f}")
        if not np.isnan(vl_y_rmse):
            print(f"  VAL    | Δy-RMSE={vl_dy_rmse:.4f}  y-RMSE={vl_y_rmse:.4f}"
                  f"  R2={vl_y_r2:.4f}  r={vl_y_r:.4f}")
        else:
            print(f"  VAL    | (no validation set)")
        print(f"  TEST   | y-RMSE={test_rmse:.4f}  R2={test_r2:.4f}  r={test_pr:.4f}")

        tv_records.append({
            "Run": r + 1, "StoppedEpoch": stopped_ep,
            "Train_DyRMSE": tr_dy_rmse, "Train_DyMAE": tr_dy_mae,
            "Train_yRMSE":  tr_y_rmse,  "Train_yMAE":  tr_y_mae,
            "Train_R2":     tr_y_r2,    "Train_r":      tr_y_r,
            "Val_DyRMSE":   vl_dy_rmse, "Val_DyMAE":    vl_dy_mae,
            "Val_yRMSE":    vl_y_rmse,  "Val_yMAE":     vl_y_mae,
            "Val_R2":       vl_y_r2,    "Val_r":         vl_y_r,
            "Test_yRMSE":   test_rmse,  "Test_yMAE":     test_mae,
            "Test_R2":      test_r2,    "Test_r":         test_pr,
        })

    # ---- 汇总 ----
    rm_m, rm_s = summarize(test_rmse_list)
    ma_m, ma_s = summarize(test_mae_list)
    r2_m, r2_s = summarize(test_r2_list)
    pr_m, pr_s = summarize(test_pr_list)

    fm = {"DY__ENERGY_IF": "ENERGY+IF",
          "DY__ENERGY_ONLY": "ENERGY_ONLY",
          "DY__IF_ONLY":     "IF_ONLY"}.get(gname, gname)

    print(f"\n  [Summary {N_RUNS} runs]")
    print(f"  TEST RMSE : {rm_m:.4f} ± {rm_s:.4f}")
    print(f"  TEST R2   : {r2_m:.4f} ± {r2_s:.4f}")
    print(f"  TEST r    : {pr_m:.4f} ± {pr_s:.4f}")

    # ---- 保存文件 ----
    safe = region.replace("%", "pct").replace(" ", "_").replace("/", "_")

    # Loss curve
    lc_path = os.path.join(out_dir, f"{safe}__{gname}__loss_curves.png")
    plot_loss_curves(all_train_losses, all_val_losses, f"{region} | {gname}", lc_path)

    # Best run test plot
    best_i    = int(np.argmin(test_rmse_list))
    best_pred = preds_runs[best_i]
    weeks     = df.loc[usable_idx_cache, "week"].values
    fig_path  = os.path.join(out_dir, f"{safe}__{gname}__BEST.png")
    plot_best(true_y_cache, best_pred, weeks,
              f"{region} | {gname} | Test {TEST_YEAR} | RMSE={np.min(test_rmse_list):.4f}",
              fig_path, ylabel=region)

    # Excel detail
    summary_row = pd.DataFrame([[region, gname, fm,
        f"{rm_m:.4f}±{rm_s:.4f}", f"{ma_m:.4f}±{ma_s:.4f}",
        f"{r2_m:.4f}±{r2_s:.4f}", f"{pr_m:.4f}±{pr_s:.4f}"]],
        columns=["Region", "Group", "FeatureMode", "RMSE", "MAE", "R2", "Pearson_r"])

    pred_best_df = pd.DataFrame({
        "index_in_df": usable_idx_cache,
        "year":        df.loc[usable_idx_cache, "year"].values,
        "week":        weeks,
        "true":        true_y_cache,
        "pred_best":   best_pred
    })
    pred_runs_df = pd.DataFrame({
        "index_in_df": usable_idx_cache,
        "year":        df.loc[usable_idx_cache, "year"].values,
        "week":        weeks,
        "true":        true_y_cache
    })
    for i, p in enumerate(preds_runs):
        pred_runs_df[f"pred_run_{i+1}"] = p

    tv_df = pd.DataFrame(tv_records)

    detail_path = os.path.join(out_dir, f"{safe}__{gname}__detail.xlsx")
    with pd.ExcelWriter(detail_path, engine="openpyxl") as w:
        summary_row.to_excel(w, sheet_name="summary", index=False)
        pred_best_df.to_excel(w, sheet_name="best_run_plot_data", index=False)
        pred_runs_df.to_excel(w, sheet_name="all_runs_preds", index=False)
        tv_df.to_excel(w, sheet_name="train_val_metrics", index=False)   # ← 新增

    print(f"  [Saved] {lc_path}")
    print(f"  [Saved] {fig_path}")
    print(f"  [Saved] {detail_path}")

    return {
        "Region": region, "Group": gname, "FeatureMode": fm,
        "RMSE_mean": rm_m, "RMSE_std": rm_s,
        "MAE_mean":  ma_m, "MAE_std":  ma_s,
        "R2_mean":   r2_m, "R2_std":   r2_s,
        "Pearson_r_mean": pr_m, "Pearson_r_std": pr_s,
        "LossCurveFile": lc_path, "FigureFile": fig_path, "DetailFile": detail_path,
    }

# ============================================================
# 16. 主函数
# ============================================================
def main():
    df = pd.read_excel(RAW_FILE_PATH).sort_values(["year", "week"]).reset_index(drop=True)
    for col in ["year", "week", "ILI% N", "ILI% S"]:
        assert col in df.columns, f"Missing column: {col}"

    cache = SharedFeatureCache(CACHE_DIR)

    # 预构建缓存
    for region in ["ILI% N", "ILI% S"]:
        max_label_idx = int(df.index[df["year"] < TEST_YEAR].max())
        raw = df[region].values.astype(float)
        origins = list(range(SEQ_LEN - 1, max_label_idx))
        print(f"\n[CACHE] {region}: pre-building {len(origins)} windows...")
        for o in tqdm(origins, desc=f"[CACHE:{region}]"):
            if cache.get(region, o) is not None: continue
            w = raw[o - SEQ_LEN + 1: o + 1]
            try:   feats = compute_if6_full(w)
            except: feats = np.zeros((SEQ_LEN, 6), float)
            cache.put(region, o, feats)

    all_results = []
    for region in ["ILI% N", "ILI% S"]:
        r_dir = os.path.join(OUT_DIR, region.replace("%", "pct").replace(" ", "_"))
        os.makedirs(r_dir, exist_ok=True)
        for g in GROUPS:
            all_results.append(run_region_group(df, region, g, r_dir, cache))

    final_df = pd.DataFrame(all_results)
    def fmt(m, s): return f"{m:.4f}±{s:.4f}"
    for col, mc, sc in [("RMSE", "RMSE_mean", "RMSE_std"), ("MAE", "MAE_mean", "MAE_std"),
                        ("R2", "R2_mean", "R2_std"), ("Pearson_r", "Pearson_r_mean", "Pearson_r_std")]:
        final_df[col] = final_df.apply(lambda r: fmt(r[mc], r[sc]), axis=1)
    cols = ["Region", "Group", "FeatureMode", "RMSE", "MAE", "R2", "Pearson_r",
            "RMSE_mean", "RMSE_std", "MAE_mean", "MAE_std",
            "R2_mean", "R2_std", "Pearson_r_mean", "Pearson_r_std",
            "LossCurveFile", "FigureFile", "DetailFile"]
    final_df[cols].to_excel(FINAL_COMPARE_FILE, index=False)
    print(f"\n[DONE] {FINAL_COMPARE_FILE}")

if __name__ == "__main__":
    main()
