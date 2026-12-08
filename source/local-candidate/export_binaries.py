"""
export_binaries.py — 训练+导出 C++ 可读的二进制文件 (完全独立,零依赖)
========================================================================
Run:  python export_binaries.py

Reads dataset .npy, trains all models, exports:
  data/matrix.bin           — float32[n*n]
  data/models_theta{N}.bin  — Scheme A compressed (N=4,8,16,32,64,128)
  data/bd_mini_st.bin       — BD+mini-ST structure
"""

import numpy as np
import torch
import struct
import sys
import os
import math
import time
from pathlib import Path

sys.setrecursionlimit(10000)

# ============================================================
# CONFIG
# ============================================================
MATRIX_N = 4096
if "MATRIX_N" in os.environ:
    MATRIX_N = int(os.environ["MATRIX_N"])
G0 = 256
THETAS = [4, 8, 16, 32, 64, 128]
if "THETAS" in os.environ:
    THETAS = [int(x) for x in os.environ["THETAS"].split(",")]
# 补实验2 E4: PHI_CERT=1 → 导出前用量化后(f16)权重重算 Chebyshev 误差, 存 ⌈φ+0.5⌉ (证书有效)
PHI_CERT = os.environ.get("PHI_CERT", "0") in ("1", "true", "yes")
# 补实验2 E7: EXP_INSTRUMENT=1 → funnel 工作量计数器 (candidate/corner/stride/full) 输出 CSV
EXP_INSTRUMENT = os.environ.get("EXP_INSTRUMENT", "0") in ("1", "true", "yes")
BD_B = 32
USE_CDF = True              # ★ CDF output flattening: reshape argmin distribution
TRAIN_MODE = "grid"         # "grid" = G0=256 seed grid | "continuous" = no grid
DEVICE = torch.device("cpu")
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
CACHE_DIR = SCRIPT_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)
TRAD_CACHE = SCRIPT_DIR / "cache_traditional"
TRAD_CACHE.mkdir(exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)

# Dataset detection — 3 ways to specify (highest priority first):
#   1. DATA_PATH env var          — direct path to .npy
#   2. DATASET + DATADIR env vars  — DATADIR/<dataset>_4096.npy
#   3. DATASET env var + auto-find — scan script dir and parent
DATASET = os.environ.get("DATASET", "noaa_sst")
DATA_PATH = None

# Direct path override
if "DATA_PATH" in os.environ:
    DATA_PATH = Path(os.environ["DATA_PATH"])
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"DATA_PATH={DATA_PATH} not found")

# DATADIR override
if DATA_PATH is None and "DATADIR" in os.environ:
    candidate = Path(os.environ["DATADIR"]) / f"{DATASET}_4096.npy"
    if candidate.exists():
        DATA_PATH = candidate

# Auto-find
if DATA_PATH is None:
    search_dirs = [SCRIPT_DIR, SCRIPT_DIR.parent,
                   SCRIPT_DIR.parent / DATASET,
                   SCRIPT_DIR.parent / "noaa_sst",
                   SCRIPT_DIR.parent / "synthetic_grf",
                   SCRIPT_DIR.parent / "ETOPO1_Data",
                   SCRIPT_DIR / "data"]
    for d in search_dirs:
        candidate = d / f"{DATASET}_4096.npy"
        if candidate.exists():
            DATA_PATH = candidate; break
    # 不在 import 时抛错: adversarial/cnc validate 只借用本模块的训练函数,
    # 自己构造矩阵, 永不调用 load_and_prepare (旧行为在新机器上会死于 import)
    if DATA_PATH is None:
        print(f"[warn] auto-find: {DATASET}_4096.npy not found; "
              f"set DATA_PATH/DATADIR before load_and_prepare")

# ============================================================
# 1. DATA LOADING
# ============================================================
def load_and_prepare():
    if DATA_PATH is None:
        raise FileNotFoundError(f"Cannot find {DATASET}_4096.npy. "
                                f"Set DATA_PATH or DATADIR env var.")
    arr = np.load(str(DATA_PATH))
    arr = arr[:MATRIX_N, :MATRIX_N].copy().astype(np.float32)
    return torch.from_numpy(arr).to(DEVICE)

# ============================================================
# 2. SQUARE TRAINING DATA
# ============================================================
def compute_square_window_argmin(A, s):
    n = A.shape[0]; BATCH = 256
    row_vals_chunks, row_idx_chunks = [], []
    for start in range(0, n, BATCH):
        end = min(start + BATCH, n)
        chunk = A[start:end]
        windows = chunk.unfold(1, s, 1)
        vals, idx = windows.min(dim=2)
        row_vals_chunks.append(vals); row_idx_chunks.append(idx)
    row_vals = torch.cat(row_vals_chunks, dim=0)
    row_idx = torch.cat(row_idx_chunks, dim=0)
    col_windows = row_vals.unfold(0, s, 1)
    win_vals, win_r_offset = col_windows.min(dim=2)
    R_h = n - s + 1
    rr = torch.arange(R_h, device=A.device)[:, None].expand(R_h, R_h)
    cc = torch.arange(R_h, device=A.device)[None, :].expand(R_h, R_h)
    abs_r = rr + win_r_offset
    abs_c = cc + row_idx[abs_r, cc]
    return abs_r, abs_c

def build_square_training_data(A):
    n = A.shape[0]  # 必须在缓存加载分支之前绑定: 推导式引用 n, 未赋值即 NameError (E4 train_after 崩溃根因)
    cache_file = CACHE_DIR / f"{DATASET}_square_training_data_n{MATRIX_N}.pt"
    if cache_file.exists():
        data = torch.load(cache_file, map_location=DEVICE, weights_only=False)
        # 防御: 旧缓存含 s=n 退化尺度 (s>=n break 只对新构建生效); 载入后过滤
        data = {s: v for s, v in data.items() if s < n}
        return data
    data = {}
    for k in range(4, n.bit_length()):
        s = 1 << k
        if s >= n: break  # 排除 s=n 退化尺度: R_h=1 单点训练 → W=zeros/cert=1,
                          # 全矩阵查询只扫 2×2 左上角漏真最小值 (E4 [6/6] 确定性根因,
                          # 及 after-audit fallback 不对称); 与算法栈 data.py 的 s>=n break 语义对齐
        print(f"  Training data: {s}x{s} ...")
        r_t, c_t = compute_square_window_argmin(A, s)
        R_h = n - s + 1
        data[s] = {"r_target": r_t.flatten().to(torch.int32),
                    "c_target": c_t.flatten().to(torch.int32),
                    "R_h": R_h, "R_w": R_h, "s": s}
    torch.save(data, cache_file)
    return data

# ============================================================
# 3. SEED GRID STATISTICS
# ============================================================
def build_seed_grid_stats(r_in, c_in, r_target, c_target, R_h, R_w, G):
    N = r_in.numel()
    r_flat, c_flat = r_in.float().flatten(), c_in.float().flatten()
    r_t_flat, c_t_flat = r_target.flatten().float(), c_target.flatten().float()
    cell_h, cell_w = R_h / G, R_w / G
    gi = (r_flat / cell_h).long().clamp(0, G - 1)
    gj = (c_flat / cell_w).long().clamp(0, G - 1)
    cell_id = gi * G + gj
    order = torch.argsort(cell_id)
    sorted_cell = cell_id[order].cpu()
    X_stats = torch.zeros(G, G, 6, device=DEVICE)
    Y_stats = torch.zeros(G, G, 6, device=DEVICE)
    pos = 0
    while pos < N:
        cur_cell = int(sorted_cell[pos].item())
        end = pos + 1
        while end < N and sorted_cell[end].item() == cur_cell: end += 1
        idx = order[pos:end]
        gi_c, gj_c = divmod(cur_cell, G)
        rc, cc = r_flat[idx], c_flat[idx]
        rtc, ctc = r_t_flat[idx], c_t_flat[idx]
        X_stats[gi_c, gj_c, 0] = rc.numel()
        X_stats[gi_c, gj_c, 1] = rc.sum()
        X_stats[gi_c, gj_c, 2] = cc.sum()
        X_stats[gi_c, gj_c, 3] = (rc * rc).sum()
        X_stats[gi_c, gj_c, 4] = (cc * cc).sum()
        X_stats[gi_c, gj_c, 5] = (rc * cc).sum()
        Y_stats[gi_c, gj_c, 0] = rtc.sum()
        Y_stats[gi_c, gj_c, 1] = (rc * rtc).sum()
        Y_stats[gi_c, gj_c, 2] = (cc * rtc).sum()
        Y_stats[gi_c, gj_c, 3] = ctc.sum()
        Y_stats[gi_c, gj_c, 4] = (rc * ctc).sum()
        Y_stats[gi_c, gj_c, 5] = (cc * ctc).sum()
        pos = end
    return X_stats, Y_stats, cell_h, cell_w

def build_all_seed_grids(training_data, G=G0):
    cache_x = CACHE_DIR / f"{DATASET}_seed_X_n{MATRIX_N}_G{G}.pt"
    cache_y = CACHE_DIR / f"{DATASET}_seed_Y_n{MATRIX_N}_G{G}.pt"
    if cache_x.exists() and cache_y.exists():
        X_all = torch.load(cache_x, map_location=DEVICE, weights_only=False)
        Y_all = torch.load(cache_y, map_location=DEVICE, weights_only=False)
        return X_all, Y_all
    X_all, Y_all = {}, {}
    for s, d in training_data.items():
        R_h, R_w = d["R_h"], d["R_w"]
        rr = torch.arange(R_h, device=DEVICE)[:, None].repeat(1, R_w).flatten()
        cc = torch.arange(R_w, device=DEVICE)[None, :].repeat(R_h, 1).flatten()
        print(f"  Seed grid {s}x{s}: {R_h*R_w} points ...")
        X_stats, Y_stats, cell_h, cell_w = build_seed_grid_stats(
            rr, cc, d["r_target"], d["c_target"], R_h, R_w, G)
        X_all[s] = {"stats": X_stats, "cell_h": cell_h, "cell_w": cell_w, "R_h": R_h, "R_w": R_w}
        Y_all[s] = {"stats": Y_stats, "cell_h": cell_h, "cell_w": cell_w, "R_h": R_h, "R_w": R_w, "s": s}
        d["cell_h"], d["cell_w"] = cell_h, cell_w
    torch.save(X_all, cache_x); torch.save(Y_all, cache_y)
    return X_all, Y_all

# ============================================================
# Funnel instrumentation (补实验2 E7) — enabled by EXP_INSTRUMENT=1
# ============================================================
_FUNNEL_CTX = {"theta": 0, "s": 0}
_FUNNEL_EVENTS = []   # per verification call: kind, n_corner, n_stride, n_full, area, passed

def _funnel_begin(theta, s):
    _FUNNEL_CTX["theta"], _FUNNEL_CTX["s"] = theta, s

def _funnel_dump_csv(path):
    import csv as _csv
    agg = {}
    for ev in _FUNNEL_EVENTS:
        key = (ev["theta"], ev["s"])
        a = agg.setdefault(key, {"n_calls": 0, "n_corner": 0, "n_stride": 0,
                                 "n_full": 0, "n_full_pass": 0, "area_sum": 0,
                                 "area_max": 0, "area_cnt": 0})
        a["n_calls"] += 1
        a["n_corner"] += ev["n_corner"]
        a["n_stride"] += ev["n_stride"]
        a["n_full"] += ev["n_full"]
        if ev["n_full"] > 0:
            a["n_full_pass"] += 1 if ev["passed"] else 0
            a["area_sum"] += ev["area"]; a["area_max"] = max(a["area_max"], ev["area"])
            a["area_cnt"] += 1
    with open(path, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["theta", "s", "n_calls", "n_corner", "n_stride_samples",
                    "n_full_scans", "n_full_pass", "area_mean", "area_max"])
        for (theta, s), a in sorted(agg.items()):
            w.writerow([theta, s, a["n_calls"], a["n_corner"], a["n_stride"],
                        a["n_full"], a["n_full_pass"],
                        f"{a['area_sum'] / max(a['area_cnt'], 1):.1f}", a["area_max"]])

# ============================================================
# 4. OLS FITTING
# ============================================================
def fit_linear_from_stats(stats_X, stats_Y, r0, c0, L_r, L_c):
    N_val = float(stats_X[0].item())
    if N_val < 2:
        return torch.zeros(3, 2, device=DEVICE), r0, max(L_r, 1.0), c0, max(L_c, 1.0)
    L_r = max(L_r, 1.0); L_c = max(L_c, 1.0)
    Sr, Sc = stats_X[1].item(), stats_X[2].item()
    Sr2, Sc2, Src = stats_X[3].item(), stats_X[4].item(), stats_X[5].item()
    SYr, SrYr, ScYr = stats_Y[0].item(), stats_Y[1].item(), stats_Y[2].item()
    SYc, SrYc, ScYc = stats_Y[3].item(), stats_Y[4].item(), stats_Y[5].item()
    # Parallel Axis Theorem
    Sr_n   = (Sr - N_val * r0) / L_r
    Sc_n   = (Sc - N_val * c0) / L_c
    Sr2_n  = (Sr2 - 2 * r0 * Sr + N_val * r0 * r0) / (L_r * L_r)
    Sc2_n  = (Sc2 - 2 * c0 * Sc + N_val * c0 * c0) / (L_c * L_c)
    Src_n  = (Src - c0 * Sr - r0 * Sc + N_val * r0 * c0) / (L_r * L_c)
    SrYr_n = (SrYr - r0 * SYr) / L_r
    ScYr_n = (ScYr - c0 * SYr) / L_c
    SrYc_n = (SrYc - r0 * SYc) / L_r
    ScYc_n = (ScYc - c0 * SYc) / L_c
    XtX = torch.tensor([[N_val, Sr_n, Sc_n],[Sr_n, Sr2_n, Src_n],[Sc_n, Src_n, Sc2_n]], device=DEVICE)
    XtY_r = torch.tensor([SYr, SrYr_n, ScYr_n], device=DEVICE)
    XtY_c = torch.tensor([SYc, SrYc_n, ScYc_n], device=DEVICE)
    # Ridge must stay tiny: with exact stats a constant-target cell has exact
    # solution W=[t,0,0]; ridge=1e-3*diag pulls it by ~2.7e-3*|t| (phi ~5.6 at
    # t=2077) -> false poison at large scales. 1e-6 keeps conditioning sane
    # with pull ~1e-6*|t| (verified: phi 5.62 -> 0.006 on a s=2048 cell).
    ridge = 1e-6 * max(XtX[1,1].item(), XtX[2,2].item(), 1.0)
    I = torch.eye(3, device=DEVICE) * ridge
    try:
        W_r = torch.linalg.solve(XtX + I, XtY_r)
        W_c = torch.linalg.solve(XtX + I, XtY_c)
    except Exception:
        W_r = torch.tensor([SYr / N_val, 0.0, 0.0], device=DEVICE)
        W_c = torch.tensor([SYc / N_val, 0.0, 0.0], device=DEVICE)
    return torch.stack([W_r, W_c], dim=1), r0, L_r, c0, L_c

def compute_phi_full(W, r0, L_r, c0, L_c, r_in, c_in, r_target, c_target):
    L_r = max(L_r, 1.0); L_c = max(L_c, 1.0)
    r_norm = (r_in.float() - r0) / L_r
    c_norm = (c_in.float() - c0) / L_c
    r_pred = W[0,0] + W[1,0]*r_norm + W[2,0]*c_norm
    c_pred = W[0,1] + W[1,1]*r_norm + W[2,1]*c_norm
    dr = (r_pred - r_target.float()).abs()
    dc = (c_pred - c_target.float()).abs()
    return float(max(dr.max().item(), dc.max().item()))

def _get_2d_training(d):
    if "r_target_2d" not in d:
        d["r_target_2d"] = d["r_target"].reshape(d["R_h"], d["R_w"])
        d["c_target_2d"] = d["c_target"].reshape(d["R_h"], d["R_w"])

def _collect_points_in_region(d, gi_min, gi_max, gj_min, gj_max, G):
    _get_2d_training(d)
    R_h, R_w = d["R_h"], d["R_w"]
    cell_h, cell_w = R_h / G, R_w / G
    # 上界用 ceil: 路由器覆盖 int(sq/cell)<gi_max 的行/列; cell 为小数时
    # floor 截断会把顶边界行排除出证书区 (被路由却无证书覆盖 → 潜在漏检)
    r_min_in = int(gi_min * cell_h); r_max_in = min(int(math.ceil(gi_max * cell_h)), R_h)
    c_min_in = int(gj_min * cell_w); c_max_in = min(int(math.ceil(gj_max * cell_w)), R_w)
    if r_min_in >= r_max_in or c_min_in >= c_max_in:
        return (torch.empty(0, device=DEVICE),)*4
    r_t_region = d["r_target_2d"][r_min_in:r_max_in, c_min_in:c_max_in]
    c_t_region = d["c_target_2d"][r_min_in:r_max_in, c_min_in:c_max_in]
    r_coords = torch.arange(r_min_in, r_max_in, device=DEVICE, dtype=torch.float32)
    c_coords = torch.arange(c_min_in, c_max_in, device=DEVICE, dtype=torch.float32)
    rr = r_coords[:, None].expand(r_max_in - r_min_in, c_max_in - c_min_in).flatten()
    cc = c_coords[None, :].expand(r_max_in - r_min_in, c_max_in - c_min_in).flatten()
    return rr, cc, r_t_region.flatten().float(), c_t_region.flatten().float()

def compute_phi_with_early_rejection(W, r0, L_r, c0, L_c, d, gi_min, gi_max, gj_min, gj_max, G, theta):
    r_in, c_in, r_t, c_t = _collect_points_in_region(d, gi_min, gi_max, gj_min, gj_max, G)
    N_pts = r_in.numel()
    if N_pts < 2: return 0.0, True
    L_r_safe = max(L_r, 1.0); L_c_safe = max(L_c, 1.0)

    # ---- funnel instrumentation (补实验2 E7) ----
    def _funnel_record(n_corner, n_stride, n_full, area, passed):
        if EXP_INSTRUMENT:
            _FUNNEL_EVENTS.append({"theta": _FUNNEL_CTX["theta"], "s": _FUNNEL_CTX["s"],
                                   "n_corner": n_corner, "n_stride": n_stride,
                                   "n_full": n_full, "area": area, "passed": passed})
    region_area = (gi_max - gi_min) * (gj_max - gj_min) * d.get("cell_h", 1) * d.get("cell_w", 1)

    # Step 1: corners
    r_min_v, r_max_v = r_in.min().item(), r_in.max().item()
    c_min_v, c_max_v = c_in.min().item(), c_in.max().item()
    corners_r = torch.tensor([r_min_v, r_min_v, r_max_v, r_max_v], device=DEVICE)
    corners_c = torch.tensor([c_min_v, c_max_v, c_min_v, c_max_v], device=DEVICE)
    n_corner = 0
    for i in range(4):
        cr, cc = corners_r[i], corners_c[i]
        dist = (r_in - cr)**2 + (c_in - cc)**2
        ni = dist.argmin().item()
        rn = (r_in[ni].item() - r0) / L_r_safe
        cn = (c_in[ni].item() - c0) / L_c_safe
        rpv = W[0,0] + W[1,0]*rn + W[2,0]*cn
        cpv = W[0,1] + W[1,1]*rn + W[2,1]*cn
        n_corner += 1
        if max(abs(rpv.item() - r_t[ni].item()), abs(cpv.item() - c_t[ni].item())) > theta:
            _funnel_record(n_corner, 0, 0, region_area, False)
            return max(abs(rpv.item() - r_t[ni].item()), abs(cpv.item() - c_t[ni].item())), False
    # Step 2: strided sampling
    R_h_er, R_w_er = d["R_h"], d.get("R_w", d["R_h"])
    cell_h = d.get("cell_h", R_h_er / G); cell_w = d.get("cell_w", R_w_er / G)
    rmi = int(gi_min * cell_h); rma = int(min(gi_max * cell_h, R_h_er))
    cmi = int(gj_min * cell_w); cma = int(min(gj_max * cell_w, R_w_er))
    region_h, region_w = rma - rmi, cma - cmi
    stride = 4
    row_idx = torch.arange(0, region_h, stride, device=DEVICE)
    col_idx = torch.arange(0, region_w, stride, device=DEVICE)
    sample_flat = (row_idx[:, None] * region_w + col_idx[None, :]).flatten()
    sample_flat = sample_flat[sample_flat < N_pts]
    r_s, c_s = r_in[sample_flat], c_in[sample_flat]
    rt_s, ct_s = r_t[sample_flat], c_t[sample_flat]
    r_ns = (r_s - r0) / L_r_safe; c_ns = (c_s - c0) / L_c_safe
    r_ps = W[0,0] + W[1,0]*r_ns + W[2,0]*c_ns
    c_ps = W[0,1] + W[1,1]*r_ns + W[2,1]*c_ns
    max_err = max((r_ps - rt_s).abs().max().item(), (c_ps - ct_s).abs().max().item())
    if max_err > theta:
        _funnel_record(n_corner, int(sample_flat.numel()), 0, region_area, False)
        return max_err, False
    # Step 3: full
    phi = compute_phi_full(W, r0, L_r, c0, L_c, r_in, c_in, r_t, c_t)
    _funnel_record(n_corner, int(sample_flat.numel()), N_pts, region_area, phi <= theta)
    return phi, phi <= theta

# ============================================================
# 5. GREEDY EXPANSION
# ============================================================
def _compute_local_params(gi_min, gi_max, gj_min, gj_max, cell_h, cell_w):
    return (gi_min * cell_h, max((gi_max - gi_min) * cell_h, 1.0),
            gj_min * cell_w, max((gj_max - gj_min) * cell_w, 1.0))

def _merge_adjacent_rectangles(W_pool, covered_by, valid_mask, X_stats, Y_stats, d, theta, G):
    K = len(W_pool)
    if K <= 1 or K > 300: return W_pool
    R_h_m = d.get("R_h", 1); R_w_m = d.get("R_w", R_h_m)
    cell_h = d.get("cell_h", R_h_m / G); cell_w = d.get("cell_w", R_w_m / G)
    merged_flag = [False] * K; new_pool = []
    for i in range(K):
        if merged_flag[i]: continue
        ri = W_pool[i]; best_j = -1; best_phi = float("inf")
        best_W = best_bounds = None
        for j in range(i + 1, K):
            if merged_flag[j]: continue
            rj = W_pool[j]
            gimin = min(ri["gi_min"], rj["gi_min"]); gimax = max(ri["gi_max"], rj["gi_max"])
            gjmin = min(ri["gj_min"], rj["gj_min"]); gjmax = max(ri["gj_max"], rj["gj_max"])
            h_ov = ri["gi_min"] < rj["gi_max"] and ri["gi_max"] > rj["gi_min"]
            v_ov = ri["gj_min"] < rj["gj_max"] and ri["gj_max"] > rj["gj_min"]
            th = ri["gi_max"] == rj["gi_min"] or ri["gi_min"] == rj["gi_max"]
            tv = ri["gj_max"] == rj["gj_min"] or ri["gj_min"] == rj["gj_max"]
            if not ((h_ov and tv) or (v_ov and th) or (h_ov and v_ov)): continue
            merged_X = X_stats[gimin:gimax, gjmin:gjmax].sum(dim=(0,1)).clone()
            merged_Y = Y_stats[gimin:gimax, gjmin:gjmax].sum(dim=(0,1)).clone()
            r0m, Lrm, c0m, Lcm = _compute_local_params(gimin, gimax, gjmin, gjmax, cell_h, cell_w)
            Wn, r0f, Lrf, c0f, Lcf = fit_linear_from_stats(merged_X, merged_Y, r0m, c0m, Lrm, Lcm)
            phi_new, passed = compute_phi_with_early_rejection(
                Wn, r0f, Lrf, c0f, Lcf, d, gimin, gimax, gjmin, gjmax, G, theta)
            if passed and phi_new < best_phi:
                best_phi = phi_new; best_j = j
                best_W = (Wn, r0f, Lrf, c0f, Lcf)
                best_bounds = (gimin, gimax, gjmin, gjmax)
        if best_j >= 0:
            merged_flag[best_j] = True
            gimin, gimax, gjmin, gjmax = best_bounds
            for gi in range(gimin, gimax):
                for gj in range(gjmin, gjmax):
                    if valid_mask[gi, gj]: covered_by[gi, gj] = len(new_pool)
            new_pool.append({"W": best_W[0], "r0": best_W[1], "L_r": best_W[2], "c0": best_W[3],
                             "L_c": best_W[4], "phi": best_phi,
                             "gi_min": gimin, "gi_max": gimax, "gj_min": gjmin, "gj_max": gjmax})
        else:
            for gi in range(ri["gi_min"], ri["gi_max"]):
                for gj in range(ri["gj_min"], ri["gj_max"]):
                    if valid_mask[gi, gj]: covered_by[gi, gj] = len(new_pool)
            new_pool.append(ri)
    if len(new_pool) < K: print(f"      Merge: {K} -> {len(new_pool)} rects")
    return new_pool

def greedy_expand_4dir(d, X_stats_s, Y_stats_s, s, theta, G=G0):
    # v5 (FIXVER=6.4): 扩张用增量 φ 上界 (新条带全量 + 旧点漂移界) 免每步全量扫描;
    # 连续模式只吸收 φ≤θ 邻居 (防无条件吸收光栅洪泛 O(G²·n²) — E8c 16h 超时根因);
    # 注册/吸收后各做一次全量精确 φ (W_pool.phi = 真 φ)。v4 缓存携带旧语义, 必须失效。
    cache_file = CACHE_DIR / f"{DATASET}_greedy_models_v5_s{s}_G{G}_theta{theta}.pt"
    if cache_file.exists():
        data = torch.load(cache_file, map_location=DEVICE, weights_only=False)
        print(f"    Loaded cached: {data['K']} rects")
        return data
    R_h, R_w = d["R_h"], d.get("R_w", d["R_h"])
    cell_h = d.get("cell_h", R_h / G); cell_w = d.get("cell_w", R_w / G)
    N_grid = Y_stats_s[:,:,0]; valid_mask = N_grid > 0
    valid_cells = [(int(gi), int(gj)) for gi in range(G) for gj in range(G) if valid_mask[gi, gj]]
    uncovered = set(valid_cells)
    W_pool_list = []; covered_by = torch.full((G, G), -1, dtype=torch.int32, device=DEVICE)
    n_over_theta = 0; rect_id = 0
    N_grid_cpu = N_grid.cpu()
    valid_cells.sort(key=lambda c: N_grid_cpu[c[0], c[1]].item(), reverse=True)
    for seed in valid_cells:
        if seed not in uncovered: continue
        gi_min, gi_max = seed[0], seed[0] + 1
        gj_min, gj_max = seed[1], seed[1] + 1
        cur_X = X_stats_s[gi_min:gi_max, gj_min:gj_max].sum(dim=(0,1)).clone()
        cur_Y = Y_stats_s[gi_min:gi_max, gj_min:gj_max].sum(dim=(0,1)).clone()
        r0_seed, L_r_seed, c0_seed, L_c_seed = _compute_local_params(gi_min, gi_max, gj_min, gj_max, cell_h, cell_w)
        W_cur, r0_cur, Lr_cur, c0_cur, Lc_cur = fit_linear_from_stats(cur_X, cur_Y, r0_seed, c0_seed, L_r_seed, L_c_seed)
        phi_init, passed_init = compute_phi_with_early_rejection(
            W_cur, r0_cur, Lr_cur, c0_cur, Lc_cur, d, gi_min, gi_max, gj_min, gj_max, G, theta)
        if not passed_init: uncovered.discard(seed); n_over_theta += 1; continue
        # 增量 φ 上界 (FIXVER=6.4): 每步只精确扫新条带 O(条带), 旧矩形点用平面漂移界
        # 外推; 上界≤θ 免全量扫描 (接受判定与精确版一致), 否则回退全量精确扫描。
        phi_ub = phi_init; expanded = True
        while expanded:
            expanded = False; best_dir = None; best_phi = float("inf")
            best_W = best_X = best_Y = best_bounds = None
            candidates = []
            if gi_min > 0: candidates.append(("up", gi_min - 1, gi_min, gj_min, gj_max))
            if gi_max < G: candidates.append(("down", gi_max, gi_max + 1, gj_min, gj_max))
            if gj_min > 0: candidates.append(("left", gi_min, gi_max, gj_min - 1, gj_min))
            if gj_max < G: candidates.append(("right", gi_min, gi_max, gj_max, gj_max + 1))
            candidates.sort(key=lambda c: abs((c[2]-c[1]) - (c[4]-c[3])))
            for dname, gimin_new, gimax_new, gjmin_new, gjmax_new in candidates:
                new_mask = valid_mask[gimin_new:gimax_new, gjmin_new:gjmax_new]
                if not new_mask.any(): continue
                target_cells = [(gi, gj) for gi in range(gimin_new, gimax_new)
                                for gj in range(gjmin_new, gjmax_new) if valid_mask[gi, gj]]
                if not any(cell in uncovered for cell in target_cells): continue
                new_X = X_stats_s[gimin_new:gimax_new, gjmin_new:gjmax_new].sum(dim=(0,1)).clone()
                new_Y = Y_stats_s[gimin_new:gimax_new, gjmin_new:gjmax_new].sum(dim=(0,1)).clone()
                merged_X = cur_X + new_X; merged_Y = cur_Y + new_Y
                if dname == "up": bnd = (gimin_new, gi_max, gj_min, gj_max)
                elif dname == "down": bnd = (gi_min, gimax_new, gj_min, gj_max)
                elif dname == "left": bnd = (gi_min, gi_max, gjmin_new, gj_max)
                else: bnd = (gi_min, gi_max, gj_min, gjmax_new)
                r0_new, L_r_new, c0_new, L_c_new = _compute_local_params(bnd[0], bnd[1], bnd[2], bnd[3], cell_h, cell_w)
                W_new, r0_f, Lr_f, c0_f, Lc_f = fit_linear_from_stats(merged_X, merged_Y, r0_new, c0_new, L_r_new, L_c_new)
                # ---- FIXVER=6.4 增量 φ 上界: 条带全量 + 旧点漂移界 (免全量扫描) ----
                sr_in, sc_in, sr_t, sc_t = _collect_points_in_region(
                    d, gimin_new, gimax_new, gjmin_new, gjmax_new, G)
                strip_phi = 0.0
                if sr_in.numel() > 0:
                    strip_phi = compute_phi_full(W_new, r0_f, Lr_f, c0_f, Lc_f,
                                                 sr_in, sc_in, sr_t, sc_t)
                dW0r = abs(W_new[0,0].item() - W_cur[0,0].item())
                dW1r = abs(W_new[1,0].item() - W_cur[1,0].item())
                dW2r = abs(W_new[2,0].item() - W_cur[2,0].item())
                dW0c = abs(W_new[0,1].item() - W_cur[0,1].item())
                dW1c = abs(W_new[1,1].item() - W_cur[1,1].item())
                dW2c = abs(W_new[2,1].item() - W_cur[2,1].item())
                drift_r = (dW0r + dW1r + abs(W_new[1,0].item()) * cell_h / Lr_cur
                           + dW2r + abs(W_new[2,0].item()) * cell_w / Lc_cur)
                drift_c = (dW0c + dW1c + abs(W_new[1,1].item()) * cell_h / Lr_cur
                           + dW2c + abs(W_new[2,1].item()) * cell_w / Lc_cur)
                phi_ub_new = max(phi_ub + max(drift_r, drift_c), strip_phi)
                if phi_ub_new <= theta:
                    # 上界 ≤ θ ⇒ 真 φ ≤ θ: 免全量扫描 (接受判定与精确版一致)
                    passed, phi_new = True, phi_ub_new
                else:
                    # 边界松弛 → 回退全量精确扫描 (φ_ub 以精确 φ 重置)
                    phi_new, passed = compute_phi_with_early_rejection(
                        W_new, r0_f, Lr_f, c0_f, Lc_f, d, bnd[0], bnd[1], bnd[2], bnd[3], G, theta)
                if passed and phi_new < best_phi:
                    best_phi = phi_new; best_dir = dname
                    best_W = (W_new, r0_f, Lr_f, c0_f, Lc_f)
                    best_X, best_Y = merged_X, merged_Y; best_bounds = bnd
            if best_dir is not None:
                gi_min, gi_max, gj_min, gj_max = best_bounds
                cur_X, cur_Y = best_X, best_Y
                W_cur, r0_cur, Lr_cur, c0_cur, Lc_cur = best_W
                phi_ub = best_phi; expanded = True
        cells_in_rect = []
        for gi in range(gi_min, gi_max):
            for gj in range(gj_min, gj_max):
                if valid_mask[gi, gj]: cells_in_rect.append((gi, gj)); covered_by[gi, gj] = rect_id
        if len(cells_in_rect) > 0:
            r0_final, L_r_final, c0_final, L_c_final = _compute_local_params(gi_min, gi_max, gj_min, gj_max, cell_h, cell_w)
            final_X = X_stats_s[gi_min:gi_max, gj_min:gj_max].sum(dim=(0,1)).clone()
            final_Y = Y_stats_s[gi_min:gi_max, gj_min:gj_max].sum(dim=(0,1)).clone()
            final_W, r0_f, Lr_f, c0_f, Lc_f = fit_linear_from_stats(final_X, final_Y, r0_final, c0_final, L_r_final, L_c_final)
            # FIXVER=6.4: 注册前一次全量精确 φ (W_pool.phi = 最终矩形真 φ, 非扩张期上界)
            phi_final, _ = compute_phi_with_early_rejection(
                final_W, r0_f, Lr_f, c0_f, Lc_f, d, gi_min, gi_max, gj_min, gj_max, G, theta)
            W_pool_list.append({"W": final_W, "r0": r0_f, "L_r": Lr_f, "c0": c0_f, "L_c": Lc_f,
                                "phi": phi_final, "gi_min": gi_min, "gi_max": gi_max,
                                "gj_min": gj_min, "gj_max": gj_max})
            uncovered -= set(cells_in_rect); rect_id += 1
    W_pool_list = _merge_adjacent_rectangles(W_pool_list, covered_by, valid_mask, X_stats_s, Y_stats_s, d, theta, G)

    # ---- Continuous refinement (fill gaps by expanding rectangles) ----
    if TRAIN_MODE == "continuous":
        print(f"      Continuous refinement: {n_over_theta} poison cells before")
        refined = 0
        for gi in range(G):
            for gj in range(G):
                if valid_mask[gi, gj] and covered_by[gi, gj] < 0:
                    # Poison cell — try to merge into best adjacent rectangle
                    best_rid, best_phi = -1, float("inf")
                    for dgi, dgj in [(-1,0),(1,0),(0,-1),(0,1)]:
                        ni, nj = gi+dgi, gj+dgj
                        if 0 <= ni < G and 0 <= nj < G and covered_by[ni, nj] >= 0:
                            rid = int(covered_by[ni, nj].item())
                            if rid < 0 or rid >= len(W_pool_list): continue
                            # Try adding this cell to rect rid
                            r = W_pool_list[rid]
                            gim = min(r["gi_min"], gi); gimax = max(r["gi_max"], gi+1)
                            gjmin = min(r["gj_min"], gj); gjmax = max(r["gj_max"], gj+1)
                            merged_X = X_stats_s[gim:gimax, gjmin:gjmax].sum(dim=(0,1)).clone()
                            merged_Y = Y_stats_s[gim:gimax, gjmin:gjmax].sum(dim=(0,1)).clone()
                            r0m, Lrm, c0m, Lcm = _compute_local_params(gim, gimax, gjmin, gjmax, cell_h, cell_w)
                            Wn, r0f, Lrf, c0f, Lcf = fit_linear_from_stats(merged_X, merged_Y, r0m, c0m, Lrm, Lcm)
                            # FIXVER=6.4: 增量 φ 上界替代全量扫描 — 条带=毒药格自身,
                            # 矩形旧点用漂移界外推 (并入单格 ⇔ 一次单格扩张, 界同成立);
                            # 上界≤θ ⇒ 真 φ≤θ (接受判定与精确版一致), 上界>θ 保守拒绝
                            # (格保持 -1, 查询端递归兜底; 接受集 ⊆ 精确版)。
                            sr_in, sc_in, sr_t, sc_t = _collect_points_in_region(d, gi, gi+1, gj, gj+1, G)
                            strip_phi = 0.0
                            if sr_in.numel() > 0:
                                strip_phi = compute_phi_full(Wn, r0f, Lrf, c0f, Lcf, sr_in, sc_in, sr_t, sc_t)
                            dW0r = abs(Wn[0,0].item() - r["W"][0,0].item())
                            dW1r = abs(Wn[1,0].item() - r["W"][1,0].item())
                            dW2r = abs(Wn[2,0].item() - r["W"][2,0].item())
                            dW0c = abs(Wn[0,1].item() - r["W"][0,1].item())
                            dW1c = abs(Wn[1,1].item() - r["W"][1,1].item())
                            dW2c = abs(Wn[2,1].item() - r["W"][2,1].item())
                            drift_r = (dW0r + dW1r + abs(Wn[1,0].item()) * cell_h / r["L_r"]
                                       + dW2r + abs(Wn[2,0].item()) * cell_w / r["L_c"])
                            drift_c = (dW0c + dW1c + abs(Wn[1,1].item()) * cell_h / r["L_r"]
                                       + dW2c + abs(Wn[2,1].item()) * cell_w / r["L_c"])
                            phi_ub_new = max(strip_phi, float(r["phi"]) + max(drift_r, drift_c))
                            if phi_ub_new <= theta and phi_ub_new < best_phi:
                                best_phi, best_rid = phi_ub_new, rid
                    if best_rid >= 0 and best_phi <= theta:
                        r = W_pool_list[best_rid]
                        r["gi_min"] = min(r["gi_min"], gi); r["gi_max"] = max(r["gi_max"], gi+1)
                        r["gj_min"] = min(r["gj_min"], gj); r["gj_max"] = max(r["gj_max"], gj+1)
                        # Re-fit
                        gim, gimax = r["gi_min"], r["gi_max"]
                        gjmin, gjmax = r["gj_min"], r["gj_max"]
                        merged_X = X_stats_s[gim:gimax, gjmin:gjmax].sum(dim=(0,1)).clone()
                        merged_Y = Y_stats_s[gim:gimax, gjmin:gjmax].sum(dim=(0,1)).clone()
                        r0m, Lrm, c0m, Lcm = _compute_local_params(gim, gimax, gjmin, gjmax, cell_h, cell_w)
                        Wn, r0f, Lrf, c0f, Lcf = fit_linear_from_stats(merged_X, merged_Y, r0m, c0m, Lrm, Lcm)
                        r["W"], r["r0"], r["L_r"], r["c0"], r["L_c"] = Wn, r0f, Lrf, c0f, Lcf
                        # 吸收成功: 一次全量精确 φ (保持 W_pool.phi = 真 φ, 即下一格漂移界基准)
                        phi_abs, _ = compute_phi_with_early_rejection(
                            Wn, r0f, Lrf, c0f, Lcf, d,
                            r["gi_min"], r["gi_max"], r["gj_min"], r["gj_max"], G, theta)
                        r["phi"] = phi_abs
                        covered_by[gi, gj] = best_rid
                        refined += 1
        n_over_theta -= refined
        print(f"      Continuous refinement: absorbed {refined} poison cells, {n_over_theta} remain")

    result = {"W_ptr": covered_by, "W_pool": W_pool_list, "K": len(W_pool_list),
              "n_over_theta": n_over_theta, "cell_h": cell_h, "cell_w": cell_w,
              "R_h": R_h, "R_w": d.get("R_w", R_h), "s": s, "theta": theta, "G": G}
    torch.save(result, cache_file)
    return result

def build_all_greedy_models(training_data, X_all, Y_all, theta):
    all_models = {}
    for s in sorted(training_data.keys()):
        d = training_data[s]
        X_stats_s = X_all[s]["stats"]; Y_stats_s = Y_all[s]["stats"]
        print(f"  Greedy {s}x{s}: {d['R_h']*d['R_w']} pts ...")
        _funnel_begin(theta, s)
        model = greedy_expand_4dir(d, X_stats_s, Y_stats_s, s, theta, G0)
        all_models[s] = model
        max_phi = max(r["phi"] for r in model["W_pool"]) if model["W_pool"] else 0
        print(f"    K={model['K']}, max_phi={max_phi:.1f}, poison={model.get('n_over_theta',0)}")
    return all_models

# ============================================================
# 6. MODEL COMPRESSION
# ============================================================
def compress_models(all_models, training_data=None):
    """压缩模型。PHI_CERT=1 时: 用量化后(f16)权重重算每个矩形的 Chebyshev 误差
    φ_q, 存储 ⌈φ_q + 0.5⌉ (= ⌈φ_q⌉ + 1 = 论文 ρ = φ + δ_q, δ_q = 1)。
    这使导出证书覆盖"发布权重 + 整数取整", C++ 端 radius = 存储的 φ_cert 即为安全扫描半径。"""
    compressed = {}
    for s, model in all_models.items():
        K = model["K"]; pool = model["W_pool"]
        cell_h = model["cell_h"]; cell_w = model["cell_w"]
        if K == 0:
            compressed[s] = {"W_ptr": model["W_ptr"].to(torch.int16),
                             "rect_W": torch.zeros(0,3,2,dtype=torch.float16,device=DEVICE),
                             "rect_phi": torch.zeros(0,dtype=torch.uint8,device=DEVICE),
                             "rect_bounds": torch.zeros(0,4,dtype=torch.uint8,device=DEVICE),
                             "cell_h": cell_h, "cell_w": cell_w, "R_h": model["R_h"],
                             "R_w": model["R_w"], "s": s, "K": 0}
            continue
        if PHI_CERT and training_data is not None:
            d = training_data[s]
            G = model["G"]
            n_up = 0; max_cert = 0; n_drop = 0
            drop = [False] * K
            for i, r in enumerate(pool):
                Wq = r["W"].to(torch.float16)
                r0p, Lrp, c0p, Lcp = _compute_local_params(
                    r["gi_min"], r["gi_max"], r["gj_min"], r["gj_max"], cell_h, cell_w)
                rr, cc, rt, ct = _collect_points_in_region(
                    d, r["gi_min"], r["gi_max"], r["gj_min"], r["gj_max"], G)
                if rr.numel() >= 2:
                    phi_q = compute_phi_full(Wq, r0p, Lrp, c0p, Lcp, rr, cc, rt, ct)
                else:
                    phi_q = float(r["phi"])
                # 饱和守卫 (E4 [6/6] 根因修复): φ_q > 253.5 时 ⌈φ_q+0.5⌉ ≥ 255,
                # uint8 证书无余量 (封顶截断 → C++ 扫描半径不足 → 值错)。阈值取
                # 253.5 而非 254.5: 留 1 格余量, 且保证 max radius ≤ 254
                # (255 饱和 WARNING 永远不合法触发)。被守卫矩形导出时置为
                # poison (W_ptr=-1 → 查询端整块暴力扫描), bin 格式/读取端不变。
                if phi_q > 253.5:
                    drop[i] = True
                    n_drop += 1
                    continue
                phi_cert = min(int(math.ceil(phi_q + 0.5)), 255)
                if phi_cert > min(int(r["phi"]), 255): n_up += 1
                max_cert = max(max_cert, phi_cert)
                r["phi"] = float(phi_cert)
            if n_drop > 0:
                # 重建矩形池 + W_ptr id 重映射 (旧 id → 新 id; 被删格 → -1)
                keep_ids = [i for i in range(K) if not drop[i]]
                remap = torch.full((K + 1,), -1, dtype=torch.int64, device=DEVICE)
                remap[torch.tensor(keep_ids, dtype=torch.int64, device=DEVICE)] = \
                    torch.arange(len(keep_ids), dtype=torch.int64, device=DEVICE)
                W_ptr_old = model["W_ptr"].to(torch.int64)
                mask = W_ptr_old >= 0
                model["W_ptr"] = torch.where(mask, remap[W_ptr_old], W_ptr_old).to(torch.int16)
                pool[:] = [pool[i] for i in keep_ids]
                K = len(pool)
            print(f"      PHI_CERT (s={s}): {n_up}/{K} rects enlarged, max radius={max_cert}"
                  + (f", {n_drop} dropped (φ_q>253.5 → W_ptr=-1 暴力兜底)" if n_drop > 0 else ""))
            if max_cert >= 255:
                print("      WARNING: phi_cert saturates uint8 (255) — certificate truncated!")
        rect_W = torch.zeros(K,3,2,dtype=torch.float16,device=DEVICE)
        rect_phi = torch.zeros(K,dtype=torch.uint8,device=DEVICE)
        rect_bounds = torch.zeros(K,4,dtype=torch.uint8,device=DEVICE)
        for i, r in enumerate(pool):
            rect_W[i] = r["W"].to(torch.float16)
            rect_phi[i] = min(int(r["phi"]), 255)
            rect_bounds[i,0] = r["gi_min"]
            rect_bounds[i,1] = r["gi_max"] - 1   # uint8: store [0,255]
            rect_bounds[i,2] = r["gj_min"]
            rect_bounds[i,3] = r["gj_max"] - 1
        W_ptr = model["W_ptr"].to(torch.int16) if K < 32768 else model["W_ptr"]
        compressed[s] = {"W_ptr": W_ptr, "rect_W": rect_W, "rect_phi": rect_phi,
                         "rect_bounds": rect_bounds, "cell_h": cell_h, "cell_w": cell_w,
                         "R_h": model["R_h"], "R_w": model["R_w"], "s": s, "K": K}
    return compressed

def calc_compressed_storage_mb(compressed_models):
    total = 0
    for m in compressed_models.values():
        total += m["W_ptr"].numel() * m["W_ptr"].element_size()
        total += m["rect_W"].numel() * 2
        total += m["rect_phi"].numel() * 1
        total += m["rect_bounds"].numel() * 1
    return total / 1e6

# ============================================================
# 6.5. CDF OUTPUT FLATTENING
# ============================================================
def build_argmin_cdf(training_data, n=MATRIX_N):
    """Build inverse-CDF lookup from s=16 argmin distribution.

    Problem: argmin positions cluster in data hotspots (e.g., mountain ridges).
    Direct regression on clustered targets → large φ → poison cells.

    Solution: train model to predict CDF-percentile instead of physical coordinate.
    CDF "flattens" the output distribution — uniform targets → easy linear fit.

    Returns (inv_cdf_r, inv_cdf_c): int32[n] tables.
    inv_cdf_r[bin] = physical row where CDF percentile ≈ bin/n.
    At query time: pred_bin → inv_cdf_r[pred_bin] → physical row → scan window.
    """
    s_min = 16  # smallest scale, covers all argmin diversity
    d = training_data[s_min]
    r_t = d["r_target"].numpy()  # physical row of argmin
    c_t = d["c_target"].numpy()  # physical col of argmin

    # Histogram: how often does each row/col host the minimum?
    hist_r = np.bincount(r_t, minlength=n).astype(np.float64)
    hist_c = np.bincount(c_t, minlength=n).astype(np.float64)
    total = len(r_t)

    # CDF: cumulative distribution, range [0, 1]
    cdf_r = np.cumsum(hist_r) / total
    cdf_c = np.cumsum(hist_c) / total

    # Inverse CDF: for each discrete bin in [0, n-1], map back to physical coord
    inv_r = np.zeros(n, dtype=np.int32)
    inv_c = np.zeros(n, dtype=np.int32)
    for phys in range(n):
        bin_idx = int(cdf_r[phys] * (n - 1))
        inv_r[bin_idx] = phys
        bin_idx = int(cdf_c[phys] * (n - 1))
        inv_c[bin_idx] = phys
    # Fill gaps: bins without an exact CDF match inherit the previous value
    for i in range(1, n):
        if inv_r[i] == 0 and i > 0:
            inv_r[i] = inv_r[i - 1]
        if inv_c[i] == 0 and i > 0:
            inv_c[i] = inv_c[i - 1]

    print(f"\n  CDF tables built from s={s_min} ({total} argmin points)")
    print(f"    Row histogram: min={hist_r.min():.0f} max={hist_r.max():.0f} "
          f"nonzero={np.count_nonzero(hist_r)}/{n}")
    print(f"    Col histogram: min={hist_c.min():.0f} max={hist_c.max():.0f} "
          f"nonzero={np.count_nonzero(hist_c)}/{n}")

    # Check: what % of argmins are in the top-100 rows/cols?
    top_r = np.sum(np.sort(hist_r)[-100:]) / total * 100
    top_c = np.sum(np.sort(hist_c)[-100:]) / total * 100
    print(f"    Top-100 rows hold {top_r:.1f}% of argmins, top-100 cols hold {top_c:.1f}%")

    return inv_r, inv_c


def apply_cdf_transform(training_data, inv_cdf_r, inv_cdf_c, n=MATRIX_N):
    """Transform training labels: physical → CDF-percentile scaled to [0, n-1].

    For each scale's training targets, map physical argmin coords to CDF bins.
    Model learns: f(r_input, c_input) → (CDF_bin_r, CDF_bin_c).
    At query: predict → CDF bin → inv_cdf[bin] → physical → scan window.
    """
    # Build forward CDF: physical → bin
    # Inverse of inv_cdf: for each physical coord, find its CDF bin
    fwd_r = np.zeros(n, dtype=np.int32)
    fwd_c = np.zeros(n, dtype=np.int32)
    for bin_idx in range(n):
        phys = inv_cdf_r[bin_idx]
        fwd_r[phys] = bin_idx
        phys = inv_cdf_c[bin_idx]
        fwd_c[phys] = bin_idx
    # Fill gaps in forward mapping
    last_r, last_c = 0, 0
    for phys in range(n):
        if fwd_r[phys] == 0 and phys > 0:
            fwd_r[phys] = last_r
        else:
            last_r = fwd_r[phys]
        if fwd_c[phys] == 0 and phys > 0:
            fwd_c[phys] = last_c
        else:
            last_c = fwd_c[phys]

    for s, d in training_data.items():
        r_phys = d["r_target"].numpy()
        c_phys = d["c_target"].numpy()
        d["r_target"] = torch.from_numpy(fwd_r[r_phys].astype(np.int32)).to(DEVICE)
        d["c_target"] = torch.from_numpy(fwd_c[c_phys].astype(np.int32)).to(DEVICE)
        if "r_target_2d" in d:
            del d["r_target_2d"]
            del d["c_target_2d"]

    print(f"  CDF transform applied to {len(training_data)} scales")
    return training_data


# ============================================================
# 7. BD+mini-ST
# ============================================================
class BlockDecompWithMiniST:
    def __init__(self, A, B=32):
        self.A = A; self.B = B; self.n = n = A.shape[0]; self.A_flat = A.flatten()
        self.nb = (n + B - 1) // B
        cache_file = TRAD_CACHE / f"{DATASET}_bd_mini_st_n{n}_B{B}.pt"
        if cache_file.exists():
            data = torch.load(cache_file, map_location=DEVICE, weights_only=False)
            self.block_min_pos = data["block_min_pos"]; self.st_levels = data["st_levels"]
            print(f"  Loaded cached BD+mini-ST: {self.nb}x{self.nb} blocks, {len(self.st_levels)} levels")
            return
        print(f"  Building BD+mini-ST (B={B}, {self.nb}x{self.nb})...")
        t0 = time.perf_counter()
        pad_n = self.nb * B
        A_pad = torch.full((pad_n, pad_n), float("inf"), device=DEVICE); A_pad[:n,:n] = A
        blocks = A_pad.reshape(self.nb, B, self.nb, B).permute(0,2,1,3).reshape(self.nb, self.nb, B*B)
        _, flat_idx = blocks.min(dim=2)
        local_r = (flat_idx // B).to(torch.int32); local_c = (flat_idx % B).to(torch.int32)
        br = torch.arange(self.nb, device=DEVICE, dtype=torch.int32)[:,None].expand(self.nb,self.nb)
        bc = torch.arange(self.nb, device=DEVICE, dtype=torch.int32)[None,:].expand(self.nb,self.nb)
        gr = (br * B + local_r).clamp(0, n-1); gc = (bc * B + local_c).clamp(0, n-1)
        self.block_min_pos = (gr * n + gc).to(torch.int32)
        self.st_levels = [self.block_min_pos]
        for k in range(1, self.nb.bit_length()):
            half = 1 << (k-1); prev = self.st_levels[k-1]
            new_h = self.nb - (1<<k) + 1
            if new_h <= 0: break
            s1 = prev[:new_h,:new_h]; s2 = prev[half:half+new_h,:new_h]
            s3 = prev[:new_h,half:half+new_h]; s4 = prev[half:half+new_h,half:half+new_h]
            v1 = self.A_flat[s1.long()]; v2 = self.A_flat[s2.long()]
            v3 = self.A_flat[s3.long()]; v4 = self.A_flat[s4.long()]
            vals = torch.stack([v1,v2,v3,v4], dim=0)
            _, idx = vals.min(dim=0)
            choices = torch.stack([s1,s2,s3,s4], dim=0)
            self.st_levels.append(choices.gather(0, idx.unsqueeze(0)).squeeze(0).to(torch.int32))
        elapsed = time.perf_counter() - t0
        print(f"  Built {len(self.st_levels)} levels in {elapsed:.2f}s")
        torch.save({"block_min_pos": self.block_min_pos, "st_levels": self.st_levels}, cache_file)

# ============================================================
# 8. BINARY EXPORT
# ============================================================
def write_i32(f, v): f.write(struct.pack('<i', v))
def write_f32(f, v): f.write(struct.pack('<f', v))
def write_i16(f, v): f.write(struct.pack('<h', v))

def export_matrix(A, path):
    path = Path(path)  # 兼容 str 调用者 (与 export_models 同类: 旧代码 path.stat() 崩)
    print(f"\nExport matrix -> {path} ...")
    n = A.shape[0]; arr = A.cpu().numpy().astype(np.float32)
    with open(path, 'wb') as f:
        write_i32(f, n); f.write(arr.tobytes())
    print(f"  {path.stat().st_size/1e6:.1f} MB")

def export_models(compressed, theta, path, cdf_data=None):
    path = Path(path)  # 兼容 str 调用者 (adversarial/cnc validate 传 str → 旧代码 path.stat() 崩)
    print(f"\nExport Scheme A θ={theta} -> {path} ...")
    scales = sorted(compressed.keys())
    with open(path, 'wb') as f:
        write_i32(f, len(scales))
        for s in scales:
            m = compressed[s]
            write_i32(f, s); write_i32(f, m["K"]); write_i32(f, m["W_ptr"].shape[0])
            write_f32(f, float(m["cell_h"])); write_f32(f, float(m["cell_w"]))
            for v in m["W_ptr"].cpu().numpy().flatten(): write_i16(f, int(v))
            f.write(m["rect_W"].cpu().float().numpy().tobytes())
            f.write(m["rect_phi"].cpu().numpy().tobytes())
            f.write(m["rect_bounds"].cpu().numpy().tobytes())
        total_rects = sum(m["K"] for m in compressed.values())
        write_i32(f, total_rects)
        # CDF data (if present), then has_cdf flag as LAST byte
        has_cdf = cdf_data is not None
        if has_cdf:
            f.write(cdf_data["inv_r"].tobytes())   # int32[n]
            f.write(cdf_data["inv_c"].tobytes())   # int32[n]
        f.write(struct.pack('<b', 1 if has_cdf else 0))  # always last byte
    extra = " +CDF" if has_cdf else ""
    print(f"  {path.stat().st_size/1024:.1f} KB, {total_rects} rects{extra}")

def export_bd_mini_st(bd, path):
    path = Path(path)
    print(f"\nExport BD+mini-ST -> {path} ...")
    with open(path, 'wb') as f:
        write_i32(f, bd.n); write_i32(f, bd.B); write_i32(f, bd.nb)
        f.write(bd.block_min_pos.cpu().numpy().tobytes())
        write_i32(f, len(bd.st_levels))
        for lev in bd.st_levels:
            arr = lev.cpu().numpy()
            write_i32(f, arr.shape[0]); write_i32(f, arr.shape[1])
            f.write(arr.tobytes())
    print(f"  {path.stat().st_size/1024:.1f} KB, {len(bd.st_levels)} levels")

# ============================================================
# 9. SNT (Scanned Neighborhood Table)
# ============================================================
def compute_snt(A, eps=4):
    """Separable 2D argmin filter: per-position offset to ε-neighborhood min.
    Returns uint8[n,n] with packed offsets: bits 0-3=Δr, bits 4-7=Δc.
    """
    n = A.shape[0]; device = A.device; k = 2 * eps + 1

    A_pad = torch.full((n + 2*eps, n + 2*eps), float('inf'), device=device)
    A_pad[eps:eps+n, eps:eps+n] = A.float()

    # Pass 1: 1D row-wise argmin (width k)
    row_windows = A_pad.unfold(1, k, 1)              # [n+2*eps, n, k]
    row_vals,   row_argmin = row_windows.min(dim=2)   # [n+2*eps, n] each
    col_offset = (row_argmin - eps).to(torch.int8)     # [n+2*eps, n]

    # Pass 2: 1D column-wise argmin of row_vals (height k)
    col_windows  = row_vals.unfold(0, k, 1)            # [n, n, k]
    _, row_argmin2 = col_windows.min(dim=2)            # [n, n]
    row_offset = (row_argmin2 - eps).to(torch.int8)     # [n, n]

    # Trace back: dc at best row
    rr = torch.arange(n, device=device)[:, None].expand(n, n)
    cc = torch.arange(n, device=device)[None, :].expand(n, n)
    best_rows_orig = (rr + row_offset).clamp(0, n - 1)
    best_rows_pad  = best_rows_orig + eps
    dc_full = col_offset[best_rows_pad, cc]             # [n, n]
    dr_full = row_offset                                 # [n, n]

    # Pack: bits 0-3 = Δr (signed 4-bit), bits 4-7 = Δc (signed 4-bit)
    dr_u4 = (dr_full.cpu() & 0x0F).to(torch.uint8)
    dc_u4 = (dc_full.cpu() & 0x0F).to(torch.uint8)
    packed = (dc_u4 << 4) | dr_u4
    return packed


def export_snt(snt_packed, path):
    print(f"\nExport SNT -> {path} ...")
    n = snt_packed.shape[0]
    with open(path, 'wb') as f:
        write_i32(f, n)
        f.write(snt_packed.numpy().tobytes())
    print(f"  {n}x{n} uint8, {path.stat().st_size/1e6:.1f} MB")


# ============================================================
# 10. MAIN
# ============================================================
def main():
    # Allow override via env vars
    global USE_CDF, TRAIN_MODE
    USE_CDF = os.environ.get("USE_CDF", str(USE_CDF)).lower() in ("1", "true", "yes")
    TRAIN_MODE = os.environ.get("TRAIN_MODE", TRAIN_MODE)

    print("=" * 60)
    print("Export Binaries for C++ Benchmark")
    print(f"  Dataset: {DATASET}, Matrix: {MATRIX_N}x{MATRIX_N}")
    print(f"  Thetas: {THETAS}, CDF: {USE_CDF}, Mode: {TRAIN_MODE}")
    print(f"  Output: {DATA_DIR}")
    print("=" * 60)

    print("\n[1/7] Loading matrix...")
    A = load_and_prepare()
    print(f"  Shape={A.shape}")

    print("\n[2/7] Exporting matrix...")
    export_matrix(A, DATA_DIR / "matrix.bin")

    print("\n[3/7] Computing & exporting SNT (epsilon=4)...")
    snt_packed = compute_snt(A, eps=4)
    export_snt(snt_packed, DATA_DIR / "snt.bin")

    print(f"\n[4/7] Building BD+mini-ST...")
    bd = BlockDecompWithMiniST(A, B=BD_B)
    export_bd_mini_st(bd, DATA_DIR / "bd_mini_st.bin")

    print("\n[5/7] Building training data (shared)...")
    training_data = build_square_training_data(A)

    # ---- CDF transform (before seed grids, needs raw training data) ----
    cdf_data = None
    if USE_CDF:
        print("\n[5.5/7] Building CDF tables + transforming labels...")
        inv_r, inv_c = build_argmin_cdf(training_data, MATRIX_N)
        training_data = apply_cdf_transform(training_data, inv_r, inv_c, MATRIX_N)
        cdf_data = {"inv_r": inv_r, "inv_c": inv_c}

    X_all, Y_all = build_all_seed_grids(training_data, G0)

    # Output prefix: "models_theta" default, override via MODEL_PREFIX
    prefix = os.environ.get("MODEL_PREFIX", "models_theta")

    print(f"\n[6/7] Building Scheme A for theta={THETAS} (prefix={prefix})...")
    for theta in THETAS:
        print(f"\n  --- theta={theta} ---")
        _funnel_begin(theta, 0)
        all_models = build_all_greedy_models(training_data, X_all, Y_all, theta)
        compressed = compress_models(all_models, training_data)
        total_rects = sum(m["K"] for m in compressed.values())
        mb = calc_compressed_storage_mb(compressed)
        print(f"    {total_rects} rects, {mb:.2f} MB")
        export_models(compressed, theta, DATA_DIR / f"{prefix}{theta}.bin", cdf_data)

    if EXP_INSTRUMENT:
        dump_path = DATA_DIR / "funnel_instrument.csv"
        _funnel_dump_csv(dump_path)
        print(f"\nFunnel instrumentation -> {dump_path}")

    print("\n" + "=" * 60)
    print("Done. Files in", DATA_DIR)
    for f in sorted(DATA_DIR.iterdir()):
        if f.name.endswith('.bin'):
            print(f"  {f.name}: {f.stat().st_size/1024:.1f} KB")
    print("=" * 60)

if __name__ == "__main__":
    main()
