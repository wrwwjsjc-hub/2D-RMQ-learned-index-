"""
data.py — 滑动窗口 argmin 训练数据生成
==========================================
对于矩阵 A[n×n] 的每种正方形尺度 s=2^k (k≥4)，
用向量化滑动窗口计算所有位置的最小值坐标。

核心 API:
    SquareTrainingData.build(A) → dict[s] → {r_target, c_target, R_h, R_w, s}
"""

import math
import torch
from pathlib import Path
from typing import Dict, Optional


class SquareTrainingData:
    """所有正方形尺度 (2^k × 2^k) 的 argmin 训练数据。

    输入 X: 窗口左上角 (r, c)
    输出 Y: 窗口内最小值的绝对矩阵坐标 (r_min_abs, c_min_abs)
    样本数: N = (n - s + 1)²
    """

    def __init__(self, n: int, cache_dir: Optional[Path] = None, dataset: str = "default"):
        self.n = n
        self.cache_dir = cache_dir
        self.dataset = dataset
        self.device = torch.device("cpu")
        self._data: Dict[int, dict] = {}

    # ------------------------------------------------------------------
    # 单尺度：向量化滑动窗口 argmin
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_window_argmin(A: torch.Tensor, s: int) -> tuple:
        """向量化计算所有 s×s 窗口的 argmin 位置。

        分块策略: 每次处理 BATCH=256 行以控制显存。
        两阶段: 先 row-wise min (1D unfold) → 再 col-wise min (1D unfold)。
        """
        n = A.shape[0]
        BATCH = 256

        # Phase 1: 逐行 1D 滑动窗口 → 每行窗口内的列最小值及偏移
        row_vals_chunks, row_idx_chunks = [], []
        for start in range(0, n, BATCH):
            end = min(start + BATCH, n)
            chunk = A[start:end]                              # [BATCH, n]
            windows = chunk.unfold(1, s, 1)                   # [BATCH, n-s+1, s]
            vals, idx = windows.min(dim=2)                    # → [BATCH, n-s+1]
            row_vals_chunks.append(vals)
            row_idx_chunks.append(idx)
        row_vals = torch.cat(row_vals_chunks, dim=0)          # [n, n-s+1]
        row_idx  = torch.cat(row_idx_chunks, dim=0)           # [n, n-s+1]

        # Phase 2: 纵向 1D 滑动窗口 → 每个 2D 窗口的行最小值及偏移
        col_windows = row_vals.unfold(0, s, 1)                # [n-s+1, n-s+1, s]
        win_vals, win_r_offset = col_windows.min(dim=2)        # → [n-s+1, n-s+1]

        # 还原绝对坐标
        R_h = n - s + 1
        rr = torch.arange(R_h, device=A.device)[:, None].expand(R_h, R_h)
        cc = torch.arange(R_h, device=A.device)[None, :].expand(R_h, R_h)
        abs_r = rr + win_r_offset                             # 窗口内 min 的绝对行号
        abs_c = cc + row_idx[abs_r, cc]                       # 窗口内 min 的绝对列号
        return abs_r, abs_c

    # ------------------------------------------------------------------
    # 全尺度构建 (带缓存)
    # ------------------------------------------------------------------
    def build(self, A: torch.Tensor) -> Dict[int, dict]:
        """对所有尺度 s=16,32,64,...,≤n 构建训练数据。"""
        if self._data:
            return self._data

        # 检查缓存
        cache_file = None
        if self.cache_dir:
            cache_file = self.cache_dir / f"{self.dataset}_square_training_data_n{self.n}.pt"
            if cache_file.exists():
                print(f"  [data] 加载缓存: {cache_file}")
                self._data = torch.load(cache_file, map_location=self.device, weights_only=False)
                # 移除退化尺度 s=n (仅 1 个训练点 → 模型 W=0 退化, 查询必错)
                self._data.pop(self.n, None)
                return self._data

        # 逐尺度计算 (排除 s=n: 仅 1 个训练点 → W=0 退化, 查询必错)
        n = A.shape[0]
        for k in range(4, n.bit_length()):
            s = 1 << k
            if s >= n:
                break
            print(f"  [data] 构建 {s}×{s} 训练数据 ...")
            r_t, c_t = self._compute_window_argmin(A, s)
            R_h = n - s + 1
            self._data[s] = {
                "r_target": r_t.flatten().to(torch.int32),
                "c_target": c_t.flatten().to(torch.int32),
                "R_h": R_h,
                "R_w": R_h,
                "s": s,
            }

        # 写缓存
        if cache_file:
            cache_file.parent.mkdir(exist_ok=True)
            torch.save(self._data, cache_file)

        return self._data

    # ------------------------------------------------------------------
    # 懒加载 2D 视图 (供 greedy 使用)
    # ------------------------------------------------------------------
    @staticmethod
    def ensure_2d(d: dict) -> None:
        """如果 r_target_2d / c_target_2d 不存在则创建。"""
        if "r_target_2d" not in d:
            d["r_target_2d"] = d["r_target"].reshape(d["R_h"], d["R_w"])
            d["c_target_2d"] = d["c_target"].reshape(d["R_h"], d["R_w"])

    @staticmethod
    def collect_points_in_region(d: dict, gi_min: int, gi_max: int,
                                  gj_min: int, gj_max: int, G: int):
        """从 2D 视图中切出种子格范围 (gi_min:gi_max, gj_min:gj_max) 内的训练点。"""
        SquareTrainingData.ensure_2d(d)
        R_h, R_w = d["R_h"], d["R_w"]
        cell_h = d.get("cell_h", R_h / G)
        cell_w = d.get("cell_w", R_w / G)

        # 种子格分配 gi = floor(r/cell_h)，故格 [gi_min, gi_max) 内含整数点
        # r ∈ [ceil(gi_min*cell_h), ceil(gi_max*cell_h))。用 ceil 而非 floor，
        # 否则切出的区域右移/下移 1 个点，φ 界因此低估（正确性 bug）。
        r_min_in = math.ceil(gi_min * cell_h)
        r_max_in = math.ceil(min(gi_max * cell_h, R_h))
        c_min_in = math.ceil(gj_min * cell_w)
        c_max_in = math.ceil(min(gj_max * cell_w, R_w))

        if r_min_in >= r_max_in or c_min_in >= c_max_in:
            return (torch.empty(0),) * 4

        r_t_region = d["r_target_2d"][r_min_in:r_max_in, c_min_in:c_max_in]
        c_t_region = d["c_target_2d"][r_min_in:r_max_in, c_min_in:c_max_in]

        r_coords = torch.arange(r_min_in, r_max_in, dtype=torch.float32)
        c_coords = torch.arange(c_min_in, c_max_in, dtype=torch.float32)
        rr = r_coords[:, None].expand(r_max_in - r_min_in, c_max_in - c_min_in).flatten()
        cc = c_coords[None, :].expand(r_max_in - r_min_in, c_max_in - c_min_in).flatten()

        return rr, cc, r_t_region.flatten().float(), c_t_region.flatten().float()
