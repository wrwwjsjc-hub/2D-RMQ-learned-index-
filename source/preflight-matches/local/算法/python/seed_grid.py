"""
seed_grid.py — G₀×G₀ 种子网格统计量预计算
=============================================
将输入空间切分为 256×256 种子网格，每格预计算 12 个充分统计量。
X 统计量（6 个）跨所有尺度共享；Y 统计量（6 个）每尺度独立。

核心 API:
    SeedGridBuilder.build_all(training_data, G=256) → X_all, Y_all
"""

import torch
from pathlib import Path
from typing import Dict, Tuple


class SeedGridBuilder:
    """构建 G₀×G₀ 种子网格，每格预计算 OLS 所需的充分统计量。

    每个种子格存 12 个 float64 标量:
      X (6): N, Σr, Σc, Σr², Σc², Σrc         ← 跨尺度共享
      Y (6): ΣY_r, Σr·Y_r, Σc·Y_r,             ← 每尺度独立
              ΣY_c, Σr·Y_c, Σc·Y_c
    """

    def __init__(self, G: int = 256, cache_dir: Path = None,
                 dataset: str = "default", matrix_n: int = 4096):
        self.G = G
        self.cache_dir = cache_dir
        self.dataset = dataset
        self.matrix_n = matrix_n
        self.device = torch.device("cpu")

    # ------------------------------------------------------------------
    # 单尺度：构建种子网格统计量
    # ------------------------------------------------------------------
    def _build_one_scale(self, r_in: torch.Tensor, c_in: torch.Tensor,
                          r_target: torch.Tensor, c_target: torch.Tensor,
                          R_h: int, R_w: int) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
        """将 N 个训练点分配到 G×G 种子格，每格聚合 12 个统计量。"""
        G = self.G
        N = r_in.numel()

        r_flat  = r_in.float().flatten()
        c_flat  = c_in.float().flatten()
        r_t_flat = r_target.flatten().float()
        c_t_flat = c_target.flatten().float()

        cell_h = R_h / G
        cell_w = R_w / G

        # 分配种子格编号
        gi = (r_flat / cell_h).long().clamp(0, G - 1)
        gj = (c_flat / cell_w).long().clamp(0, G - 1)
        cell_id = gi * G + gj

        # 按 cell_id 排序 → 连续块扫描
        order = torch.argsort(cell_id)
        sorted_cell = cell_id[order].cpu()

        X_stats = torch.zeros(G, G, 6, device=self.device)
        Y_stats = torch.zeros(G, G, 6, device=self.device)

        pos = 0
        while pos < N:
            cur_cell = int(sorted_cell[pos].item())
            end = pos + 1
            while end < N and sorted_cell[end].item() == cur_cell:
                end += 1

            idx = order[pos:end]
            gi_c, gj_c = divmod(cur_cell, G)

            rc  = r_flat[idx]
            cc  = c_flat[idx]
            rtc = r_t_flat[idx]
            ctc = c_t_flat[idx]

            # X 统计量（6 个）
            X_stats[gi_c, gj_c, 0] = rc.numel()          # N
            X_stats[gi_c, gj_c, 1] = rc.sum()            # Σr
            X_stats[gi_c, gj_c, 2] = cc.sum()            # Σc
            X_stats[gi_c, gj_c, 3] = (rc * rc).sum()     # Σr²
            X_stats[gi_c, gj_c, 4] = (cc * cc).sum()     # Σc²
            X_stats[gi_c, gj_c, 5] = (rc * cc).sum()     # Σrc

            # Y 统计量 — 行预测（3 个）
            Y_stats[gi_c, gj_c, 0] = rtc.sum()           # ΣY_r
            Y_stats[gi_c, gj_c, 1] = (rc * rtc).sum()    # Σr·Y_r
            Y_stats[gi_c, gj_c, 2] = (cc * rtc).sum()    # Σc·Y_r

            # Y 统计量 — 列预测（3 个）
            Y_stats[gi_c, gj_c, 3] = ctc.sum()           # ΣY_c
            Y_stats[gi_c, gj_c, 4] = (rc * ctc).sum()    # Σr·Y_c
            Y_stats[gi_c, gj_c, 5] = (cc * ctc).sum()    # Σc·Y_c

            pos = end

        return X_stats, Y_stats, cell_h, cell_w

    # ------------------------------------------------------------------
    # 全尺度构建 (X 统计量跨尺度共享)
    # ------------------------------------------------------------------
    def build_all(self, training_data: Dict[int, dict]) -> Tuple[Dict, Dict]:
        """对所有尺度构建种子网格。

        X 统计量只用第一组尺度计算一次，所有尺度共享。
        返回: (X_all, Y_all)
        """
        G = self.G

        # 检查缓存
        cache_x, cache_y = None, None
        if self.cache_dir:
            cache_x = self.cache_dir / f"{self.dataset}_seed_X_n{self.matrix_n}_G{G}.pt"
            cache_y = self.cache_dir / f"{self.dataset}_seed_Y_n{self.matrix_n}_G{G}.pt"
            if cache_x.exists() and cache_y.exists():
                X_all = torch.load(cache_x, map_location=self.device, weights_only=False)
                Y_all = torch.load(cache_y, map_location=self.device, weights_only=False)
                print(f"  [seed_grid] 加载缓存 X+Y 统计量")
                return X_all, Y_all

        X_all, Y_all = {}, {}

        for s, d in training_data.items():
            R_h, R_w = d["R_h"], d["R_w"]

            # 生成全量输入坐标 (r, c)
            rr = torch.arange(R_h, device=self.device)[:, None].repeat(1, R_w).flatten()
            cc = torch.arange(R_w, device=self.device)[None, :].repeat(R_h, 1).flatten()

            print(f"  [seed_grid] 尺度 {s}×{s}: {R_h*R_w} 训练点 ...")

            X_stats, Y_stats, cell_h, cell_w = self._build_one_scale(
                rr, cc, d["r_target"], d["c_target"], R_h, R_w)

            X_all[s] = {"stats": X_stats, "cell_h": cell_h, "cell_w": cell_w,
                         "R_h": R_h, "R_w": R_w}
            Y_all[s] = {"stats": Y_stats, "cell_h": cell_h, "cell_w": cell_w,
                         "R_h": R_h, "R_w": R_w, "s": s}

            # 将 cell_h/cell_w 回写到 training_data (供 greedy 使用)
            d["cell_h"] = cell_h
            d["cell_w"] = cell_w

        # 写缓存
        if cache_x:
            cache_x.parent.mkdir(exist_ok=True)
            torch.save(X_all, cache_x)
            torch.save(Y_all, cache_y)

        return X_all, Y_all
