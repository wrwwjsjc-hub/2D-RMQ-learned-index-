"""
ols.py — 平行轴定理 + Ridge 回归 + Early Rejection 验证
============================================================

核心接口:
    LinearPlaneFitter.fit(stats_X, stats_Y, r0, c0, L_r, L_c) → (W, r0, L_r, c0, L_c)
    LinearPlaneFitter.compute_phi_with_early_rejection(...) → (phi, passed)
"""

import math
import torch
from typing import Tuple


class LinearPlaneFitter:
    """3 参数线性回归平面: f(r,c) = W × [1, r_norm, c_norm]ᵀ.

    W ∈ ℝ³ˣ²: W[:,0] 预测行坐标, W[:,1] 预测列坐标.
    局部归一化: r_norm = (r - r₀)/L_r, c_norm = (c - c₀)/L_c  (必须！避免条件数爆炸)
    """

    def __init__(self, device: torch.device = torch.device("cpu")):
        self.device = device

    # ==================================================================
    # 平行轴定理: 全局绝对统计量 → 局部归一化统计量 (O(1))
    # ==================================================================
    @staticmethod
    def _parallel_axis(stats_X: torch.Tensor, stats_Y: torch.Tensor,
                       r0: float, c0: float, L_r: float, L_c: float) -> Tuple[torch.Tensor, ...]:
        """将预计算的全局绝对统计量转换为局部归一化统计量。

        输入统计量基于全局绝对坐标 (r, c)。
        输出等价于在每个训练点上做 r_n = (r-r₀)/L_r, c_n = (c-c₀)/L_c 后重算统计量。
        不访问原始数据 —— O(1) 时间。
        """
        N_val = float(stats_X[0].item())
        L_r = max(L_r, 1.0)
        L_c = max(L_c, 1.0)

        # 解包全局统计量
        Sr,   Sc   = stats_X[1].item(), stats_X[2].item()
        Sr2,  Sc2  = stats_X[3].item(), stats_X[4].item()
        Src   = stats_X[5].item()

        SYr,  SrYr, ScYr = stats_Y[0].item(), stats_Y[1].item(), stats_Y[2].item()
        SYc,  SrYc, ScYc = stats_Y[3].item(), stats_Y[4].item(), stats_Y[5].item()

        # 平行轴定理变换
        Sr_n   = (Sr - N_val * r0) / L_r
        Sc_n   = (Sc - N_val * c0) / L_c
        Sr2_n  = (Sr2 - 2 * r0 * Sr + N_val * r0 * r0) / (L_r * L_r)
        Sc2_n  = (Sc2 - 2 * c0 * Sc + N_val * c0 * c0) / (L_c * L_c)
        Src_n  = (Src - c0 * Sr - r0 * Sc + N_val * r0 * c0) / (L_r * L_c)

        SrYr_n = (SrYr - r0 * SYr) / L_r
        ScYr_n = (ScYr - c0 * SYr) / L_c
        SrYc_n = (SrYc - r0 * SYc) / L_r
        ScYc_n = (ScYc - c0 * SYc) / L_c

        return (N_val, Sr_n, Sc_n, Sr2_n, Sc2_n, Src_n,
                SYr, SrYr_n, ScYr_n, SYc, SrYc_n, ScYc_n)

    # ==================================================================
    # Ridge 回归: 3×3 正规方程 (O(1))
    # ==================================================================
    def fit(self, stats_X: torch.Tensor, stats_Y: torch.Tensor,
            r0: float, c0: float, L_r: float, L_c: float) -> tuple:
        """从聚合统计量拟合 2D 线性平面。

        返回: (W[3×2], r0, L_r, c0, L_c)
        """
        N_val = float(stats_X[0].item())
        if N_val < 2:
            W = torch.zeros(3, 2, device=self.device)
            return W, r0, max(L_r, 1.0), c0, max(L_c, 1.0)

        (N_val, Srn, Scn, Sr2n, Sc2n, Srcn,
         SYr, SrYrn, ScYrn, SYc, SrYcn, ScYcn) = \
            self._parallel_axis(stats_X, stats_Y, r0, c0, L_r, L_c)

        # 组装 XᵀX (3×3 对称)
        XtX = torch.tensor([
            [N_val, Srn,   Scn  ],
            [Srn,   Sr2n,  Srcn ],
            [Scn,   Srcn,  Sc2n ],
        ], device=self.device)

        XtY_r = torch.tensor([SYr, SrYrn, ScYrn], device=self.device)
        XtY_c = torch.tensor([SYc, SrYcn, ScYcn], device=self.device)

        # 自适应 Ridge 正则化 — 必须极小: 常量目标格的精确解是 W=[t,0,0],
        # ridge=1e-3*diag 会把解拉偏 ~2.7e-3*|t| (t=2077 时 phi~5.6) → 大尺度假毒药。
        ridge = 1e-6 * max(XtX[1, 1].item(), XtX[2, 2].item(), 1.0)
        I = torch.eye(3, device=self.device) * ridge

        try:
            W_r = torch.linalg.solve(XtX + I, XtY_r)
            W_c = torch.linalg.solve(XtX + I, XtY_c)
        except Exception:
            # 退化兜底: 均值预测
            W_r = torch.tensor([SYr / N_val, 0.0, 0.0], device=self.device)
            W_c = torch.tensor([SYc / N_val, 0.0, 0.0], device=self.device)

        W = torch.stack([W_r, W_c], dim=1)  # [3, 2]
        return W, r0, max(L_r, 1.0), c0, max(L_c, 1.0)

    # ==================================================================
    # 全量 φ 计算
    # ==================================================================
    @staticmethod
    def compute_phi_full(W: torch.Tensor, r0: float, L_r: float, c0: float, L_c: float,
                          r_in: torch.Tensor, c_in: torch.Tensor,
                          r_target: torch.Tensor, c_target: torch.Tensor) -> float:
        """在所有训练点上计算切比雪夫误差 φ = max(|dr|, |dc|)."""
        L_r = max(L_r, 1.0)
        L_c = max(L_c, 1.0)
        r_norm = (r_in.float() - r0) / L_r
        c_norm = (c_in.float() - c0) / L_c
        r_pred = W[0, 0] + W[1, 0] * r_norm + W[2, 0] * c_norm
        c_pred = W[0, 1] + W[1, 1] * r_norm + W[2, 1] * c_norm
        dr = (r_pred - r_target.float()).abs()
        dc = (c_pred - c_target.float()).abs()
        return float(max(dr.max().item(), dc.max().item()))

    # ==================================================================
    # Early Rejection: 三层漏斗验证 φ ≤ θ
    # ==================================================================
    @staticmethod
    def compute_phi_with_early_rejection(
            W: torch.Tensor, r0: float, L_r: float, c0: float, L_c: float,
            d: dict, gi_min: int, gi_max: int, gj_min: int, gj_max: int,
            G: int, theta: int) -> Tuple[float, bool]:
        """验证矩形 (gi_min:gi_max, gj_min:gj_max) 内所有训练点的 φ ≤ θ.

        三层漏斗:
          1. 四个角点 → O(1) 拒绝明显失败
          2. stride=4 步长网格抽样 → ~6.25% 点, Cache 友好
          3. 全量 φ 计算 → 前两层都通过才触发
        """
        from data import SquareTrainingData

        r_in, c_in, r_t, c_t = SquareTrainingData.collect_points_in_region(
            d, gi_min, gi_max, gj_min, gj_max, G)

        N_pts = r_in.numel()
        if N_pts < 2:
            return 0.0, True

        L_r_safe = max(L_r, 1.0)
        L_c_safe = max(L_c, 1.0)

        # ---- Layer 1: 四个角点 ----
        r_min_v, r_max_v = r_in.min().item(), r_in.max().item()
        c_min_v, c_max_v = c_in.min().item(), c_in.max().item()
        corners_r = torch.tensor([r_min_v, r_min_v, r_max_v, r_max_v],
                                  device=r_in.device)
        corners_c = torch.tensor([c_min_v, c_max_v, c_min_v, c_max_v],
                                  device=r_in.device)

        for i in range(4):
            cr, cc_obj = corners_r[i], corners_c[i]
            # 找最近的训练点
            dist = (r_in - cr) ** 2 + (c_in - cc_obj) ** 2
            ni = dist.argmin().item()
            rn = (r_in[ni].item() - r0) / L_r_safe
            cn = (c_in[ni].item() - c0) / L_c_safe
            rpv = W[0, 0] + W[1, 0] * rn + W[2, 0] * cn
            cpv = W[0, 1] + W[1, 1] * rn + W[2, 1] * cn
            err = max(abs(rpv.item() - r_t[ni].item()),
                       abs(cpv.item() - c_t[ni].item()))
            if err > theta:
                return err, False

        # ---- Layer 2: stride=4 步长抽样 ----
        R_h_er = d["R_h"]
        R_w_er = d.get("R_w", d["R_h"])
        cell_h = d.get("cell_h", R_h_er / G)
        cell_w = d.get("cell_w", R_w_er / G)

        # 与 collect_points_in_region 一致用 ceil（种子格分配为 floor(r/cell_h)）
        rmi = math.ceil(gi_min * cell_h)
        rma = math.ceil(min(gi_max * cell_h, R_h_er))
        cmi = math.ceil(gj_min * cell_w)
        cma = math.ceil(min(gj_max * cell_w, R_w_er))
        region_h, region_w = rma - rmi, cma - cmi

        stride = 4
        row_idx = torch.arange(0, region_h, stride, device=r_in.device)
        col_idx = torch.arange(0, region_w, stride, device=r_in.device)
        sample_flat = (row_idx[:, None] * region_w + col_idx[None, :]).flatten()
        sample_flat = sample_flat[sample_flat < N_pts]

        r_s, c_s   = r_in[sample_flat], c_in[sample_flat]
        rt_s, ct_s = r_t[sample_flat], c_t[sample_flat]

        r_ns = (r_s - r0) / L_r_safe
        c_ns = (c_s - c0) / L_c_safe

        r_ps = W[0, 0] + W[1, 0] * r_ns + W[2, 0] * c_ns
        c_ps = W[0, 1] + W[1, 1] * r_ns + W[2, 1] * c_ns

        max_err = max((r_ps - rt_s).abs().max().item(),
                       (c_ps - ct_s).abs().max().item())
        if max_err > theta:
            return max_err, False

        # ---- Layer 3: 全量 φ ----
        phi = LinearPlaneFitter.compute_phi_full(
            W, r0, L_r, c0, L_c, r_in, c_in, r_t, c_t)
        return phi, phi <= theta
