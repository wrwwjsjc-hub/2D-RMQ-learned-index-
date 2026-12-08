"""
compress.py — 模型参数压缩
===================================
将训练完成的 rect 参数压缩为 C++ 可消费的紧凑格式:
  W:     float32 → float16       (6 个值/rect, 12 B)
  φ:     float64 → uint8         (clamp 0..255)
  bounds: gi_min, gi_max-1, gj_min, gj_max-1 → uint8[4]
  W_ptr: int32 → int16           (确保 K < 32768)

核心 API:
    ModelCompressor.compress(all_models, w_dtype="f16", training_data=None)
        → compressed_dict
    ModelCompressor.storage_mb(compressed) → float

PHI_CERT=1 (环境变量): 用"发布权重"(量化后)重算每个矩形的切比雪夫误差 φ_q,
存储证书 φ_cert = ⌈φ_q + 0.5⌉。覆盖两层发布误差: (a) f16 量化使预测漂移 1~2px;
(b) C++ 引擎把预测取整 int(pred + 0.5) 引入 ±0.5px。φ_cert 保证 C++ 端
扫描半径 radius = φ_cert (无需额外 safety margin) 必覆盖真实 argmin。
"""

import math
import os
import torch
from typing import Dict, Optional

PHI_CERT = os.environ.get("PHI_CERT", "0").lower() in ("1", "true", "yes")


class ModelCompressor:
    """将贪心扩张产出的模型参数压缩为紧凑二进制格式."""

    @staticmethod
    def _phi_cert(Wq: torch.Tensor, r0: float, Lr: float, c0: float, Lc: float,
                  rr: torch.Tensor, cc: torch.Tensor,
                  rt: torch.Tensor, ct: torch.Tensor) -> float:
        """量化权重 Wq 在区域上的连续切比雪夫误差 (f32 算术, 与 C++ 引擎一致).

        Wq 形状 [3,2], Wq[:,0]=行权重, Wq[:,1]=列权重 (interleaved 磁盘布局).
        """
        Lr = max(Lr, 1.0); Lc = max(Lc, 1.0)
        rn = (rr - r0) / Lr
        cn = (cc - c0) / Lc
        r_pred = Wq[0, 0] + Wq[1, 0] * rn + Wq[2, 0] * cn
        c_pred = Wq[0, 1] + Wq[1, 1] * rn + Wq[2, 1] * cn
        dr = (r_pred - rt).abs()
        dc = (c_pred - ct).abs()
        return float(max(dr.max().item(), dc.max().item()))

    @staticmethod
    def compress(all_models: Dict[int, dict], w_dtype: str = "f16",
                 training_data: Optional[Dict[int, dict]] = None) -> Dict[int, dict]:
        """压缩所有尺度的模型.

        w_dtype: "f16" — W 量化到 float16 精度 (默认, 空间更小但可能引入 ±1~2 误差);
                 "f32" — W 保留 float32 精度 (消融用, 消除量化误差).
        training_data: 每尺度训练数据 dict (PHI_CERT=1 时必须传入, 否则 φ 证书不重算).
        """
        wtorch = torch.float16 if w_dtype == "f16" else torch.float32
        compressed = {}
        for s, model in all_models.items():
            K = model["K"]
            pool = model["W_pool"]
            cell_h = model["cell_h"]
            cell_w = model["cell_w"]

            if K == 0:
                compressed[s] = {
                    "W_ptr": model["W_ptr"].to(torch.int16),
                    "rect_W": torch.zeros(0, 3, 2, dtype=wtorch),
                    "rect_phi": torch.zeros(0, dtype=torch.uint8),
                    "rect_bounds": torch.zeros(0, 4, dtype=torch.uint8),
                    "cell_h": cell_h, "cell_w": cell_w,
                    "R_h": model["R_h"], "R_w": model["R_w"],
                    "s": s, "K": 0,
                }
                continue

            rect_W      = torch.zeros(K, 3, 2, dtype=wtorch)
            rect_phi    = torch.zeros(K, dtype=torch.uint8)
            rect_bounds = torch.zeros(K, 4, dtype=torch.uint8)

            for i, r in enumerate(pool):
                rect_W[i] = r["W"].to(wtorch)
                rect_phi[i] = min(int(r["phi"]), 255)
                # bounds: 存 gi_max-1, gj_max-1 (C++ 解码时 +1)
                rect_bounds[i, 0] = r["gi_min"]
                rect_bounds[i, 1] = r["gi_max"] - 1
                rect_bounds[i, 2] = r["gj_min"]
                rect_bounds[i, 3] = r["gj_max"] - 1

            # ---- PHI_CERT: 发布权重的 φ 证书 ----
            if PHI_CERT and training_data is not None and s in training_data:
                from data import SquareTrainingData
                d = training_data[s]
                G = model.get("G", 256)
                n_up = 0
                max_cert = 0
                n_drop = 0
                drop = [False] * K
                for i, r in enumerate(pool):
                    # 引擎实际使用的权重 = 量化值提升到 f32 (导出时 .float())
                    Wq = rect_W[i].to(torch.float32)
                    # 局部归一化参数, 与 C++ 端 bounds 解码一致
                    r0 = float(r["gi_min"]) * cell_h
                    Lr = max(float(r["gi_max"] - r["gi_min"]) * cell_h, 1.0)
                    c0 = float(r["gj_min"]) * cell_w
                    Lc = max(float(r["gj_max"] - r["gj_min"]) * cell_w, 1.0)
                    rr, cc, rt, ct = SquareTrainingData.collect_points_in_region(
                        d, r["gi_min"], r["gi_max"], r["gj_min"], r["gj_max"], G)
                    if rr.numel() >= 2:
                        phi_q = ModelCompressor._phi_cert(Wq, r0, Lr, c0, Lc,
                                                          rr, cc, rt, ct)
                    else:
                        phi_q = float(r["phi"])
                    # 饱和守卫 (与 cpp_experiment/export_binaries.py 一致):
                    # φ_q > 253.5 时 uint8 证书封顶截断 → C++ 扫描半径不足 → 值错。
                    # 置为 poison (W_ptr=-1 → 查询端整块暴力扫描), 格式/读取端不变。
                    if phi_q > 253.5:
                        drop[i] = True
                        n_drop += 1
                        continue
                    phi_cert = min(int(math.ceil(phi_q + 0.5)), 255)
                    if phi_cert > min(int(r["phi"]), 255):
                        n_up += 1
                    max_cert = max(max_cert, phi_cert)
                    rect_phi[i] = phi_cert
                if n_drop > 0:
                    # 重建矩形池 + W_ptr id 重映射 (旧 id → 新 id; 被删格 → -1)
                    keep_ids = [i for i in range(K) if not drop[i]]
                    remap = torch.full((K + 1,), -1, dtype=torch.int64)
                    remap[torch.tensor(keep_ids, dtype=torch.int64)] = \
                        torch.arange(len(keep_ids), dtype=torch.int64)
                    W_ptr64 = model["W_ptr"].to(torch.int64)
                    mask = W_ptr64 >= 0
                    model["W_ptr"] = torch.where(mask, remap[W_ptr64], W_ptr64).to(torch.int16)
                    keep_t = torch.tensor(keep_ids, dtype=torch.int64)
                    rect_W      = rect_W[keep_t]
                    rect_phi    = rect_phi[keep_t]
                    rect_bounds = rect_bounds[keep_t]
                    pool[:] = [pool[i] for i in keep_ids]
                    K = len(pool)
                print(f"    PHI_CERT (s={s}): {n_up}/{K} rects enlarged, "
                      f"max radius={max_cert}"
                      + (f", {n_drop} dropped (φ_q>253.5 → W_ptr=-1 暴力兜底)"
                         if n_drop > 0 else ""))
                if max_cert >= 255:
                    print("    WARNING: phi_cert saturates uint8 (255) — "
                          "certificate truncated!")

            W_ptr = model["W_ptr"].to(torch.int16) if K < 32768 else model["W_ptr"]
            compressed[s] = {
                "W_ptr": W_ptr,
                "rect_W": rect_W,
                "rect_phi": rect_phi,
                "rect_bounds": rect_bounds,
                "cell_h": cell_h, "cell_w": cell_w,
                "R_h": model["R_h"], "R_w": model["R_w"],
                "s": s, "K": K,
            }
        return compressed

    @staticmethod
    def storage_mb(compressed: Dict[int, dict]) -> float:
        """计算压缩后的总存储 (MB)."""
        total = 0
        for m in compressed.values():
            total += m["W_ptr"].numel() * m["W_ptr"].element_size()
            total += m["rect_W"].numel() * m["rect_W"].element_size()  # f16=2B / f32=4B
            total += m["rect_phi"].numel() * 1          # uint8 = 1B
            total += m["rect_bounds"].numel() * 1       # uint8 = 1B
        return total / 1e6
