"""
export.py — .bin 小端序二进制导出 (C++ 可读)
==================================================
导出的 .bin 文件由 C++ rmq_scheme_a.h 通过 rmq_common.h 的 binary I/O 读取.

文件格式 (little-endian):
  matrix.bin:
    int32 n, float32[n*n]

  models_theta{N}.bin:
    int32 num_scales
    per scale:
      int32 s, int32 K, int32 G
      float32 cell_h, float32 cell_w
      int16[G*G] W_ptr       (−1 = poison)
      float32[K*6] W          (row-major f32, 即使训练用 f16 也导出 f32)
      uint8[K] phi
      uint8[K*4] bounds       (gi_min, gi_max-1, gj_min, gj_max-1)
    int32 total_rects          (footer)
    int8 has_cdf               (最后一个字节)

  snt.bin:
    int32 n, uint8[n*n]

核心 API:
    BinaryExporter.export_matrix(A, path)
    BinaryExporter.export_models(compressed, theta, path)
    BinaryExporter.export_snt(snt_packed, path)
"""

import struct
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Optional


class BinaryExporter:
    """小端序 .bin 导出器, C++ 端由 rmq_common.h 提供对应的读取函数."""

    @staticmethod
    def _w_i32(f, v): f.write(struct.pack('<i', v))
    @staticmethod
    def _w_f32(f, v): f.write(struct.pack('<f', v))
    @staticmethod
    def _w_i16(f, v): f.write(struct.pack('<h', v))

    # ------------------------------------------------------------------
    # 矩阵导出
    # ------------------------------------------------------------------
    @staticmethod
    def export_matrix(A: torch.Tensor, path: Path) -> None:
        """导出 float32 矩阵: int32 n + float32[n*n]."""
        print(f"\n  [export] matrix → {path}")
        n = A.shape[0]
        arr = A.cpu().numpy().astype(np.float32)
        with open(path, 'wb') as f:
            BinaryExporter._w_i32(f, n)
            f.write(arr.tobytes())
        print(f"    {path.stat().st_size / 1e6:.1f} MB")

    # ------------------------------------------------------------------
    # 模型导出
    # ------------------------------------------------------------------
    @staticmethod
    def export_models(compressed: Dict[int, dict], theta: int, path: Path,
                       cdf_data: Optional[dict] = None) -> None:
        """导出压缩模型."""
        extra = ""
        if cdf_data:
            extra = " +CDF"
        print(f"\n  [export] θ={theta} → {path}{extra}")

        scales = sorted(compressed.keys())
        with open(path, 'wb') as f:
            BinaryExporter._w_i32(f, len(scales))

            for s in scales:
                m = compressed[s]
                BinaryExporter._w_i32(f, s)
                BinaryExporter._w_i32(f, m["K"])
                BinaryExporter._w_i32(f, m["W_ptr"].shape[0])  # G
                BinaryExporter._w_f32(f, float(m["cell_h"]))
                BinaryExporter._w_f32(f, float(m["cell_w"]))

                # W_ptr: int16[G*G]
                for v in m["W_ptr"].cpu().numpy().flatten():
                    BinaryExporter._w_i16(f, int(v))

                # W: float32[K*6] (即使训练存 f16, 导出仍用 f32 保证精度)
                f.write(m["rect_W"].cpu().float().numpy().tobytes())

                # phi: uint8[K]
                f.write(m["rect_phi"].cpu().numpy().tobytes())

                # bounds: uint8[K*4]
                f.write(m["rect_bounds"].cpu().numpy().tobytes())

            # Footer
            total_rects = sum(m["K"] for m in compressed.values())
            BinaryExporter._w_i32(f, total_rects)

            # CDF (可选)
            has_cdf = cdf_data is not None
            if has_cdf:
                f.write(cdf_data["inv_r"].tobytes())   # int32[n]
                f.write(cdf_data["inv_c"].tobytes())   # int32[n]
            f.write(struct.pack('<b', 1 if has_cdf else 0))

        print(f"    {path.stat().st_size / 1024:.1f} KB, {total_rects} rects{extra}")

    # ------------------------------------------------------------------
    # SNT 导出
    # ------------------------------------------------------------------
    @staticmethod
    def export_snt(snt_packed: torch.Tensor, path: Path) -> None:
        """导出 SNT: int32 n + uint8[n*n]."""
        print(f"\n  [export] SNT → {path}")
        n = snt_packed.shape[0]
        with open(path, 'wb') as f:
            BinaryExporter._w_i32(f, n)
            f.write(snt_packed.numpy().tobytes())
        print(f"    {n}×{n} uint8, {path.stat().st_size / 1e6:.1f} MB")

    # ------------------------------------------------------------------
    # BD+mini-ST 导出
    # ------------------------------------------------------------------
    @staticmethod
    def export_bd_mini_st(bd, path: Path) -> None:
        """导出 BD+mini-ST 结构."""
        print(f"\n  [export] BD+mini-ST → {path}")
        with open(path, 'wb') as f:
            BinaryExporter._w_i32(f, bd.n)
            BinaryExporter._w_i32(f, bd.B)
            BinaryExporter._w_i32(f, bd.nb)
            f.write(bd.block_min_pos.cpu().numpy().tobytes())
            BinaryExporter._w_i32(f, len(bd.st_levels))
            for lev in bd.st_levels:
                arr = lev.cpu().numpy()
                BinaryExporter._w_i32(f, arr.shape[0])
                BinaryExporter._w_i32(f, arr.shape[1])
                f.write(arr.tobytes())
        print(f"    {path.stat().st_size / 1024:.1f} KB, {len(bd.st_levels)} levels")
