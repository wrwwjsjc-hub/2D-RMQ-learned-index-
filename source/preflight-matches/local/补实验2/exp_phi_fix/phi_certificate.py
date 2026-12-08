#!/usr/bin/env python3
"""
phi_certificate.py — 实验4: φ 证书审计 (修改计划 E4 / P0-7 修复验证)
=========================================================================
对 models_theta{θ}.bin 中的每个矩形, 用"发布权重"(bin 中 f16 值升到 f32) 在
其 bounds 覆盖的全部训练点上复算连续切比雪夫误差 φ_q, 对照训练时 PHI_CERT
所存证书 (⌈φ_q + 0.5⌉, 即论文 ρ = φ + δ_q, δ_q = 1):

    needed       = ⌈φ_q + 0.5⌉     (不封顶 — 封顶会让 uint8 饱和对审计不可见,
                                     即 P0-7 值错的漏检回路: 训练端 min(·,255)
                                     与审计端 min(·,255) 相同 → 恒 enlarged_by=0)
    enlarged_by  = max(0, needed − stored_phi)

   enlarged_by > 0  → 存储证书不足 (查询侧 radius 偏小 → 漏扫候选, P0-7 根因)
   enlarged_by == 0 → 证书有效

PHI_CERT=0 (旧管线) 导出的 bin: stored = ⌊φ_train⌋ (截断) → 预期 violations > 0。
PHI_CERT=1 (新管线) 导出的 bin: stored = ⌈φ_q + 0.5⌉ → 预期 violations == 0。
   注意: PHI_CERT=1 管线现含饱和守卫 (compress 阶段 φ_q > 253.5 的矩形置
   poison 并从池中剔除), 故 bin 内不会出现 needed ≥ 255 的矩形; 若审计发现
   needed ≥ 255, 说明守卫被绕过 (回归), 应立即报警。

算术: bin 中 W 为 f16 值存于 f32 (f16→f32 扩宽无损), phi_continuous 全程 f32 —
与训练时 PHI_CERT 的 torch 语义一致 (f16 0-dim × f32 → f32 promotion), 也与
C++ 引擎的 f32 预测一致。

用法:
  python phi_certificate.py <models.bin> <dataset> <N> <cache_dir> <out_csv>
  训练缓存缺失 → exit 1 (必须先在同一台机器上跑过 export_binaries.py)。
"""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from bin_format import collect_region_points, find_training_cache, phi_continuous, read_models


def main() -> int:
    if len(sys.argv) != 6:
        print(__doc__)
        return 2
    models_path, dataset, n_str, cache_dir, out_csv = sys.argv[1:]
    n = int(n_str)

    models = read_models(models_path)
    train_cache = find_training_cache(cache_dir, dataset, n)
    if train_cache is None:
        print(f"FATAL: training cache {dataset}_square_training_data_n{n}.pt "
              f"not found in {cache_dir} — run export_binaries.py on this machine first")
        return 1
    training = torch.load(train_cache, map_location="cpu", weights_only=False)

    rows = []
    n_viol = 0
    n_rects = 0
    max_enl = 0
    for m in models["scales"]:
        s, G = m["s"], m["G"]
        cell_h, cell_w = m["cell_h"], m["cell_w"]
        if s not in training:
            print(f"FATAL: scale {s} missing from training cache")
            return 1
        d = training[s]
        K = m["K"]
        for k in range(K):
            b = m["bounds"][k]
            gi_min, gi_max = int(b[0]), int(b[1]) + 1  # bin 存 gi_max−1 → 还原开区间
            gj_min, gj_max = int(b[2]), int(b[3]) + 1
            stored_phi = int(m["phi"][k])
            rr, cc, rt, ct = collect_region_points(d, gi_min, gi_max, gj_min, gj_max, G)
            n_points = int(rr.size)
            if rr.size < 2:
                # 与 compress_models 一致: 区域无点 → 沿用存储值, 无法复算
                phi_q = float(stored_phi)
            else:
                W = m["W"][k].astype("float32")
                r0 = gi_min * cell_h
                Lr = max((gi_max - gi_min) * cell_h, 1.0)
                c0 = gj_min * cell_w
                Lc = max((gj_max - gj_min) * cell_w, 1.0)
                phi_q = phi_continuous(W, r0, Lr, c0, Lc, rr, cc, rt, ct)
            needed = int(math.ceil(phi_q + 0.5))  # 不封顶: 封顶 = 饱和漏检回路
            enlarged_by = max(0, needed - stored_phi)
            if enlarged_by > 0:
                n_viol += 1
                max_enl = max(max_enl, enlarged_by)
            n_rects += 1
            rows.append((s, k, stored_phi, phi_q, needed, enlarged_by, n_points))

    with open(out_csv, "w") as f:
        f.write("scale,rect,stored_phi,phi_q,needed,enlarged_by,n_points\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.4f},{r[4]},{r[5]},{r[6]}\n")

    print(f"models: {models_path}")
    print(f"total rects: {n_rects}")
    print(f"violations (enlarged_by > 0): {n_viol}")
    print(f"max enlargement: {max_enl}")
    print(f"VERDICT: {'CERTIFICATE INSUFFICIENT (P0-7 reproduced)' if n_viol else 'CERTIFICATE VALID'}")
    print(f"CSV -> {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
