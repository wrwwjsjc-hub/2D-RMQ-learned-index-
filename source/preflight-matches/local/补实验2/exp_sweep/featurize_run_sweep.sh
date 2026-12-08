#!/bin/bash
# ================================================================
# featurize_run_sweep.sh — 实验13: 面积 / 长宽比扫描 (E13, Figures 4.5/4.6)
# ================================================================
# 目录假设:
#   ~/project/
#   ├── cpp_experiment/                ← scheme_a*.h + 8 方法源码 + data/
#   └── 补实验2/
#       ├── exp_phi_fix/results/data/  ← E4 after-bins (PHI_CERT=1, 必须已跑)
#       └── exp_sweep/                 ← 本目录
#
# 流程: 复制 E4 after-bins 到本地 → 编译 sweep_bench.cpp → 运行 → 出图
# 产物: data/ (matrix.bin, models_theta4.bin, snt.bin 本地副本)
#       results/sweep_area.csv / results/sweep_aspect.csv
#       figures/fig_sweep_area.png / figures/fig_sweep_aspect.png (初版草图)
#
# ⚠ 运行顺序: 必须在 E4 (exp_phi_fix) 之后 — 本实验复用其 PHI_CERT=1 bins;
#   复制到本地 data/ (不 symlink), 后续实验覆盖 cpp_experiment/data 不受影响。
# 时间/内存: 基准 ~10-30 分钟 (BD 在 4096² 桶上 ~8.4G 单元扫描), ≥ 8 GB RAM。
# ================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CP_DIR="$PROJECT_DIR/cpp_experiment"
OUT="$SCRIPT_DIR"
THETAS="${THETA:-4}"
mkdir -p "$OUT/results" "$OUT/figures" "$OUT/data"

# 终验修复 (E13 off-by-one): PROJECT_DIR=SCRIPT_DIR/.. 已是 补实验2,
# 不得再拼一层 补实验2 (否则解析为 补实验2/补实验2/... 而 FATAL)。
E4_DATA="$PROJECT_DIR/exp_phi_fix/results/data"

echo "============================================"
echo " 实验13 · 面积 / 长宽比扫描 (E13)"
echo " Date: $(date '+%Y-%m-%d %H:%M:%S')"
echo " CP: $CP_DIR"
echo " OUT: $OUT"
echo "============================================"

# ---- 环境 ----
if command -v python3 &>/dev/null; then export PY=python3
elif command -v python &>/dev/null; then export PY=python
else echo "ERROR: Python not found"; exit 1; fi
if ! command -v g++ &>/dev/null; then echo "ERROR: g++ not found"; exit 1; fi
echo "g++: $(g++ --version | head -1)"

# ---- Step 1: 复制 E4 after-bins (PHI_CERT=1) 到本地 ----
echo ""
echo "[1/3] Copy E4 after-bins -> local data/ ..."
if [ ! -f "$E4_DATA/models_theta${THETAS}.bin" ] || [ ! -f "$E4_DATA/matrix.bin" ]; then
    echo "FATAL: E4 after-bins 不存在 ($E4_DATA, theta=$THETAS) — 请先运行 exp_phi_fix/featurize_run_phi_fix.sh"
    exit 1
fi
for f in matrix.bin models_theta${THETAS}.bin snt.bin; do
    [ -f "$E4_DATA/$f" ] && cp -f "$E4_DATA/$f" "$OUT/data/$f"
done
echo "  data/: $(ls -lh "$OUT/data" | awk 'NR>1 {print $NF, $5}')"

# ---- Step 2: 编译 ----
echo ""
echo "[2/3] Compiling sweep_bench.cpp ..."
g++ -std=c++17 -O3 -march=native -fopenmp -I "$CP_DIR" \
    -o "$OUT/sweep_bench" \
    "$OUT/sweep_bench.cpp" "$CP_DIR/scheme_a.cpp" \
    "$CP_DIR/corrector.cpp" "$CP_DIR/cdf_transform.cpp"
echo "  Compile OK: $(du -h "$OUT/sweep_bench" | cut -f1)"

# ---- Step 3: 运行 ----
echo ""
echo "[3/3] Running sweep_bench ..."
( cd "$OUT" && RMQ_DATA_DIR="$OUT/data" RMQ_THETA="$THETAS" ./sweep_bench > "$OUT/results/sweep_bench.log" 2>&1 ) || {
    echo "WARNING: sweep_bench exit != 0 — 见 results/sweep_bench.log"
}
grep -E "WARNING|FAILED|CSV|s=|ratio=" "$OUT/results/sweep_bench.log" | tail -30 || true

# ---- 出图 (初版草图; 论文终图走 nature-figure 流程) ----
if [ -f "$OUT/plot_sweep.py" ] && [ -f "$OUT/results/sweep_area.csv" ]; then
    echo ""
    echo "[Plot] 初版草图 ..."
    ( cd "$OUT" && "$PY" plot_sweep.py ) || echo "  WARNING: plot_sweep.py 失败 (不影响 CSV 数据)"
fi

echo ""
echo "============================================"
echo " 实验13 完成. $(date '+%Y-%m-%d %H:%M:%S')"
echo " 结果: results/sweep_area.csv (Figure 4.5 数据)"
echo "       results/sweep_aspect.csv (Figure 4.6 数据)"
echo "============================================"
