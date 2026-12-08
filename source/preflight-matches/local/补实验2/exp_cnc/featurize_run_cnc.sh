#!/bin/bash
# ================================================================
# featurize_run_cnc.sh — 实验12: C_{n,c} 硬实例族 (E12/P6, esa10 Def 1)
# ================================================================
# 目录假设 (与 exp_adversarial/featurize_run_adversarial.sh 相同):
#   ~/project/
#   ├── cpp_experiment/   ← export_binaries.py + scheme_a_plain.h + data/
#   └── 补实验2/exp_cnc/   ← 本目录
#
# 流程: cnc_validate.py (训练+导出) → 编译 cnc_bench.cpp → 运行
# 产物: $CP_DIR/data/models_theta4.bin, matrix.bin (16384², 1 GB)
#       results/cnc_bench.csv, results/cnc_summary.csv, cnc_validate.log, cnc_bench.log
# 时间/内存: 分钟级~小时级 (贪心区域 φ 验证 67M 点), ≥ 16 GB RAM
#
# ⚠ 运行顺序: 必须晚于 E1 (本脚本覆盖 $CP_DIR/data/ 下 E1 的 bins;
#   E1 的结果已在其自身 results/ 目录内, 不受影响)。
# ================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CP_DIR="$PROJECT_DIR/cpp_experiment"
OUT="$SCRIPT_DIR"
mkdir -p "$OUT/results"

echo "============================================"
echo " 实验12 · C_{n,c} 硬实例族 (E12/P6, N=16384, c=256, s=8192)"
echo " Date: $(date '+%Y-%m-%d %H:%M:%S')"
echo " CP: $CP_DIR"
echo " OUT: $OUT"
echo "============================================"

# ---- 检测 python ----
if command -v python3 &>/dev/null; then
    export PY=python3
elif command -v python &>/dev/null; then
    export PY=python
else
    echo "ERROR: Python not found"; exit 1
fi
echo "Python: $($PY --version 2>&1)"

# ---- 环境依赖 (若 experiments/setup_env.sh 存在则调用) ----
if [ -f "$PROJECT_DIR/experiments/setup_env.sh" ]; then
    echo "  [Setup] Running experiments/setup_env.sh ..."
    bash "$PROJECT_DIR/experiments/setup_env.sh"
elif ! "$PY" -c "import numpy, torch" 2>/dev/null; then
    echo "  [Setup] numpy/torch missing; installing ..."
    "$PY" -m pip install --quiet numpy torch 2>/dev/null \
        || "$PY" -m pip install numpy torch
fi

if command -v g++ &>/dev/null; then
    echo "g++:    $(g++ --version | head -1)"
else
    echo "ERROR: g++ not found (run experiments/setup_env.sh first)"
    exit 1
fi

# ---- Step 1: 训练 + 导出 (cnc_validate.py) ----
echo ""
echo "[1/3] cnc_validate.py (解析标签 + 贪心 + PHI_CERT 导出) ..."
( cd "$CP_DIR" && "$PY" -u "$OUT/cnc_validate.py" > "$OUT/results/cnc_validate.log" 2>&1 )
echo "  validate 完成"
grep -E "poison cells|fingerprint|label check|WARNING" "$OUT/results/cnc_validate.log" || true

if [ ! -f "$CP_DIR/data/models_theta4.bin" ] || [ ! -f "$CP_DIR/data/matrix.bin" ]; then
    echo "ERROR: models_theta4.bin / matrix.bin 未生成, 检查 cnc_validate.log"
    exit 1
fi
echo "  models_theta4.bin: $(du -h "$CP_DIR/data/models_theta4.bin" | cut -f1)"
echo "  matrix.bin:        $(du -h "$CP_DIR/data/matrix.bin" | cut -f1)"

# ---- Step 2: 编译 ----
echo ""
echo "[2/3] Compiling cnc_bench.cpp ..."
g++ -std=c++17 -O3 -march=native -I "$CP_DIR" \
    -o "$OUT/cnc_bench" "$OUT/cnc_bench.cpp"
echo "  Compile OK: $(du -h "$OUT/cnc_bench" | cut -f1)"

# ---- Step 3: 运行 (数据经 RMQ_DATA_DIR 定位; cp 而非 symlink, 避免
#      后续实验覆盖 $CP_DIR/data/ 时破坏本实验的本地副本) ----
echo ""
echo "[3/3] Running cnc_bench ..."
# 无条件 cp -f (与 exp_adversarial 同): 旧代码 [ -e ] || cp 在 KEEP_DONE=1
# 断点续跑时会保留上一次中断 cp 留下的截断 bins → 损坏数据跑出假 PASS
for f in matrix.bin models_theta4.bin; do
    cp -f "$CP_DIR/data/$f" "$OUT/$f" || { echo "FATAL: missing $CP_DIR/data/$f"; exit 1; }
done
( cd "$OUT" && RMQ_DATA_DIR="$OUT" ./cnc_bench > "$OUT/results/cnc_bench.log" 2>&1 ) || {
    echo "WARNING: cnc_bench exit != 0 — 见 results/cnc_bench.log"
}
cat "$OUT/results/cnc_bench.log"

echo ""
echo "============================================"
echo " 实验12 完成. $(date '+%Y-%m-%d %H:%M:%S')"
echo " 结果: results/cnc_bench.csv, results/cnc_summary.csv"
echo "============================================"
