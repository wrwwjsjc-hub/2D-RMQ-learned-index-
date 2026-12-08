#!/bin/bash
# ================================================================
# featurize_run_adversarial.sh — 实验1: 对抗矩阵最坏情况 (E1/P0-3)
# ================================================================
# 目录假设 (与 cpp_experiment/featurize_run_7methods.sh 同级三目录):
#   ~/project/
#   ├── cpp_experiment/   ← export_binaries.py + scheme_a_plain.h + data/
#   └── 补实验2/exp_adversarial/  ← 本目录
#
# 流程: adversarial_validate.py (训练+导出) → 编译 adversarial_bench.cpp → 运行
# 产物: $CP_DIR/data/models_theta4.bin, matrix.bin (16384², 1 GB)
#       results/adversarial_bench.csv, adversarial_validate.log, adversarial_bench.log
# 时间/内存: 分钟级~小时级 (贪心区域 φ 验证 67M 点), ≥ 16 GB RAM
# ================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CP_DIR="$PROJECT_DIR/cpp_experiment"
OUT="$SCRIPT_DIR"
mkdir -p "$OUT/results"

echo "============================================"
echo " 实验1 · 对抗矩阵验证 (E1/P0-3, N=16384, s=8192)"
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

# ---- Step 1: 训练 + 导出 (adversarial_validate.py) ----
echo ""
echo "[1/3] adversarial_validate.py (解析标签 + 贪心 + PHI_CERT 导出) ..."
( cd "$CP_DIR" && "$PY" -u "$OUT/adversarial_validate.py" > "$OUT/results/adversarial_validate.log" 2>&1 )
echo "  validate 完成"
grep -E "W_ptr\[31,31\]|POISON|poison cells|ASSERT" "$OUT/results/adversarial_validate.log" || true

if [ ! -f "$CP_DIR/data/models_theta4.bin" ] || [ ! -f "$CP_DIR/data/matrix.bin" ]; then
    echo "ERROR: models_theta4.bin / matrix.bin 未生成, 检查 adversarial_validate.log"
    exit 1
fi
echo "  models_theta4.bin: $(du -h "$CP_DIR/data/models_theta4.bin" | cut -f1)"
echo "  matrix.bin:        $(du -h "$CP_DIR/data/matrix.bin" | cut -f1)"

# ---- Step 2: 编译 ----
echo ""
echo "[2/3] Compiling adversarial_bench.cpp ..."
g++ -std=c++17 -O3 -march=native -I "$CP_DIR" \
    -o "$OUT/adversarial_bench" "$OUT/adversarial_bench.cpp"
echo "  Compile OK: $(du -h "$OUT/adversarial_bench" | cut -f1)"

# ---- Step 3: 运行 (数据经 RMQ_DATA_DIR 定位, cp 复制训练产物) ----
# 旧代码 ln -sf 软链到 cpp_experiment/data: E12 (cnc, 最后一步) 会把该目录
# 覆盖成 CNC 16384² bins → 打包时 E1 的软链证据解析到错误文件; 改用 cp 自包含
echo ""
echo "[3/3] Running adversarial_bench ..."
for f in matrix.bin models_theta4.bin; do
    cp -f "$CP_DIR/data/$f" "$OUT/$f" || { echo "FATAL: missing $CP_DIR/data/$f"; exit 1; }
done
( cd "$OUT" && RMQ_DATA_DIR="$OUT" ./adversarial_bench > "$OUT/results/adversarial_bench.log" 2>&1 ) || {
    echo "WARNING: adversarial_bench exit != 0 — 见 results/adversarial_bench.log"
}
cat "$OUT/results/adversarial_bench.log"

echo ""
echo "============================================"
echo " 实验1 完成. $(date '+%Y-%m-%d %H:%M:%S')"
echo " 结果: results/adversarial_bench.csv"
echo "============================================"
