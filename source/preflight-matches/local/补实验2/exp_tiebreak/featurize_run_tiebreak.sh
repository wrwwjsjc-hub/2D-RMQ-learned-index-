#!/bin/bash
# ================================================================
# featurize_run_tiebreak.sh — 实验3: SST tie-break 不一致根因定位 (E3/P0-7)
# ================================================================
# 骨架: 补实验/featurize_run_verify.sh (读它): 定位/复用 models_theta4_f32.bin
# + matrix.bin (verify_results 或 experiments/results 的 find_datadir/symlink 惯例),
# 先跑 verify_correctness.cpp (RMQ_DUMP_MISMATCH=1) 生成 mismatch_queries.csv,
# 再编译运行 tiebreak_audit.cpp, 输出集中到 results/。
#
# 目录假设:
#   ~/project/
#   ├── datasets/        ← .npy
#   ├── algo/ (或 算法/) ← python/ + cpp/ (rmq_*.h, verify 所需)
#   ├── experiments/     ← (可选) 已跑基准结果, 复用 f32 模型避免重训
#   ├── 补实验/          ← verify_correctness.cpp
#   ├── noaa_sst/        ← noaa_sst_4096.npy
#   └── 补实验2/exp_tiebreak/ ← 本目录
#
# 用法:
#   bash featurize_run_tiebreak.sh                  # noaa_sst_4096 (有并列最小值)
#   DATASET=grf_smooth_8192 NPY=/path/x.npy bash featurize_run_tiebreak.sh
# ================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/results"
mkdir -p "$OUT"

# ---- 定位算法目录 (优先 算法; algo 为历史遗留目录名, 若存在说明上传包含旧代码) ----
if [ -d "$PROJECT_DIR/算法" ]; then
    ALGO_DIR="$PROJECT_DIR/算法"
elif [ -d "$PROJECT_DIR/algo" ]; then
    ALGO_DIR="$PROJECT_DIR/algo"
else
    echo "ERROR: Cannot find algo/ or 算法/ under $PROJECT_DIR"
    exit 1
fi
DATADIR="$PROJECT_DIR/datasets"

DS="${DATASET:-noaa_sst_4096}"
NPY="${NPY:-}"
if [ -z "$NPY" ]; then
    if [ "$DS" = "noaa_sst_4096" ]; then
        NPY="$PROJECT_DIR/noaa_sst/noaa_sst_4096.npy"
        [ -f "$NPY" ] || NPY="$ALGO_DIR/noaa_sst_4096.npy"
    else
        # grf_<name>_<N>: 从数据集名解析 npy 路径
        N="${DS##*_}"
        NPY="$DATADIR/${DS}x${N}.npy"
    fi
fi

echo "============================================"
echo " 实验3 · tie-break 不一致审计 (E3/P0-7)"
echo " Date: $(date '+%Y-%m-%d %H:%M:%S')"
echo " Dataset: $DS"
echo " NPY:     $NPY"
echo " Algo:    $ALGO_DIR"
echo " Out:     $OUT"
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

# ---- 环境依赖 ----
if [ -f "$PROJECT_DIR/experiments/setup_env.sh" ]; then
    echo "  [Setup] Running experiments/setup_env.sh ..."
    bash "$PROJECT_DIR/experiments/setup_env.sh"
elif ! "$PY" -c "import numpy, torch" 2>/dev/null; then
    "$PY" -m pip install --quiet numpy torch 2>/dev/null \
        || "$PY" -m pip install numpy torch
fi
if ! command -v g++ &>/dev/null; then
    echo "ERROR: g++ not found"; exit 1
fi

# ---- 定位/复用 f32 模型 (find_datadir 惯例, 与 featurize_run_verify.sh 相同) ----
find_datadir() {
    if [ -f "$OUT/models_theta4_f32.bin" ] && [ -f "$OUT/matrix.bin" ]; then
        echo "$OUT"; return 0
    fi
    local vd="$PROJECT_DIR/补实验/verify_results/$DS"
    if [ -f "$vd/models_theta4_f32.bin" ] && [ -f "$vd/matrix.bin" ]; then
        echo "$vd"; return 0
    fi
    local bm="$PROJECT_DIR/experiments/results/$DS"
    if [ -f "$bm/models_theta4_f32.bin" ] && [ -f "$bm/matrix.bin" ]; then
        echo "$bm"; return 0
    fi
    echo ""; return 1
}

EXISTING="$(find_datadir || true)"
if [ -n "$EXISTING" ]; then
    echo "  [Data] reuse f32 models from $EXISTING (skip training)"
    for f in matrix.bin models_theta4_f32.bin snt.bin; do
        if [ -f "$EXISTING/$f" ] && [ ! -e "$OUT/$f" ]; then
            ln -sf "$EXISTING/$f" "$OUT/$f" 2>/dev/null || cp -f "$EXISTING/$f" "$OUT/$f"
        fi
    done
elif [ -f "$NPY" ]; then
    echo "  [Train] $DS ... (f32 模型, 消除 f16 量化误差 — 与 verify 管线一致)"
    ( cd "$ALGO_DIR/python" && \
      DATA_PATH="$NPY" DATASET="$DS" OUTPUT_DIR="$OUT" THETAS=4 \
      TRAIN_MODE=continuous USE_CDF=0 COMPRESS_W=f32 MODEL_PREFIX=models_theta \
      "$PY" -u train.py > "$OUT/train.log" 2>&1 )
    for f in matrix.bin models_theta4_f32.bin snt.bin; do
        if [ -f "$OUT/$f" ]; then echo "      $f: $(du -h "$OUT/$f" | cut -f1)"; else echo "      $f: MISSING"; fi
    done
else
    echo "ERROR: .npy not found at $NPY"
    exit 1
fi

if [ ! -f "$OUT/matrix.bin" ] || [ ! -f "$OUT/models_theta4_f32.bin" ]; then
    echo "ERROR: matrix.bin / models_theta4_f32.bin missing"
    exit 1
fi

# ---- 编译 verify_correctness.cpp (补实验, 与 featurize_run_verify.sh 同法) ----
echo "  [Compile] verify_correctness.cpp ..."
g++ -std=c++17 -O3 -march=native -fopenmp -I "$ALGO_DIR/cpp" \
    -o "$OUT/verify" "$PROJECT_DIR/补实验/verify_correctness.cpp"
echo "    Compile OK: $(du -h "$OUT/verify" | cut -f1)"

# ---- 运行 verify (RMQ_DUMP_MISMATCH=1 → mismatch_queries.csv) ----
echo "  [Verify] running (RMQ_DUMP_MISMATCH=1) ..."
set +e
( cd "$OUT" && RMQ_DATA_DIR="$OUT" RMQ_DUMP_MISMATCH=1 \
    OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc)}" "$OUT/verify" > "$OUT/verify.log" 2>&1 )
rc=$?
set -e
grep -E "VERDICT|Dumped" "$OUT/verify.log" || true
echo "    verify exit=$rc (1 = 存在 value 不一致, 属预期现象待审计)"

if [ ! -f "$OUT/mismatch_queries.csv" ]; then
    echo "WARNING: mismatch_queries.csv 未生成 (verify 崩溃或全部一致) — 审计将以 NO_MISMATCH 正常退出"
fi

# ---- 编译审计器 ----
echo "  [Compile] tiebreak_audit.cpp ..."
g++ -std=c++17 -O3 -march=native -I "$ALGO_DIR/cpp" \
    -o "$OUT/tiebreak_audit" "$SCRIPT_DIR/tiebreak_audit.cpp"
echo "    Compile OK: $(du -h "$OUT/tiebreak_audit" | cut -f1)"

# ---- 运行审计器 ----
echo "  [Audit] running ..."
( cd "$OUT" && RMQ_DATA_DIR="$OUT" "$OUT/tiebreak_audit" > "$OUT/tiebreak_audit.log" 2>&1 ) || true
cat "$OUT/tiebreak_audit.log"

echo ""
echo "============================================"
echo " 实验3 完成. $(date '+%Y-%m-%d %H:%M:%S')"
echo " 结果: results/tiebreak_audit.csv, results/verify_correctness.csv, results/mismatch_queries.csv"
echo "============================================"
