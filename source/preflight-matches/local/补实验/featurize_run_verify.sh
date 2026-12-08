#!/bin/bash
# featurize_run_verify.sh — 实验1: 正确性验证 featurize 运行脚本
# ===================================================================
# 目录要求 (与 experiments/featurize_entry.sh 相同, 三目录同级):
#   ~/project/
#   ├── datasets/        ← .npy 文件
#   ├── algo/ (或 算法/) ← python/ + cpp/  (含 rmq_*.h)
#   ├── experiments/     ← (可选) 已跑的基准结果, 用于复用模型避免重训
#   └── 补实验/          ← 本脚本 + verify_correctness.cpp
#
# 用法:
#   bash featurize_run_verify.sh GROUP1   # 8192² 三个 GRF 数据集
#   bash featurize_run_verify.sh GROUP2   # 16384² 三个 GRF 数据集
#   bash featurize_run_verify.sh ALL      # 8192 + 16384 + SST@4096
#   bash featurize_run_verify.sh SST      # 仅 NOAA SST@4096 (有并列最小值, 测 tie-break)
#
# 输出 (每数据集一个子目录):
#   补实验/verify_results/<ds>/
#     ├── verify.log              ← 人读摘要 (含 PASS/FAIL 判定)
#     ├── verify_correctness.csv  ← 逐方法 × 逐类别统计
#     └── matrix.bin / models_theta4.bin / snt.bin / train.log (训练产物或复用)
# ===================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULT_DIR="$SCRIPT_DIR/verify_results"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# ---- 定位算法目录 (优先 算法; algo 为历史遗留目录名, 若存在说明上传包含旧代码) ----
if [ -d "$PROJECT_DIR/算法" ]; then
    ALGO_DIR="$PROJECT_DIR/算法"
elif [ -d "$PROJECT_DIR/algo" ]; then
    ALGO_DIR="$PROJECT_DIR/algo"
else
    echo "ERROR: Cannot find algo/ or 算法/ under $PROJECT_DIR"
    ls -la "$PROJECT_DIR"
    exit 1
fi

DATADIR="$PROJECT_DIR/datasets"

echo "============================================"
echo " 实验1 · 正确性验证 (2D Learned RMQ)"
echo " Date: $(date '+%Y-%m-%d %H:%M:%S')"
echo " Project: $PROJECT_DIR"
echo " Algo:    $ALGO_DIR"
echo " Data:    $DATADIR"
echo " Results: $RESULT_DIR"
echo "============================================"

# ---- 检测 python ----
if command -v python3 &>/dev/null; then
    export PY=python3
elif command -v python &>/dev/null; then
    export PY=python
else
    echo "ERROR: Python not found"
    exit 1
fi
echo "Python: $($PY --version 2>&1)"

# ---- 环境依赖 (若 experiments/setup_env.sh 存在则调用; 否则缺依赖时内联安装) ----
#     setup_env.sh 幂等: 已装则仅打印版本, 未装则安装 g++ / numpy / torch。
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

# ---- 前置检查 ----
if [ ! -f "$ALGO_DIR/cpp/benchmark.cpp" ] && [ ! -f "$ALGO_DIR/cpp/rmq_common.h" ]; then
    echo "ERROR: $ALGO_DIR/cpp/ headers not found"
    exit 1
fi
if [ ! -f "$SCRIPT_DIR/verify_correctness.cpp" ]; then
    echo "ERROR: verify_correctness.cpp not found in $SCRIPT_DIR"
    exit 1
fi

# ---- 数据集组 ----
GROUP="${1:-ALL}"

DS_NAMES=(); DS_SIZES=(); DS_NPYS=()
add_ds() { DS_NAMES+=("$1"); DS_SIZES+=("$2"); DS_NPYS+=("$3"); }

if [ "$GROUP" = "ALL" ] || [ "$GROUP" = "GROUP1" ]; then
    for b in smooth moderate rough; do
        add_ds "grf_${b}_8192" "8192" "$DATADIR/grf_${b}_8192x8192.npy"
    done
fi
if [ "$GROUP" = "ALL" ] || [ "$GROUP" = "GROUP2" ]; then
    for b in smooth moderate rough; do
        add_ds "grf_${b}_16384" "16384" "$DATADIR/grf_${b}_16384x16384.npy"
    done
fi
if [ "$GROUP" = "ALL" ] || [ "$GROUP" = "SST" ]; then
    SST_NPY="$DATADIR/noaa_sst_4096.npy"
    [ -f "$SST_NPY" ] || SST_NPY="$ALGO_DIR/noaa_sst_4096.npy"
    add_ds "noaa_sst_4096" "4096" "$SST_NPY"
fi

echo ""
echo "Datasets (GROUP=$GROUP):"
for ((i=0; i<${#DS_NAMES[@]}; i++)); do
    echo "  ${DS_NAMES[$i]}  (${DS_SIZES[$i]}^2)  <- ${DS_NPYS[$i]}"
done

# ---- 训练/复用 + 编译 + 验证 ----
mkdir -p "$RESULT_DIR"

# 返回已存在 .bin 的目录 (优先 verify_results 自身, 其次 benchmark results)
# 注意: 正确性验证用 f32 模型 (models_theta4_f32.bin) 消除 f16 量化误差
find_datadir() {
    local ds="$1"
    if [ -f "$RESULT_DIR/$ds/models_theta4_f32.bin" ] && [ -f "$RESULT_DIR/$ds/matrix.bin" ]; then
        echo "$RESULT_DIR/$ds"; return 0
    fi
    local bm="$PROJECT_DIR/experiments/results/$ds"
    if [ -f "$bm/models_theta4_f32.bin" ] && [ -f "$bm/matrix.bin" ]; then
        echo "$bm"; return 0
    fi
    echo ""; return 1
}

# 复用缓存 (训练数据/种子网格/贪心) — 避免重算最贵的滑动窗口 argmin
link_cache() {
    local out="$1" src="$2"
    for sub in cache cache_traditional; do
        if [ -d "$src/$sub" ] && [ ! -e "$out/$sub" ]; then
            ln -s "$src/$sub" "$out/$sub" 2>/dev/null || cp -r "$src/$sub" "$out/$sub"
            echo "  [Cache] reuse $sub from $src"
        fi
    done
}

for ((i=0; i<${#DS_NAMES[@]}; i++)); do
    ds="${DS_NAMES[$i]}"; N="${DS_SIZES[$i]}"; NPY="${DS_NPYS[$i]}"
    echo ""
    echo "===== [$((i+1))/${#DS_NAMES[@]}] $ds (N=$N) ====="

    OUTDIR="$RESULT_DIR/$ds"
    mkdir -p "$OUTDIR"

    # ---- 训练 (复用已存在的 .bin 避免重训) ----
    # 注意: find_datadir 未命中时 return 1, 在 set -e 下会静默终止脚本, 故加 `|| true`
    EXISTING="$(find_datadir "$ds" || true)"
    if [ -n "$EXISTING" ]; then
        echo "  [Data] $ds: reuse models from $EXISTING (skip training)"
        for f in matrix.bin models_theta4_f32.bin snt.bin bd_mini_st.bin; do
            if [ -f "$EXISTING/$f" ] && [ ! -e "$OUTDIR/$f" ]; then
                ln -sf "$EXISTING/$f" "$OUTDIR/$f" 2>/dev/null || cp -f "$EXISTING/$f" "$OUTDIR/$f"
            fi
        done
    elif [ -f "$NPY" ]; then
        # 复用 benchmark 缓存 (若存在), 避免重算滑动窗口 argmin
        BM_DIR="$PROJECT_DIR/experiments/results/$ds"
        link_cache "$OUTDIR" "$BM_DIR"
        echo "  [Train] $ds (N=$N) ..."
        # PHI_CERT=1: 存储 φ_cert = ⌈φ_q+0.5⌉ (f32 发布权重上重算, 吸收
        # C++ 端 int(pred+0.5) 取整), 与 rmq_scheme_b.h radius=φ 语义一致
        ( cd "$ALGO_DIR/python" && \
          DATA_PATH="$NPY" DATASET="$ds" OUTPUT_DIR="$OUTDIR" THETAS=4 \
          TRAIN_MODE=continuous USE_CDF=0 COMPRESS_W=f32 PHI_CERT=1 \
          MODEL_PREFIX=models_theta \
          "$PY" -u train.py > "$OUTDIR/train.log" 2>&1 )
        for f in matrix.bin models_theta4_f32.bin snt.bin; do
            if [ -f "$OUTDIR/$f" ]; then echo "      $f: $(du -h "$OUTDIR/$f" | cut -f1)"; else echo "      $f: MISSING"; fi
        done
        grep -E "Total:|K=" "$OUTDIR/train.log" | tail -15 || true
    else
        echo "  [Data] $ds: .npy NOT FOUND at $NPY — SKIP"
        continue
    fi

    if [ ! -f "$OUTDIR/matrix.bin" ]; then
        echo "  [Data] $ds: matrix.bin missing after training — SKIP"
        continue
    fi

    # ---- 编译验证器 ----
    echo "  [Compile] verify_correctness.cpp ..."
    g++ -std=c++17 -O3 -march=native -fopenmp -I "$ALGO_DIR/cpp" \
        -o "$OUTDIR/verify" "$SCRIPT_DIR/verify_correctness.cpp"
    echo "    Compile OK: $(du -h "$OUTDIR/verify" | cut -f1)"

    # ---- 运行 ----
    echo "  [Verify] running ..."
    set +e
    ( cd "$OUTDIR" && RMQ_DATA_DIR="$OUTDIR" OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc)}" \
        "$OUTDIR/verify" > "$OUTDIR/verify.log" 2>&1 )
    rc=$?
    set -e

    if [ -f "$OUTDIR/verify.log" ]; then
        grep -E "VERDICT|TOTAL|OpenMP" "$OUTDIR/verify.log" || true
    fi
    if [ $rc -ne 0 ]; then
        echo "  WARNING: $ds verify exit=$rc (存在 value 不一致, 需排查)"
    else
        echo "  OK: $ds 正确性验证通过 (exit=0)"
    fi
done

# ---- 汇总 ----
echo ""
echo "============================================"
echo " 实验1 完成. $(date '+%Y-%m-%d %H:%M:%S')"
echo " 结果目录: $RESULT_DIR"
for d in "$RESULT_DIR"/*/; do
    [ -d "$d" ] || continue
    ds="$(basename "$d")"
    if [ -f "$d/verify_correctness.csv" ]; then
        echo "  $ds: verify_correctness.csv ($(wc -l < "$d/verify_correctness.csv") lines)"
        grep -E "VERDICT" "$d/verify.log" 2>/dev/null || true
    fi
done
echo "============================================"
