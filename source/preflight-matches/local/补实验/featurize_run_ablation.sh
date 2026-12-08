#!/bin/bash
# featurize_run_ablation.sh — 实验5 (E5): 消融 (SNT on/off × f16/f32) → 表 4.9 / Figure 4.8
# ===================================================================
# 目录要求 (与 experiments/featurize_entry.sh 相同, 三目录同级):
#   ~/project/
#   ├── datasets/        ← .npy 文件
#   ├── algo/ (或 算法/) ← python/ + cpp/  (含 rmq_*.h, train.py)
#   ├── experiments/     ← (可选) 已跑的基准结果, 用于复用模型+缓存
#   └── 补实验/          ← 本脚本 + ablation.cpp
#
# 用法:
#   bash featurize_run_ablation.sh GROUP1   # 8192² 三个 GRF (快, 先跑这个)
#   bash featurize_run_ablation.sh GROUP2   # 16384² 三个 GRF
#   bash featurize_run_ablation.sh ALL      # 8192 + 16384
#
# 关键:
#   - 全部模型训练均带 PHI_CERT=1 (φ 证书 = ⌈φ_q + 0.5⌉, 吸收 f16 量化误差与
#     int(pred+0.5) 舍入, 与 E4/E6 认证口径一致; 旧模型一律不复用)
#   - SST (noaa_sst_4096) 直接复用 E4 (exp_phi_fix) 的 PHI_CERT=1 after-bins
#   - f16 模型 models_theta${θ}.bin     认证产物存在则跳过训练 (SST 的 θ 跟随
#     E4 主配置 env THETA; GRF 消融固定 θ=4)
#   - f32 模型 models_theta${θ}_f32.bin 用 COMPRESS_W=f32 训练 (复用 greedy cache,
#     只重做压缩+导出, 秒级); 仅当 .phi_cert_f32.ok 标记存在才可跳过
#
# 输出 (每数据集一个子目录):
#   补实验/ablation_results/<ds>/
#     ├── ablation.log   ← 人读摘要
#     ├── ablation.csv   ← config,index_bytes,regular_ns,extreme_ns,correct,total
#     └── matrix.bin / models_theta4.bin / models_theta4_f32.bin / snt.bin
# ===================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULT_DIR="$SCRIPT_DIR/ablation_results"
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
echo " 实验5 (E5) · 消融 (SNT on/off × f16/f32)"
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

# ---- 环境依赖 ----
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
if [ ! -f "$ALGO_DIR/cpp/rmq_scheme_b.h" ] && [ ! -f "$ALGO_DIR/cpp/rmq_common.h" ]; then
    echo "ERROR: $ALGO_DIR/cpp/ headers not found"
    exit 1
fi
if [ ! -f "$SCRIPT_DIR/ablation.cpp" ]; then
    echo "ERROR: ablation.cpp not found in $SCRIPT_DIR"
    exit 1
fi

# ---- 数据集组 ----
GROUP="${1:-GROUP1}"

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
if [ "$GROUP" = "SST" ]; then
    SST_NPY="$DATADIR/noaa_sst_4096.npy"
    [ -f "$SST_NPY" ] || SST_NPY="$ALGO_DIR/noaa_sst_4096.npy"
    add_ds "noaa_sst_4096" "4096" "$SST_NPY"
fi

echo ""
echo "Datasets (GROUP=$GROUP):"
for ((i=0; i<${#DS_NAMES[@]}; i++)); do
    echo "  ${DS_NAMES[$i]}  (${DS_SIZES[$i]}^2)  <- ${DS_NPYS[$i]}"
done

mkdir -p "$RESULT_DIR"

# ---- 复用已存在模型 + 缓存 ----
# 判断目录是否为有效数据目录: 有 matrix.bin + 任一模型 (f16 或 f32).
# 实验1 (verify) 只产出 f32 模型 (models_theta4_f32.bin), 故必须接受 f32 作为标记,
# 否则无法复用实验1 已算好的 matrix/snt/cache, 会从零重训滑动窗口 argmin (最贵).
has_models() {
    [ -f "$1/matrix.bin" ] && ls "$1"/models_theta*.bin >/dev/null 2>&1
}

find_datadir() {
    local ds="$1"
    # E4 (exp_phi_fix) after-bins: PHI_CERT=1 认证产物, SST 的权威 f16 数据源。
    # 优先于 RESULT_DIR: E5b ALL (θ=4) 会先于 E5bSST 在 RESULT_DIR 留下 θ=4 的
    # SST 残留, 若先查 RESULT_DIR 则 E5bSST (θ=16) 会错过 E4 认证 bins 而重训。
    local e4="$PROJECT_DIR/补实验2/exp_phi_fix/results/data"
    if [ "$ds" = "noaa_sst_4096" ] && [ -f "$e4/matrix.bin" ] && [ -f "$e4/models_theta${THETA:-4}.bin" ]; then
        echo "$e4"; return 0
    fi
    if has_models "$RESULT_DIR/$ds"; then echo "$RESULT_DIR/$ds"; return 0; fi
    local vr="$PROJECT_DIR/补实验/verify_results/$ds"
    if has_models "$vr"; then echo "$vr"; return 0; fi
    local bm="$PROJECT_DIR/experiments/results/$ds"
    if has_models "$bm"; then echo "$bm"; return 0; fi
    echo ""; return 1
}

# 软链接缓存目录 (训练数据/种子网格/贪心) 避免重算最贵的滑动窗口 argmin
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
    # 每数据集 θ: SST 跟随 E4 主配置 (env THETA, 默认 4); GRF 默认 4, 可用 GRF_THETA 覆盖
    # (FIXVER=6.1: 单独补跑 GRF @ θ=16 用 `GRF_THETA=16 bash ... GROUP1/ALL`, 不改默认行为)
    DS_THETA="${GRF_THETA:-4}"
    [ "$ds" = "noaa_sst_4096" ] && DS_THETA="${THETA:-4}"
    DS_MODEL="models_theta${DS_THETA}.bin"
    echo ""
    echo "===== [$((i+1))/${#DS_NAMES[@]}] $ds (N=$N) ====="

    OUTDIR="$RESULT_DIR/$ds"
    mkdir -p "$OUTDIR"

    EXISTING="$(find_datadir "$ds" || true)"
    if [ -n "$EXISTING" ]; then
        echo "  [Data] $ds: reuse matrix/snt/bd/cache from $EXISTING"
        # matrix/snt/bd 与 φ 证书无关, 可直接复用; 模型一律不复用:
        #   - 旧 f16 含 s=n 退化尺度 + off-by-one φ (实验1 修复的 bug)
        #   - 旧 f32 无 PHI_CERT=1 证书
        # 唯一例外: E4 after-bins 的 models_theta${DS_THETA}.bin 本身就是 PHI_CERT=1 认证产物。
        for f in matrix.bin snt.bin bd_mini_st.bin; do
            if [ -f "$EXISTING/$f" ] && [ ! -e "$OUTDIR/$f" ]; then
                cp -f "$EXISTING/$f" "$OUTDIR/$f"
            fi
        done
        if [ "$EXISTING" = "$PROJECT_DIR/补实验2/exp_phi_fix/results/data" ] && [ -f "$EXISTING/$DS_MODEL" ]; then
            if [ ! -e "$OUTDIR/$DS_MODEL" ]; then
                cp -f "$EXISTING/$DS_MODEL" "$OUTDIR/$DS_MODEL"
            fi
            echo "  [Data] $DS_MODEL (PHI_CERT=1) reused from E4 after-bins"
            # E4 目录没有算法栈的 greedy cache; 若旧 verify/基准目录有, 一并链接 (SST f32 重训用)
            for csrc in "$PROJECT_DIR/补实验/verify_results/$ds" "$PROJECT_DIR/experiments/results/$ds"; do
                [ -d "$csrc" ] || continue
                link_cache "$OUTDIR" "$csrc"
            done
        fi
        link_cache "$OUTDIR" "$EXISTING"
    fi
    if [ ! -f "$OUTDIR/$DS_MODEL" ]; then
        if [ -f "$NPY" ]; then
            echo "  [Train] $ds (N=$N) f16 (PHI_CERT=1, greedy_v4, theta=$DS_THETA) ..."
            ( cd "$ALGO_DIR/python" && \
              DATA_PATH="$NPY" DATASET="$ds" OUTPUT_DIR="$OUTDIR" THETAS="$DS_THETA" \
              TRAIN_MODE=continuous USE_CDF=0 PHI_CERT=1 COMPRESS_W=f16 MODEL_PREFIX=models_theta \
              "$PY" -u train.py > "$OUTDIR/train_f16.log" 2>&1 )
            grep -E "Total:|K=" "$OUTDIR/train_f16.log" | tail -12 || true
        else
            echo "  [Data] $ds: .npy NOT FOUND at $NPY — SKIP"
            continue
        fi
    else
        echo "  [Data] $ds: $DS_MODEL exists (PHI_CERT=1), skip f16 train"
    fi

    if [ ! -f "$OUTDIR/$DS_MODEL" ]; then
        echo "  [Data] $ds: $DS_MODEL missing — SKIP"
        continue
    fi

    # ---- 训练 f32 (复用 greedy cache, 只重做压缩+导出; 同样 PHI_CERT=1) ----
    if [ -f "$OUTDIR/models_theta${DS_THETA}_f32.bin" ] && [ -f "$OUTDIR/.phi_cert_f32.ok" ]; then
        echo "  [Data] $ds: certified f32 exists, skip f32 train"
    else
        echo "  [Train] $ds (N=$N) f32 (PHI_CERT=1, reuse cache, theta=$DS_THETA) ..."
        ( cd "$ALGO_DIR/python" && \
          DATA_PATH="$NPY" DATASET="$ds" OUTPUT_DIR="$OUTDIR" THETAS="$DS_THETA" \
          TRAIN_MODE=continuous USE_CDF=0 PHI_CERT=1 COMPRESS_W=f32 MODEL_PREFIX=models_theta \
          "$PY" -u train.py > "$OUTDIR/train_f32.log" 2>&1 )
        grep -E "Total:|done in" "$OUTDIR/train_f32.log" | tail -8 || true
        touch "$OUTDIR/.phi_cert_f32.ok"
    fi
    if [ ! -f "$OUTDIR/models_theta${DS_THETA}_f32.bin" ]; then
        echo "  WARNING: models_theta${DS_THETA}_f32.bin missing (f32 配置将 SKIP)"
    fi

    # ---- 编译 ----
    echo "  [Compile] ablation.cpp ..."
    g++ -std=c++17 -O3 -march=native -fopenmp -I "$ALGO_DIR/cpp" \
        -o "$OUTDIR/ablation" "$SCRIPT_DIR/ablation.cpp"
    echo "    Compile OK: $(du -h "$OUTDIR/ablation" | cut -f1)"

    # ---- 运行 ----
    echo "  [Ablation] running ..."
    ( cd "$OUTDIR" && RMQ_DATA_DIR="$OUTDIR" RMQ_THETA="$DS_THETA" \
        OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc)}" \
        "$OUTDIR/ablation" > "$OUTDIR/ablation.log" 2>&1 )

    if [ -f "$OUTDIR/ablation.csv" ]; then
        echo "    ablation.csv:"
        cat "$OUTDIR/ablation.csv"
    fi
done

# ---- 汇总 ----
echo ""
echo "============================================"
echo " 实验5 完成. $(date '+%Y-%m-%d %H:%M:%S')"
echo " 结果目录: $RESULT_DIR"
for d in "$RESULT_DIR"/*/; do
    [ -d "$d" ] || continue
    ds="$(basename "$d")"
    if [ -f "$d/ablation.csv" ]; then
        echo ""
        echo "  $ds:"
        cat "$d/ablation.csv"
    fi
done
echo "============================================"
