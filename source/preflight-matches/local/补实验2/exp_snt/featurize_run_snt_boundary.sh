#!/bin/bash
# ================================================================
# featurize_run_snt_boundary.sh — 实验5: SNT 边界敏感路径统计 (E5)
# ================================================================
# 复用 f32 或 f16 模型 + snt.bin (SST 优先 E4 exp_phi_fix after-bins——
# 与 Table 4.9 主格同源; 其次 verify_results / experiments/results /
# cpp_experiment/data 惯例), 编译运行 snt_boundary.cpp。
# 需要 snt.bin — 若缺失则本机训练 (export_binaries.py 会导出 snt.bin)。
#
# 用法:
#   bash featurize_run_snt_boundary.sh
#   DATASET=noaa_sst_4096 N=4096 NPY=... bash featurize_run_snt_boundary.sh
# ================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CP_DIR="$PROJECT_DIR/cpp_experiment"
OUT="$SCRIPT_DIR/results"
mkdir -p "$OUT"

DS="${DATASET:-noaa_sst_4096}"
N="${MATRIX_N:-4096}"
THETAS="${THETA:-4}"
NPY="${NPY:-}"
if [ -z "$NPY" ]; then
    if [ "$DS" = "noaa_sst_4096" ]; then
        NPY="$PROJECT_DIR/noaa_sst/noaa_sst_4096.npy"
        [ -f "$NPY" ] || NPY="$CP_DIR/noaa_sst_4096.npy"
    else
        NPY="$PROJECT_DIR/datasets/${DS}x${N}.npy"
    fi
fi

echo "============================================"
echo " 实验5 · SNT 边界敏感路径统计 (E5)"
echo " Date: $(date '+%Y-%m-%d %H:%M:%S')"
echo " Dataset: $DS (N=$N)"
echo " Out:     $OUT"
echo "============================================"

if command -v python3 &>/dev/null; then export PY=python3
elif command -v python &>/dev/null; then export PY=python
else echo "ERROR: Python not found"; exit 1; fi
if [ -f "$PROJECT_DIR/experiments/setup_env.sh" ]; then
    bash "$PROJECT_DIR/experiments/setup_env.sh"
fi
if ! command -v g++ &>/dev/null; then echo "ERROR: g++ not found"; exit 1; fi

# ---- 定位数据 (matrix.bin + models_theta${THETAS}.bin + snt.bin) ----
# 注意: cpp_experiment/data/ 可能被其他实验 (如 E1 adversarial) 覆盖, 故
# 仅当 REUSE_BINS=1 才复用该目录; verify_results/experiments/results 按
# 数据集子目录存放, 可安全复用。
find_datadir() {
    if [ -f "$OUT/matrix.bin" ] && [ -f "$OUT/models_theta${THETAS}.bin" ] && [ -f "$OUT/snt.bin" ]; then
        echo "$OUT"; return 0
    fi
    local cands=()
    if [ "$DS" = "noaa_sst_4096" ]; then
        # E4 (exp_phi_fix) after-bins: PHI_CERT=1 认证产物, SNT 计数器与
        # Table 4.9 主格 (featurize_run_ablation.sh) 同源 (终验 E5-datadir 修复)
        # 注意: PROJECT_DIR 已是 补实验2, 路径不可再拼一层 补实验2。
        cands+=("$PROJECT_DIR/exp_phi_fix/results/data")
    fi
    cands+=(
        "$PROJECT_DIR/补实验/verify_results/$DS"
        "$PROJECT_DIR/experiments/results/$DS"
    )
    if [ "${REUSE_BINS:-0}" = "1" ]; then
        cands+=("$CP_DIR/data")
    fi
    for d in "${cands[@]}"; do
        if [ -f "$d/models_theta${THETAS}.bin" ] && [ -f "$d/matrix.bin" ] && [ -f "$d/snt.bin" ]; then
            echo "$d"; return 0
        fi
    done
    echo ""; return 1
}

EXISTING="$(find_datadir || true)"
if [ -n "$EXISTING" ]; then
    echo "  [Data] reuse from $EXISTING"
    for f in matrix.bin models_theta${THETAS}.bin snt.bin; do
        if [ ! -e "$OUT/$f" ]; then
            ln -sf "$EXISTING/$f" "$OUT/$f" 2>/dev/null || cp -f "$EXISTING/$f" "$OUT/$f"
        fi
    done
elif [ -f "$NPY" ]; then
    echo "  [Train] $DS (PHI_CERT=1, 导出 snt.bin) ..."
    ( cd "$CP_DIR" && \
      env DATA_PATH="$NPY" DATASET="$DS" MATRIX_N="$N" USE_CDF=0 THETAS="$THETAS" \
          TRAIN_MODE=continuous PHI_CERT=1 "$PY" -u export_binaries.py \
          > "$OUT/train.log" 2>&1 )
    for f in matrix.bin models_theta${THETAS}.bin snt.bin; do
        ln -sf "$CP_DIR/data/$f" "$OUT/$f" 2>/dev/null || cp -f "$CP_DIR/data/$f" "$OUT/$f"
    done
else
    echo "ERROR: .npy not found at $NPY"
    exit 1
fi

for f in matrix.bin models_theta${THETAS}.bin snt.bin; do
    [ -f "$OUT/$f" ] || { echo "ERROR: $f missing"; exit 1; }
done

# ---- 编译 + 运行 ----
# 终验修复 (E5 link): SchemeA::load/query 与 SNTCorrector 为非 inline 定义
# (scheme_a.cpp / corrector.cpp), 只编译 snt_boundary.cpp 会 undefined reference。
echo "  [Compile] snt_boundary.cpp ..."
g++ -std=c++17 -O3 -march=native -I "$CP_DIR" \
    -o "$OUT/snt_boundary" "$SCRIPT_DIR/snt_boundary.cpp" \
    "$CP_DIR/scheme_a.cpp" "$CP_DIR/corrector.cpp" "$CP_DIR/cdf_transform.cpp"
echo "  Compile OK: $(du -h "$OUT/snt_boundary" | cut -f1)"

echo "  [Run] ..."
( cd "$OUT" && RMQ_DATA_DIR="$OUT" RMQ_THETA="$THETAS" "$OUT/snt_boundary" > "$OUT/snt_boundary.log" 2>&1 ) || true
cat "$OUT/snt_boundary.log"

echo ""
echo "============================================"
echo " 实验5 完成. $(date '+%Y-%m-%d %H:%M:%S')"
echo " 结果: results/snt_boundary.csv, results/snt_boundary_summary.csv"
echo "============================================"
