#!/bin/bash
# ================================================================
# featurize_run_instrument.sh — 实验7: 漏斗早期拒绝打点 (E7)
# ================================================================
# EXP_INSTRUMENT=1 + PHI_CERT=1 重训 SST → funnel_instrument.csv
# → parse_instrument.py 汇总 → instrument_summary.csv
#
# 用法: bash featurize_run_instrument.sh
#       DATASET=grf_beta3p5 MATRIX_N=4096 NPY=... bash featurize_run_instrument.sh
# ================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CP_DIR="$PROJECT_DIR/cpp_experiment"
OUT="$SCRIPT_DIR/results"
mkdir -p "$OUT"

DS="${DATASET:-noaa_sst_4096}"
N="${MATRIX_N:-4096}"
THETAS="${THETA:-4}"   # 主配置 θ — master E7 step 传 env THETA="$ESARUN_THETA"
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
echo " 实验7 · 漏斗早期拒绝打点 (E7)"
echo " Date: $(date '+%Y-%m-%d %H:%M:%S')"
echo " Dataset: $DS (N=$N)"
echo " Out:     $OUT"
echo "============================================"

if command -v python3 &>/dev/null; then export PY=python3
elif command -v python &>/dev/null; then export PY=python
else echo "ERROR: Python not found"; exit 1; fi
if [ -f "$PROJECT_DIR/experiments/setup_env.sh" ]; then
    bash "$PROJECT_DIR/experiments/setup_env.sh"
elif ! "$PY" -c "import numpy, torch" 2>/dev/null; then
    "$PY" -m pip install --quiet numpy torch 2>/dev/null || "$PY" -m pip install numpy torch
fi
if [ ! -f "$NPY" ]; then echo "ERROR: .npy not found at $NPY"; exit 1; fi

# ---- 训练 (EXP_INSTRUMENT=1) ----
# 终验修复 (E7 funnel starvation): E4 已用 theta4 填充 cpp_experiment/cache 的
# greedy 缓存, 而 export_binaries.py 会静默复用 (缓存键不含 EXP_INSTRUMENT),
# 导致漏斗打点 CSV 只剩表头 → parse_instrument.py exit 1 断链。训练前清除
# 本数据集的 greedy 缓存, 强制 EXP_INSTRUMENT=1 重算 (+30-60 min)。
echo "  [CacheBuster] remove ${DS} greedy caches (force EXP_INSTRUMENT recompute) ..."
rm -f "$CP_DIR"/cache/${DS}_greedy_models_v4_s*_G256_theta*.pt
echo "  [Train] EXP_INSTRUMENT=1 PHI_CERT=1 ..."
( cd "$CP_DIR" && \
  env DATA_PATH="$NPY" DATASET="$DS" MATRIX_N="$N" USE_CDF=0 THETAS="$THETAS" \
      TRAIN_MODE=continuous PHI_CERT=1 EXP_INSTRUMENT=1 \
      "$PY" -u export_binaries.py > "$OUT/train.log" 2>&1 )
grep -E "theta=|rects|Funnel instrumentation|PHI_CERT" "$OUT/train.log" || true

if [ ! -f "$CP_DIR/data/funnel_instrument.csv" ]; then
    echo "FATAL: funnel_instrument.csv 未生成 (EXP_INSTRUMENT 未生效?)"
    exit 1
fi
cp -f "$CP_DIR/data/funnel_instrument.csv" "$OUT/funnel_instrument.csv"

# ---- 汇总 ----
echo "  [Parse] ..."
"$PY" "$SCRIPT_DIR/parse_instrument.py" \
    "$OUT/funnel_instrument.csv" "$OUT/instrument_summary.csv" > "$OUT/parse.log" 2>&1
cat "$OUT/parse.log"

echo ""
echo "============================================"
echo " 实验7 完成. $(date '+%Y-%m-%d %H:%M:%S')"
echo " 结果: results/funnel_instrument.csv, results/instrument_summary.csv"
echo "============================================"
