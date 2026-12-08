#!/bin/bash
# ================================================================
# featurize_run_phi_fix.sh — 实验4: φ 证书修复验证 (E4/P0-7)
# ================================================================
# 流程: before 审计 (旧管线 bin, 预期 violations>0)
#       → PHI_CERT=1 重训 SST → after 审计 (预期 violations==0)
#       → 编译运行 8 方法基准 (预期 SA No SNT Regular ~65-70 µs,
#         较旧证书版本略慢 — 扫描半径安全的代价)
#       → [6/6] 全量正确性验证 (verify_correctness.cpp, RMQ_VERIFY_F16=1,
#         10510 条查询, 预期 errors==0 — paper Table 4.4 修复后行)
#
# 目录假设 (in-place 布局 — 本脚本位于 补实验2/exp_phi_fix/ 内):
#   PROJECT_DIR = 本脚本上级目录 = 补实验2/
#   ├── cpp_experiment/   ← export_binaries.py + 8 方法基准源码 (由 master
#   │                         runner 从 bundle 根目录建符号链接)
#   ├── noaa_sst/         ← noaa_sst_4096.npy (同上)
#   ├── datasets/         ← grf_*.npy (非 SST 数据, 同上)
#   └── exp_phi_fix/      ← 本目录 (results/ 输出在脚本旁)
#
# 用法:
#   bash featurize_run_phi_fix.sh                 # noaa_sst_4096
#   DATASET=grf_beta3p5 MATRIX_N=4096 NPY=... bash featurize_run_phi_fix.sh
#
# 硬失败语义: after 审计 violations>0 / benchmark·verify CSV 未产出 / verify errors>0
# 均 exit 1 → master runner 据此判 E4 FAIL (不再静默 PASS)。
# ================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CP_DIR="$PROJECT_DIR/cpp_experiment"
OUT="$SCRIPT_DIR/results"
mkdir -p "$OUT" "$OUT/before_bins" "$OUT/after_bins" "$OUT/data"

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
CACHE_DIR="$CP_DIR/cache"

echo "============================================"
echo " 实验4 · φ 证书修复验证 (E4/P0-7)"
echo " Date: $(date '+%Y-%m-%d %H:%M:%S')"
echo " Dataset: $DS (N=$N)"
echo " NPY:     $NPY"
echo " Out:     $OUT"
echo "============================================"

# ---- 环境 ----
if command -v python3 &>/dev/null; then export PY=python3
elif command -v python &>/dev/null; then export PY=python
else echo "ERROR: Python not found"; exit 1; fi
if [ -f "$PROJECT_DIR/experiments/setup_env.sh" ]; then
    bash "$PROJECT_DIR/experiments/setup_env.sh"
elif ! "$PY" -c "import numpy, torch" 2>/dev/null; then
    "$PY" -m pip install --quiet numpy torch 2>/dev/null || "$PY" -m pip install numpy torch
fi
if ! command -v g++ &>/dev/null; then echo "ERROR: g++ not found"; exit 1; fi

train() {  # $1 = PHI_CERT value, $2 = 日志名
    echo "  [Train] PHI_CERT=$1 ..."
    ( cd "$CP_DIR" && \
      env DATA_PATH="$NPY" DATASET="$DS" MATRIX_N="$N" USE_CDF=0 THETAS="$THETAS" \
          TRAIN_MODE=continuous PHI_CERT="$1" "$PY" -u export_binaries.py \
          > "$OUT/$2" 2>&1 )
    grep -E "PHI_CERT|WARNING: phi_cert|Export|export" "$OUT/$2" | tail -20 || true
}

# ---- 1) BEFORE: 旧管线 bin ----
# 注意: cpp_experiment/data/ 可能被其他实验 (如 E1 adversarial) 覆盖, 故默认
# 总是自己训练保证数据一致; 复用需显式 REUSE_BINS=1。
if [ "${REUSE_BINS:-0}" = "1" ] && [ -f "$CP_DIR/data/models_theta${THETAS}.bin" ] && [ -f "$CP_DIR/data/matrix.bin" ]; then
    echo "[1/5] Before-bins: 复用 cpp_experiment/data 中现有 bin (REUSE_BINS=1, 假设为旧管线产物且数据集一致)"
    cp -f "$CP_DIR/data/models_theta${THETAS}.bin" "$CP_DIR/data/matrix.bin" "$OUT/before_bins/"
else
    echo "[1/5] Before-bins: PHI_CERT=0 训练 (复现旧证书)"
    train 0 train_before.log
    cp -f "$CP_DIR/data/models_theta${THETAS}.bin" "$CP_DIR/data/matrix.bin" "$OUT/before_bins/"
fi

# ---- 2) BEFORE 审计 ----
echo "[2/5] Before 审计 ..."
set +e
"$PY" "$SCRIPT_DIR/phi_certificate.py" "$OUT/before_bins/models_theta${THETAS}.bin" \
    "$DS" "$N" "$CACHE_DIR" "$OUT/audit_before.csv" > "$OUT/audit_before.log" 2>&1
rc_before=$?
set -e
cat "$OUT/audit_before.log"
if [ $rc_before -ne 0 ]; then
    echo "FATAL: before 审计失败 (训练缓存缺失? 先在本机跑一次 export_binaries.py)"
    exit 1
fi
# enlarged_by 列 (第 6 列) > 0 的行数 = 证书不足的矩形数
N_BEFORE=$(awk -F, 'NR>1 && $6 > 0 {n++} END {print n+0}' "$OUT/audit_before.csv")

# ---- 3) AFTER: PHI_CERT=1 重训 ----
echo "[3/5] After-bins: PHI_CERT=1 重训 ..."
train 1 train_after.log
cp -f "$CP_DIR/data/models_theta${THETAS}.bin" "$CP_DIR/data/matrix.bin" "$OUT/after_bins/"
cp -f "$CP_DIR/data/models_theta${THETAS}.bin" "$CP_DIR/data/matrix.bin" "$OUT/data/"
[ -f "$CP_DIR/data/snt.bin" ] && cp -f "$CP_DIR/data/snt.bin" "$OUT/data/" || true

# ---- 4) AFTER 审计 ----
echo "[4/5] After 审计 ..."
"$PY" "$SCRIPT_DIR/phi_certificate.py" "$OUT/after_bins/models_theta${THETAS}.bin" \
    "$DS" "$N" "$CACHE_DIR" "$OUT/audit_after.csv" > "$OUT/audit_after.log" 2>&1
cat "$OUT/audit_after.log"
N_AFTER=$(awk -F, 'NR>1 && $6 > 0 {n++} END {print n+0}' "$OUT/audit_after.csv")

echo ""
echo "  PASS 判定: before violations=$N_BEFORE (预期 > 0), after violations=$N_AFTER (预期 == 0)"
if [ "$N_AFTER" -eq 0 ]; then
    echo "  E4 审计 PASS: PHI_CERT 证书修复有效"
else
    echo "FATAL: E4 审计 FAIL: after 仍有 $N_AFTER 个证书不足 (需排查 PHI_CERT 实现) — E4 判失败"
    exit 1
fi

# ---- 5) 8 方法基准 (用 after-bins) ----
echo "[5/5] 编译 + 运行 8 方法基准 ..."
g++ -std=c++17 -O3 -march=native -fopenmp -I "$CP_DIR" \
    -o "$OUT/benchmark_7methods" \
    "$CP_DIR/benchmark_7methods.cpp" "$CP_DIR/scheme_a.cpp" \
    "$CP_DIR/corrector.cpp" "$CP_DIR/cdf_transform.cpp"
echo "  Compile OK: $(du -h "$OUT/benchmark_7methods" | cut -f1)"
set +e
( cd "$OUT" && RMQ_THETA="$THETAS" OMP_NUM_THREADS="$(nproc)" ./benchmark_7methods > "$OUT/benchmark.log" 2>&1 )
brc=$?
set -e
cp -f "$OUT/data/benchmark_7methods.csv" "$OUT/benchmark_7methods.csv" 2>/dev/null || true
grep -E "Regular|Extreme|Scheme A|Sparse|YA|Segment|Block|avg|µs" "$OUT/benchmark.log" | tail -40 || true
[ -f "$OUT/benchmark_7methods.csv" ] || { echo "FATAL: benchmark 未产出 benchmark_7methods.csv (exit=$brc) — E4 判失败"; exit 1; }
[ "$brc" -eq 0 ] || echo "  WARNING: benchmark exit=$brc 但 CSV 已产出 (部分方法行可能缺失, 结果仍可用)"

# ---- 6) 全量正确性验证 (released f16 + PHI_CERT bins) ----
echo "[6/6] verify_correctness (RMQ_VERIFY_F16=1, 10510 条查询) ..."
ALGO_DIR="$PROJECT_DIR/算法"
[ -d "$ALGO_DIR" ] || ALGO_DIR="$PROJECT_DIR/algo"
if [ ! -d "$ALGO_DIR/cpp" ] || [ ! -f "$PROJECT_DIR/补实验/verify_correctness.cpp" ]; then
    echo "FATAL: 算法/cpp 或 补实验/verify_correctness.cpp 缺失 — 无法验证 [6/6], E4 判失败 (上传包不完整)"
    exit 1
else
    g++ -std=c++17 -O3 -march=native -fopenmp -I "$ALGO_DIR/cpp" \
        -o "$OUT/verify" "$PROJECT_DIR/补实验/verify_correctness.cpp"
    echo "  Compile OK: $(du -h "$OUT/verify" | cut -f1)"
    set +e
    ( cd "$OUT" && RMQ_DATA_DIR="$OUT/data" RMQ_VERIFY_F16=1 RMQ_THETA="$THETAS" \
        OMP_NUM_THREADS="$(nproc)" "$OUT/verify" > "$OUT/verify.log" 2>&1 )
    vrc=$?
    set -e
    cp -f "$OUT/verify_correctness.csv" "$OUT/verify_correctness.csv" 2>/dev/null || true
    grep -E "VERDICT|Our Scheme|TOTAL" "$OUT/verify.log" || true
    [ -f "$OUT/verify_correctness.csv" ] || { echo "FATAL: verify 未产出 verify_correctness.csv (exit=$vrc) — E4 判失败"; exit 1; }
    [ "$vrc" -eq 0 ] || echo "  WARNING: verify exit=$vrc 但 CSV 已产出"
    N_ERR=$(awk -F, '$1=="Our Scheme" && $2=="ALL" {print $6}' "$OUT/verify_correctness.csv" 2>/dev/null | head -1)
    if [ -n "$N_ERR" ] && [ "$N_ERR" = "0" ]; then
        echo "  E4 [6/6] PASS: Our Scheme 10510 条查询 errors==0 (Table 4.4 修复后行)"
    else
        echo "FATAL: E4 [6/6] Our Scheme errors=${N_ERR:-缺失} — E4 判失败 (不再静默 PASS)"
        exit 1
    fi
fi

echo ""
echo "============================================"
echo " 实验4 完成. $(date '+%Y-%m-%d %H:%M:%S')"
echo " 结果: audit_before.csv / audit_after.csv / benchmark_7methods.csv / benchmark.log / verify.log"
echo "============================================"
