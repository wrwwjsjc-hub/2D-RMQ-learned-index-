#!/bin/bash
# featurize_run_rerun_fixed.sh — tie-break 修复后的重跑: 验证 + 基准 + routing-only 消融
# =====================================================================================
# 背景:
#   2026-07-31 的 GRF benchmark (result/<N>/<ds>/benchmark.csv) 使用旧版 rmq_scheme_b.h,
#   其 uncovered (poison) 正方形被静默跳过 → GRF Regular 时间 (134µs/887µs) 测量的是
#   一个会返回错误答案的查询路径, 不可用于论文。当前 rmq_scheme_b.h 已修复
#   (poison 正方形暴力扫描 + 全局平局约定 better_candidate; radius = 存储 φ_cert)。
#   本脚本:
#
#   (A) 重编译 verify_correctness + benchmark (含 routing-only 消融行);
#   (B) 对每组数据集:
#         1. 数据解析 — 只接受 PHI_CERT=1 认证 bin:
#            · SST@4096: 优先复用 E4 (exp_phi_fix) after-bins + phi_certificate.py
#              审计 (abort if enlarged_by>0);
#            · 其余组: 复用 experiments/results/<ds>/ 仅当其 train.log 含
#              "PHI_CERT" (认证溯源); 否则用 算法/python/train.py PHI_CERT=1 重训;
#         2. verify (RMQ_VERIFY_F16=1, released f16 bins)
#            → 期望 GRF 10510/0/0, SST errors==0 (tie 不计入)
#         3. benchmark       → 修正路径 + φ_cert 半径下的真实查询时间 (新表 4.x 数据)
#         4. routing-only    → RMQ_ROUTING_ONLY_ABLATION=1, 同空间路由表+格内暴力基线
#
# 用法 (在 featurize 上, 目录结构同 featurize_run_verify.sh):
#   bash featurize_run_rerun_fixed.sh ALL      # 9 组 GRF + SST
#   bash featurize_run_rerun_fixed.sh SST      # 仅 noaa_sst_4096
#   bash featurize_run_rerun_fixed.sh GROUP1   # 8192² 三个 GRF
#   bash featurize_run_rerun_fixed.sh GROUP2   # 16384² 三个 GRF
#   bash featurize_run_rerun_fixed.sh GROUP3   # 4096² 三个 GRF (paper Table 4.4 补行)
#
# 输出:
#   补实验/rerun_fixed/<ds>/
#     ├── verify.log / verify_correctness.csv
#     ├── benchmark.log / benchmark_corrected.csv
#     ├── benchmark_routing_only.log / benchmark_routing_only.csv
#     └── train.log (重训时) / phi_cert_audit.csv (E4 bin 审计时)
# =====================================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULT_DIR="$SCRIPT_DIR/rerun_fixed"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [ -d "$PROJECT_DIR/算法" ]; then
    ALGO_DIR="$PROJECT_DIR/算法"
elif [ -d "$PROJECT_DIR/algo" ]; then
    ALGO_DIR="$PROJECT_DIR/algo"
else
    echo "ERROR: Cannot find algo/ or 算法/ under $PROJECT_DIR"; exit 1
fi

DATADIR="$PROJECT_DIR/datasets"
PHI_FIX_DATA="$PROJECT_DIR/补实验2/exp_phi_fix/results/data"
PHI_CERT_AUDIT="$PROJECT_DIR/补实验2/exp_phi_fix/phi_certificate.py"
CP_CACHE="$PROJECT_DIR/cpp_experiment/cache"

echo "============================================"
echo " Rerun after tie-break + poison-path fix"
echo " Date: $(date '+%Y-%m-%d %H:%M:%S')"
echo " Algo:    $ALGO_DIR"
echo " Results: $RESULT_DIR"
echo "============================================"

if ! command -v g++ &>/dev/null; then
    echo "ERROR: g++ not found (run experiments/setup_env.sh first)"; exit 1
fi
if ! command -v python3 &>/dev/null; then
    echo "ERROR: python3 not found"; exit 1
fi
echo "g++: $(g++ --version | head -1)"

GROUP="${1:-ALL}"
DS_NAMES=(); DS_SIZES=()
add_ds() { DS_NAMES+=("$1"); DS_SIZES+=("$2"); }

if [ "$GROUP" = "ALL" ] || [ "$GROUP" = "GROUP1" ]; then
    for b in smooth moderate rough; do add_ds "grf_${b}_8192"  "8192";  done
fi
if [ "$GROUP" = "ALL" ] || [ "$GROUP" = "GROUP2" ]; then
    for b in smooth moderate rough; do add_ds "grf_${b}_16384" "16384"; done
fi
if [ "$GROUP" = "ALL" ] || [ "$GROUP" = "GROUP3" ]; then
    for b in smooth moderate rough; do add_ds "grf_${b}_4096"  "4096";  done
fi
if [ "$GROUP" = "ALL" ] || [ "$GROUP" = "SST" ]; then
    add_ds "noaa_sst_4096" "4096"
fi

echo "Datasets (GROUP=$GROUP): ${DS_NAMES[*]}"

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

mkdir -p "$RESULT_DIR"

for ((i=0; i<${#DS_NAMES[@]}; i++)); do
    ds="${DS_NAMES[$i]}"; N="${DS_SIZES[$i]}"
    # 每数据集 θ: SST 跟随 E4 主配置 (env THETA, 默认 4); GRF 默认 4, 可用 GRF_THETA 覆盖
    # (FIXVER=6.1: 单独补跑 GRF @ θ=16 用 `GRF_THETA=16 bash ... GROUP1/ALL`, 不改默认行为)
    DS_THETA="${GRF_THETA:-4}"
    [ "$ds" = "noaa_sst_4096" ] && DS_THETA="${THETA:-4}"
    DS_MODEL="models_theta${DS_THETA}.bin"
    echo ""
    echo "===== [$((i+1))/${#DS_NAMES[@]}] $ds (N=$N) ====="

    OUTDIR="$RESULT_DIR/$ds"
    mkdir -p "$OUTDIR"

    # ================================================================
    # ---- 数据解析: 只接受 PHI_CERT=1 认证 bin ----
    # ================================================================
    SRC=""
    if [ "$ds" = "noaa_sst_4096" ] && [ -f "$PHI_FIX_DATA/$DS_MODEL" ] \
       && [ -f "$PHI_FIX_DATA/matrix.bin" ]; then
        # (a) E4 after-bins (cpp_experiment exporter, PHI_CERT=1) + 独立审计
        echo "  [Data] E4 after-bins found at $PHI_FIX_DATA — auditing certificate ..."
        if [ ! -f "$PHI_CERT_AUDIT" ]; then
            echo "  FATAL: phi_certificate.py missing ($PHI_CERT_AUDIT)"; exit 1
        fi
        python3 "$PHI_CERT_AUDIT" "$PHI_FIX_DATA/$DS_MODEL" \
            "$ds" "$N" "$CP_CACHE" "$OUTDIR/phi_cert_audit.csv" \
            > "$OUTDIR/phi_cert_audit.log" 2>&1
        cat "$OUTDIR/phi_cert_audit.log"
        N_BAD=$(awk -F, 'NR>1 && $6 > 0 {n++} END {print n+0}' "$OUTDIR/phi_cert_audit.csv")
        if [ "$N_BAD" -gt 0 ]; then
            echo "  FATAL: E4 after-bins 有 $N_BAD 个矩形证书不足 (enlarged_by>0) — 禁止使用"
            exit 1
        fi
        echo "  [Data] certificate audit PASS (0 violations)"
        SRC="$PHI_FIX_DATA"
        for f in matrix.bin $DS_MODEL snt.bin; do
            [ -f "$SRC/$f" ] && cp -f "$SRC/$f" "$OUTDIR/$f"
        done
    elif [ -f "$PROJECT_DIR/experiments/results/$ds/train.log" ] && \
         grep -q "PHI_CERT" "$PROJECT_DIR/experiments/results/$ds/train.log"; then
        # (b) 认证溯源的 算法-stack bins (train.log 含 PHI_CERT 行)
        SRC="$PROJECT_DIR/experiments/results/$ds"
        echo "  [Data] certified 算法-stack bins at $SRC (train.log has PHI_CERT)"
        for f in matrix.bin $DS_MODEL snt.bin; do
            if [ -f "$SRC/$f" ] && [ ! -e "$OUTDIR/$f" ]; then
                ln -sf "$SRC/$f" "$OUTDIR/$f" 2>/dev/null || cp -f "$SRC/$f" "$OUTDIR/$f"
            fi
        done
    else
        # (c) 重训 (PHI_CERT=1, f16 released bins → models_theta${DS_THETA}.bin)
        NPY="$DATADIR/${ds}x${N}.npy"
        if [ "$ds" = "noaa_sst_4096" ]; then
            NPY="$DATADIR/noaa_sst_4096.npy"
            [ -f "$NPY" ] || NPY="$ALGO_DIR/noaa_sst_4096.npy"
        fi
        if [ ! -f "$NPY" ]; then
            echo "  [Data] $ds: .npy NOT FOUND at $NPY — SKIP"
            continue
        fi
        link_cache "$OUTDIR" "$PROJECT_DIR/experiments/results/$ds" 2>/dev/null || true
        echo "  [Train] $ds (N=$N) PHI_CERT=1 ..."
        ( cd "$ALGO_DIR/python" && \
          DATA_PATH="$NPY" DATASET="$ds" OUTPUT_DIR="$OUTDIR" THETAS="$DS_THETA" \
          TRAIN_MODE=continuous USE_CDF=0 PHI_CERT=1 MODEL_PREFIX=models_theta \
          "$(command -v python3)" -u train.py > "$OUTDIR/train.log" 2>&1 )
        grep -E "PHI_CERT|Total:|WARNING" "$OUTDIR/train.log" | tail -20 || true
        SRC="$OUTDIR"
    fi

    if [ ! -f "$OUTDIR/matrix.bin" ] || [ ! -f "$OUTDIR/$DS_MODEL" ]; then
        echo "  [Data] $ds: matrix.bin / $DS_MODEL missing — SKIP"
        continue
    fi

    # ---- 编译 (修复后的头文件) ----
    echo "  [Compile] verify + benchmark ..."
    g++ -std=c++17 -O3 -march=native -fopenmp -I "$ALGO_DIR/cpp" \
        -o "$OUTDIR/verify" "$SCRIPT_DIR/verify_correctness.cpp"
    g++ -std=c++17 -O3 -march=native -I "$ALGO_DIR/cpp" \
        -o "$OUTDIR/benchmark" "$ALGO_DIR/cpp/benchmark.cpp"

    # ---- (1) 正确性 (RMQ_VERIFY_F16=1: released f16 + φ_cert bins) ----
    echo "  [Verify] ..."
    set +e
    ( cd "$OUTDIR" && RMQ_DATA_DIR="$OUTDIR" RMQ_VERIFY_F16=1 RMQ_THETA="$DS_THETA" \
        OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc)}" \
        ./verify > verify.log 2>&1 )
    rc=$?
    set -e
    grep -E "VERDICT" "$OUTDIR/verify.log" || true
    grep -E "^Our Scheme" "$OUTDIR/verify.log" || true
    [ $rc -ne 0 ] && echo "  WARNING: $ds verify exit=$rc"

    # ---- (2) 修正路径下的真实基准 (10^4 查询 × 5 次重复均值) ----
    echo "  [Benchmark] corrected path ..."
    ( cd "$OUTDIR" && RMQ_DATA_DIR="$OUTDIR" RMQ_THETA="$DS_THETA" ./benchmark > benchmark.log 2>&1 )
    [ -f "$OUTDIR/benchmark.csv" ] && mv -f "$OUTDIR/benchmark.csv" "$OUTDIR/benchmark_corrected.csv"
    [ -f "$OUTDIR/benchmark_corrected.csv" ] && column -s, -t "$OUTDIR/benchmark_corrected.csv" | head -8 || true

    # ---- (3) routing-only 消融 ----
    echo "  [Benchmark] routing-only ablation ..."
    ( cd "$OUTDIR" && RMQ_DATA_DIR="$OUTDIR" RMQ_ROUTING_ONLY_ABLATION=1 RMQ_THETA="$DS_THETA" \
        ./benchmark > benchmark_routing_only.log 2>&1 )
    [ -f "$OUTDIR/benchmark.csv" ] && mv -f "$OUTDIR/benchmark.csv" "$OUTDIR/benchmark_routing_only.csv"
    [ -f "$OUTDIR/benchmark_routing_only.csv" ] && grep -E "RoutingOnly|Our Scheme," "$OUTDIR/benchmark_routing_only.csv" || true
done

echo ""
echo "============================================"
echo " Rerun 完成. $(date '+%Y-%m-%d %H:%M:%S')"
echo " 结果目录: $RESULT_DIR"
echo " 检查要点:"
echo "   1. SST verify (E4 认证 bin): Our Scheme errors==0 (tie 不计入)"
echo "   2. GRF verify (PHI_CERT=1 重训): 10510/0/0"
echo "   3. GRF benchmark_corrected.csv: Regular 时间将远高于旧值 (旧值测的是跳过路径)"
echo "   4. RoutingOnly 行: 论文 4.x 节 'learned vs routing-only' 消融数据"
echo "============================================"
