#!/usr/bin/env bash
# =============================================================================
# Experiment 1: HKVD Token Similarity Across Attention Layers
# =============================================================================
# Usage:
#   bash CacheBlendSSM/run_exp1.sh [smoke|pilot|report]
#
# Runs the experiment on both Zamba2 (Hybrid) and Qwen2.5-3B (Pure Transformer).
# Results are saved to CacheBlendSSM/runs/exp1_<phase>/
#
# Environment:
#   - conda env: HiddenKV
#   - GPU: cuda (auto-detected)
#   - HF_ENDPOINT: https://hf-mirror.com
#
# Phases:
#   smoke  : 20 samples,  4 chunks,  64  tokens/chunk  (fast sanity check)
#   pilot  : 100 samples, 6 chunks,  128 tokens/chunk  (hyperparameter tuning)
#   report : 500 samples, 6 chunks,  128 tokens/chunk  (final results)
# =============================================================================

set -euo pipefail

cd "$(dirname "$0")/.."

# --- Configuration ---
PHASE="${1:-smoke}"
DEVICE="cuda"
SEED=2026

# Phase-dependent parameters
case "$PHASE" in
    smoke)
        NUM_SAMPLES=20
        NUM_CHUNKS=4
        MAX_TOKENS=64
        ;;
    pilot)
        NUM_SAMPLES=100
        NUM_CHUNKS=6
        MAX_TOKENS=128
        ;;
    report)
        NUM_SAMPLES=500
        NUM_CHUNKS=6
        MAX_TOKENS=128
        ;;
    *)
        echo "Usage: $0 [smoke|pilot|report]"
        exit 1
        ;;
esac

export HF_ENDPOINT="https://hf-mirror.com"
OUTPUT_DIR="CacheBlendSSM/runs/exp1_${PHASE}"

mkdir -p "$OUTPUT_DIR"

echo "========================================================================"
echo "  Experiment 1: HKVD Layer Similarity"
echo "  Phase: $PHASE"
echo "  Samples: $NUM_SAMPLES | Chunks: $NUM_CHUNKS | Max tokens/chunk: $MAX_TOKENS"
echo "  Output: $OUTPUT_DIR"
echo "========================================================================"
echo ""

# --- Zamba2 (Hybrid) ---
echo "[1/2] Running Zamba2-1.2B ..."
conda run -n HiddenKV python CacheBlendSSM/src/experiment1_hkvd_similarity.py \
    --model-id "Zyphra/Zamba2-1.2B-instruct" \
    --model-name "zamba2" \
    --device "$DEVICE" \
    --dtype "bfloat16" \
    --seed "$SEED" \
    --num-samples "$NUM_SAMPLES" \
    --num-chunks "$NUM_CHUNKS" \
    --max-tokens-per-chunk "$MAX_TOKENS" \
    --musique-ratio 0.5 \
    --ratios "0.05,0.10,0.15,0.20" \
    --k-values "5,10,20,50" \
    --output-dir "$OUTPUT_DIR" \
    2>&1 | tee "$OUTPUT_DIR/zamba2.log"

echo ""
echo "[1/2] Zamba2 done. Results: $OUTPUT_DIR/zamba2/"
echo ""

# --- Qwen2.5-3B (Pure Transformer) ---
echo "[2/2] Running Qwen2.5-3B ..."
conda run -n HiddenKV python CacheBlendSSM/src/experiment1_hkvd_similarity.py \
    --model-id "Qwen/Qwen2.5-3B-Instruct" \
    --model-name "qwen" \
    --device "$DEVICE" \
    --dtype "bfloat16" \
    --seed "$SEED" \
    --num-samples "$NUM_SAMPLES" \
    --num-chunks "$NUM_CHUNKS" \
    --max-tokens-per-chunk "$MAX_TOKENS" \
    --musique-ratio 0.5 \
    --ratios "0.05,0.10,0.15,0.20" \
    --k-values "5,10,20,50" \
    --output-dir "$OUTPUT_DIR" \
    2>&1 | tee "$OUTPUT_DIR/qwen.log"

echo ""
echo "[2/2] Qwen done. Results: $OUTPUT_DIR/qwen/"
echo ""

# --- Summary ---
echo "========================================================================"
echo "  Experiment 1 Complete"
echo "  Results:"
echo "    Zamba2:  $OUTPUT_DIR/zamba2/exp1_results.json"
echo "    Qwen:    $OUTPUT_DIR/qwen/exp1_results.json"
echo "  Logs:"
echo "    Zamba2:  $OUTPUT_DIR/zamba2.log"
echo "    Qwen:    $OUTPUT_DIR/qwen.log"
echo "========================================================================"

# Quick sanity check
for model in zamba2 qwen; do
    json_file="$OUTPUT_DIR/$model/exp1_results.json"
    if [ -f "$json_file" ]; then
        processed=$(python -c "import json; d=json.load(open('$json_file')); print(d['num_samples_processed'])")
        echo "  [$model] Processed $processed / $NUM_SAMPLES samples"
    else
        echo "  [$model] WARNING: result file not found!"
    fi
done
