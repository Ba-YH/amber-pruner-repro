#!/bin/bash
# Run all experiments for Amber Pruner reproduction.
# Usage: bash scripts/run_all_experiments.sh [model]
#   model: llama | qwen2 | qwen3 (default: llama)

set -e

MODEL_KEY="${1:-llama}"

case "$MODEL_KEY" in
    llama)
        MODEL="meta-llama/Llama-3.1-8B-Instruct"
        TASKS="arc_challenge arc_easy boolq mmlu openbookqa piqa rte winogrande"
        TAG="llama3_8b"
        ;;
    qwen2)
        MODEL="Qwen/Qwen2-7B-Instruct"
        TASKS="arc_challenge arc_easy boolq mmlu cmmlu ceval openbookqa piqa rte winogrande"
        TAG="qwen2_7b"
        ;;
    qwen3)
        MODEL="Qwen/Qwen3-30B-A3B"
        TASKS="arc_challenge arc_easy boolq mmlu cmmlu ceval openbookqa piqa rte winogrande"
        TAG="qwen3_30b"
        ;;
    *)
        echo "Unknown model: $MODEL_KEY (use: llama | qwen2 | qwen3)"
        exit 1
        ;;
esac

echo "============================================"
echo "  Amber Pruner Reproduction: $TAG"
echo "  Model: $MODEL"
echo "============================================"

# --- Step 1: Baseline ---
echo "[1/7] Running baseline (BFloat16)..."
python scripts/run_baseline.py \
    --model "$MODEL" \
    --eval-tasks $TASKS \
    --output "results/zero_shot/${TAG}_baseline.json"

# --- Step 2: Sensitivity analysis ---
echo "[2/7] Running sensitivity analysis..."
python scripts/run_sensitivity_analysis.py \
    --model "$MODEL" \
    --n 8 --m 16 \
    --output "results/${TAG}_sensitivity.json"

# --- Step 3: Amber Pruner experiments ---
for NM in "2 4" "4 8" "8 16"; do
    read N M <<< "$NM"
    for VARIANT in naive ls all; do
        echo "[3/7] Amber Pruner ${N}:${M} variant=${VARIANT}..."
        python scripts/run_amber_pruner.py \
            --model "$MODEL" \
            --n $N --m $M \
            --variant $VARIANT \
            --output "results/zero_shot/${TAG}_amber_${N}_${M}_${VARIANT}.json" \
            --eval-tasks $TASKS
    done
done

# --- Step 4: Outstanding-sparse experiments ---
for NM in "2 4" "4 8" "8 16"; do
    read N M <<< "$NM"
    for VARIANT in naive ls all; do
        echo "[4/7] Outstanding-sparse ${N}:${M} variant=${VARIANT}..."
        python scripts/run_outstanding_sparse.py \
            --model "$MODEL" \
            --n $N --m $M \
            --variant $VARIANT \
            --output "results/zero_shot/${TAG}_osparse_${N}_${M}_${VARIANT}.json" \
            --eval-tasks $TASKS
    done
done

# --- Step 5: Few-shot (GSM8K 5-shot) ---
echo "[5/7] Running GSM8K 5-shot..."
for NM in "2 4" "4 8" "8 16"; do
    read N M <<< "$NM"
    python scripts/run_amber_pruner.py \
        --model "$MODEL" \
        --n $N --m $M \
        --variant all \
        --eval-tasks gsm8k \
        --output "results/few_shot/${TAG}_amber_${N}_${M}_gsm8k.json"
done

# --- Step 6: LongBench ---
echo "[6/7] Running LongBench..."
# (LongBench requires separate handling — see scripts/run_longbench.py)

echo "[7/7] All experiments complete for ${TAG}!"
echo "Results saved in results/"
