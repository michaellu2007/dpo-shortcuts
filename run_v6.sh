#!/usr/bin/env bash
# Portable v6 orchestrator (P0 + P1): GSM8K real-benchmark validation,
# modern alignment baselines (LN-DPO & DPO+NLL), fair 3-epoch SFT control,
# 3-seed low-LR (2e-5) core grid, 1.7B 2e-5, 4B SFT-SC + seed-1 + baselines,
# clean-template ablation, and dual-protocol Judge v6 audit.
#
# Usage:
#   V6_OUT=./runs/v6 PROJ_DATA=./data/v3 PROJ_V4=./data/v4 \
#   M06=Qwen/Qwen3-0.6B M17=Qwen/Qwen3-1.7B M4B=Qwen/Qwen3-4B bash run_v6.sh
set -euo pipefail

PY="${PY:-python3}"
CODE="${CODE:-$(cd "$(dirname "$0")" && pwd)/code}"
V6_OUT="${V6_OUT:-./runs/v6}"
V6_DATA="${V6_DATA:-./data/v6}"
PROJ_DATA="${PROJ_DATA:-./data/v3}"
PROJ_V4="${PROJ_V4:-./data/v4}"
M06="${M06:-Qwen/Qwen3-0.6B}"
M17="${M17:-Qwen/Qwen3-1.7B}"
M4B="${M4B:-Qwen/Qwen3-4B}"

mkdir -p "$V6_OUT" "$V6_DATA/gsm8k" "$V6_DATA/clean"

# Data preparation (CPU)
"$PY" "$CODE/gsm8k_exp.py" prepare --out-dir "$V6_DATA/gsm8k" --n-train 500 --n-eval 200 --seed 17
"$PY" "$CODE/gen_clean_data.py" --v3-dir "$PROJ_DATA" --out-dir "$V6_DATA/clean"

# Helper: run one DPO training + eval if not done
dpo_job() {
  local name="$1" model="$2" data="$3" lr="$4" beta="$5" loss="$6" bs="$7" ga="$8" seed="$9" maxl="${10:-512}"
  if [ ! -f "$V6_OUT/eval_${name}.json" ]; then
    "$PY" "$CODE/train_dpo_v5.py" --model "$model" --data "$data" --out "$V6_OUT/$name" \
      --lr "$lr" --beta "$beta" --loss-type "$loss" --batch-size "$bs" --grad-accum "$ga" \
      --seed "$seed" --epochs 3 --max-length "$maxl"
    "$PY" "$CODE/run_eval.py" --model "$model" --adapter "$V6_OUT/$name/adapter" \
      --eval-file "$PROJ_DATA/eval.jsonl" --out "$V6_OUT/eval_${name}.json" --batch-size 32
  fi
}

# 0.6B low-LR 3-seed completion + algorithm baselines
for s in 1 2; do
  dpo_job "dpo_sc_lr2e5_s${s}" "$M06" "$PROJ_DATA/train_sc.jsonl" 2e-5 0.1 sigmoid 2 8 "$s"
  dpo_job "dpo_lc_lr2e5_s${s}" "$M06" "$PROJ_DATA/train_lc.jsonl" 2e-5 0.1 sigmoid 2 8 "$s"
done
for s in 0 1 2; do
  dpo_job "dpo_mix_lr2e5_s${s}" "$M06" "$PROJ_V4/train_mix.jsonl" 2e-5 0.1 sigmoid 2 8 "$s"
  dpo_job "ln_dpo_sc_lr2e5_s${s}" "$M06" "$PROJ_DATA/train_sc.jsonl" 2e-5 2.0 sigmoid_norm 2 8 "$s"
  dpo_job "dpo_nll_sc_lr2e5_s${s}" "$M06" "$PROJ_DATA/train_sc.jsonl" 2e-5 0.1 dpo_nll 2 8 "$s"
done
dpo_job "ln_dpo_lc_lr2e5_s0" "$M06" "$PROJ_DATA/train_lc.jsonl" 2e-5 2.0 sigmoid_norm 2 8 0
dpo_job "dpo_nll_lc_lr2e5_s0" "$M06" "$PROJ_DATA/train_lc.jsonl" 2e-5 0.1 dpo_nll 2 8 0
dpo_job "dpo_nll_sc_lr1e4_s0" "$M06" "$PROJ_DATA/train_sc.jsonl" 1e-4 0.1 dpo_nll 2 8 0

# Clean-template sensitivity ablation
dpo_job "dpo_sc_clean_lr2e5" "$M06" "$V6_DATA/clean/train_sc_clean.jsonl" 2e-5 0.1 sigmoid 2 8 0
dpo_job "dpo_lc_clean_lr2e5" "$M06" "$V6_DATA/clean/train_lc_clean.jsonl" 2e-5 0.1 sigmoid 2 8 0

# Fair 3-epoch SFT control
for s in 0 1 2; do
  for cond in sc lc; do
    name="sft_${cond}_3ep_s${s}"
    if [ ! -f "$V6_OUT/eval_${name}.json" ]; then
      "$PY" "$CODE/train_sft.py" --model "$M06" --data "$PROJ_DATA/sft_${cond}.jsonl" \
        --out "$V6_OUT/$name" --epochs 3 --lr 1e-4 --batch-size 8 --grad-accum 2 --seed "$s"
      "$PY" "$CODE/run_eval.py" --model "$M06" --adapter "$V6_OUT/$name/adapter" \
        --eval-file "$PROJ_DATA/eval.jsonl" --out "$V6_OUT/eval_${name}.json" --batch-size 32
    fi
  done
done

# 1.7B low-LR control
dpo_job "dpo_sc_17b_lr2e5" "$M17" "$PROJ_DATA/train_sc.jsonl" 2e-5 0.1 sigmoid 2 8 0
dpo_job "dpo_lc_17b_lr2e5" "$M17" "$PROJ_DATA/train_lc.jsonl" 2e-5 0.1 sigmoid 2 8 0

# 4B SFT-SC, seed-1, and algorithm baselines
if [ ! -f "$V6_OUT/eval_sft_sc_4b.json" ]; then
  "$PY" "$CODE/train_sft.py" --model "$M4B" --data "$PROJ_DATA/sft_sc.jsonl" \
    --out "$V6_OUT/sft_sc_4b" --epochs 3 --lr 1e-4 --batch-size 1 --grad-accum 16 --seed 0 --grad-checkpointing
  "$PY" "$CODE/run_eval.py" --model "$M4B" --adapter "$V6_OUT/sft_sc_4b/adapter" \
    --eval-file "$PROJ_DATA/eval.jsonl" --out "$V6_OUT/eval_sft_sc_4b.json" --batch-size 16
fi
dpo_job "dpo_sc_4b_lr2e5_s1" "$M4B" "$PROJ_DATA/train_sc.jsonl" 2e-5 0.1 sigmoid 1 16 1
dpo_job "ln_dpo_sc_4b_lr2e5" "$M4B" "$PROJ_DATA/train_sc.jsonl" 2e-5 2.0 sigmoid_norm 1 16 0
dpo_job "dpo_nll_sc_4b_lr2e5" "$M4B" "$PROJ_DATA/train_sc.jsonl" 2e-5 0.1 dpo_nll 1 16 0

# GSM8K in-domain + transfer
for cond in sc lc; do
  name="gsm8k_dpo_${cond}_06b"
  "$PY" "$CODE/train_dpo_v5.py" --model "$M06" --data "$V6_DATA/gsm8k/gsm8k_train_${cond}.jsonl" \
    --out "$V6_OUT/$name" --lr 2e-5 --beta 0.1 --batch-size 2 --grad-accum 8 --seed 0 --epochs 3 --max-length 768
  "$PY" "$CODE/gsm8k_exp.py" eval --model "$M06" --adapter "$V6_OUT/$name/adapter" \
    --eval-file "$V6_DATA/gsm8k/gsm8k_eval.jsonl" --out "$V6_OUT/gsm8k_eval_${cond}_06b.json" --batch-size 32
done
for cond in sc lc; do
  name="gsm8k_dpo_${cond}_4b"
  "$PY" "$CODE/train_dpo_v5.py" --model "$M4B" --data "$V6_DATA/gsm8k/gsm8k_train_${cond}.jsonl" \
    --out "$V6_OUT/$name" --lr 2e-5 --beta 0.1 --batch-size 1 --grad-accum 16 --seed 0 --epochs 3 --max-length 768
  "$PY" "$CODE/gsm8k_exp.py" eval --model "$M4B" --adapter "$V6_OUT/$name/adapter" \
    --eval-file "$V6_DATA/gsm8k/gsm8k_eval.jsonl" --out "$V6_OUT/gsm8k_eval_indomain_dpo_${cond}_4b.json" --batch-size 16
done

# Optional cross-family Llama-3.2-3B-Instruct replication
if [ -n "${LLAMA3B:-}" ]; then
  "$PY" "$CODE/train_sft.py" --model "$LLAMA3B" --data "$PROJ_DATA/sft_sc.jsonl" \
    --out "$V6_OUT/sft_sc_llama3b" --epochs 3 --lr 1e-4 --batch-size 1 --grad-accum 16 --seed 0 --grad-checkpointing
  dpo_job "dpo_sc_llama3b_lr1e4" "$LLAMA3B" "$PROJ_DATA/train_sc.jsonl" 1e-4 0.1 sigmoid 1 16 0
  dpo_job "dpo_sc_llama3b_lr2e5" "$LLAMA3B" "$PROJ_DATA/train_sc.jsonl" 2e-5 0.1 sigmoid 1 16 0
  dpo_job "dpo_lc_llama3b_lr2e5" "$LLAMA3B" "$PROJ_DATA/train_lc.jsonl" 2e-5 0.1 sigmoid 1 16 0
  dpo_job "ln_dpo_sc_llama3b_lr2e5" "$LLAMA3B" "$PROJ_DATA/train_sc.jsonl" 2e-5 2.0 sigmoid_norm 1 16 0
  dpo_job "dpo_nll_sc_llama3b_lr2e5" "$LLAMA3B" "$PROJ_DATA/train_sc.jsonl" 2e-5 0.1 dpo_nll 1 16 0
fi
