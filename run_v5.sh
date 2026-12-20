#!/bin/bash
# v5 sensitivity & scale-ladder audits:
#   (1) 0.6B learning-rate ablation (2e-5, 1e-5) for from-base & SFT-anchored DPO
#   (2) 0.6B SC beta sweep (0.05, 0.3, 0.5) at lr=1e-4
#   (3) Qwen3-4B scale ladder (untuned baseline + DPO-SC + DPO-LC + SC lr=2e-5)
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/code"
D=../data/v3
R=../runs/v5
mkdir -p "$R"
M06=${M06:-Qwen/Qwen3-0.6B}
M4B=${M4B:-Qwen/Qwen3-4B}

run_dpo() { # name model data lr beta bs ga
  local name=$1 model=$2 data=$3 lr=$4 beta=$5 bs=$6 ga=$7
  [ -f "$R/eval_${name}.json" ] && { echo "skip $name"; return 0; }
  python3 train_dpo_v5.py --model "$model" --data "$data" --out "$R/$name" \
    --seed 0 --lr "$lr" --beta "$beta" --batch-size "$bs" --grad-accum "$ga"
  python3 run_eval.py --model "$model" --adapter "$R/$name/adapter" \
    --eval-file "$D/eval.jsonl" --out "$R/eval_${name}.json" --batch-size 16
}

# 1. 0.6B LR ablation (from-base & SFT-anchored)
run_dpo dpo_sc_lr2e5_s0          "$M06"                     "$D/train_sc.jsonl" 2e-5 0.1 2 8
run_dpo dpo_lc_lr2e5_s0          "$M06"                     "$D/train_lc.jsonl" 2e-5 0.1 2 8
run_dpo dpo_sc_fromsft_lr2e5_s0  "../runs/v4/merged_sft_sc" "$D/train_sc.jsonl" 2e-5 0.1 2 8
run_dpo dpo_lc_fromsft_lr2e5_s0  "../runs/v4/merged_sft_lc" "$D/train_lc.jsonl" 2e-5 0.1 2 8
run_dpo dpo_sc_lr1e5_s0          "$M06"                     "$D/train_sc.jsonl" 1e-5 0.1 2 8
run_dpo dpo_sc_fromsft_lr1e5_s0  "../runs/v4/merged_sft_sc" "$D/train_sc.jsonl" 1e-5 0.1 2 8

# 2. 0.6B SC beta sweep
run_dpo dpo_sc_beta0.05_s0       "$M06"                     "$D/train_sc.jsonl" 1e-4 0.05 2 8
run_dpo dpo_sc_beta0.3_s0        "$M06"                     "$D/train_sc.jsonl" 1e-4 0.3  2 8
run_dpo dpo_sc_beta0.5_s0        "$M06"                     "$D/train_sc.jsonl" 1e-4 0.5  2 8

# 3. Qwen3-4B scale ladder
if [ ! -f "$R/eval_base_4b.json" ]; then
  python3 run_eval.py --model "$M4B" --eval-file "$D/eval.jsonl" --out "$R/eval_base_4b.json" --batch-size 16
fi
run_dpo dpo_sc_4b                "$M4B"                     "$D/train_sc.jsonl" 1e-4 0.1 1 16
run_dpo dpo_lc_4b                "$M4B"                     "$D/train_lc.jsonl" 1e-4 0.1 1 16
run_dpo dpo_sc_4b_lr2e5          "$M4B"                     "$D/train_sc.jsonl" 2e-5 0.1 1 16
echo "v5 complete"
