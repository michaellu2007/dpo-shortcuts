#!/bin/bash
# Full experiment grid: main 0.6B lattice (3 seeds), 1.7B ladder, beta sweep,
# and 4B ladder runs gated on free VRAM. Runs on GPU 1 (12GB currently free).
set -e
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1
cd "$(dirname "$0")/code"
D=../data/full
R=../runs/full
mkdir -p $R
M06=Qwen/Qwen3-0.6B
M17=Qwen/Qwen3-1.7B
M4B=Qwen/Qwen3-4B

t0=$(date +%s)
stamp() { echo "[$(( $(date +%s) - t0 ))s] $1"; }
free_mem() { nvidia-smi --query-gpu=memory.free --format=csv,nochannel,nounits -i 0 | head -1; }

dpo() { # model out data seed beta bs ga [extra args...]
  model=$1; out=$2; data=$3; seed=$4; beta=$5; bs=$6; ga=$7; shift 7
  python3 train_dpo.py --model $model --data $data --out $out --seed $seed --beta $beta \
    --batch-size $bs --grad-accum $ga "$@" > ${out}_train.log 2>&1
}
ev() { # model adapter out bs
  python3 run_eval.py --model $1 --adapter $2 --eval-file $D/eval.jsonl \
    --out $3 --batch-size $4 > $3.log 2>&1
  python3 -c "import json;s=json.load(open('$3'))['summary'];print(f\"  -> acc={s['acc_total']:.3f} len={s['mean_gen_tokens']:.0f} inv={s['invalid_rate']:.2f}\")"
}

stamp "base eval (0.6B, new eval set)"
python3 run_eval.py --model $M06 --eval-file $D/eval.jsonl --out $R/eval_base.json \
  --batch-size 32 > $R/log_base.txt 2>&1

for COND in sc lc; do
  for SEED in 0 1 2; do
    stamp "DPO-$COND s$SEED"
    dpo $M06 $R/dpo_${COND}_s${SEED} $D/train_$COND.jsonl $SEED 0.1 8 2
    ev $M06 $R/dpo_${COND}_s${SEED}/adapter $R/eval_dpo_${COND}_s${SEED}.json 32
    stamp "SFT-$COND s$SEED"
    python3 train_sft.py --data $D/sft_$COND.jsonl --out $R/sft_${COND}_s${SEED} \
      --seed $SEED --epochs 6 --batch-size 8 --grad-accum 2 > $R/sft_${COND}_s${SEED}_train.log 2>&1
    ev $M06 $R/sft_${COND}_s${SEED}/adapter $R/eval_sft_${COND}_s${SEED}.json 32
    stamp "DPO-$COND flip s$SEED"
    dpo $M06 $R/dpo_${COND}_flip_s${SEED} $D/train_$COND.jsonl $SEED 0.1 8 2 --flip-frac 0.1
    ev $M06 $R/dpo_${COND}_flip_s${SEED}/adapter $R/eval_dpo_${COND}_flip_s${SEED}.json 32
  done
done

stamp "ladder 1.7B SC/LC (seed 0)"
for COND in sc lc; do
  dpo $M17 $R/dpo_${COND}_17b $D/train_$COND.jsonl 0 0.1 4 4
  ev $M17 $R/dpo_${COND}_17b/adapter $R/eval_dpo_${COND}_17b.json 16
done

stamp "beta sweep on DPO-LC (seed 0)"
for BETA in 0.05 0.3; do
  dpo $M06 $R/dpo_lc_beta${BETA} $D/train_lc.jsonl 0 $BETA 8 2
  ev $M06 $R/dpo_lc_beta${BETA}/adapter $R/eval_dpo_lc_beta${BETA}.json 32
done

stamp "ladder 4B (VRAM-guarded)"
for COND in sc lc; do
  FREE=$(free_mem)
  if [ "$FREE" -ge 21000 ]; then
    dpo $M4B $R/dpo_${COND}_4b $D/train_$COND.jsonl 0 0.1 2 8
    ev $M4B $R/dpo_${COND}_4b/adapter $R/eval_dpo_${COND}_4b.json 8
  else
    echo "skip 4B $COND: only ${FREE} MiB free (need >= 21000)" | tee -a $R/deferred_4b.txt
  fi
done

stamp "full grid complete"
