#!/bin/bash
# Resume: the stages after the main grid (which completed and is saved).
# Skips any stage whose eval json already exists.
set -e
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1
cd "$(dirname "$0")/code"
D=../data/full
R=../runs/full
M06=${M06:-Qwen/Qwen3-0.6B}
M17=${M17:-Qwen/Qwen3-1.7B}
M4B=${M4B:-Qwen/Qwen3-4B}

t0=$(date +%s)
stamp() { echo "[$(( $(date +%s) - t0 ))s] $1"; }

dpo() { model=$1; out=$2; data=$3; seed=$4; beta=$5; bs=$6; ga=$7; shift 7
  python3 train_dpo.py --model $model --data $data --out $out --seed $seed --beta $beta \
    --batch-size $bs --grad-accum $ga "$@" > ${out}_train.log 2>&1
}
ev() { model=$1; adapter=$2; out=$3; bs=$4
  python3 run_eval.py --model $model --adapter $adapter --eval-file $D/eval.jsonl \
    --out $out --batch-size $bs > $out.log 2>&1
  python3 -c "import json;s=json.load(open('$out'))['summary'];print(f\"  -> acc={s['acc_total']:.3f} len={s['mean_gen_tokens']:.0f} inv={s['invalid_rate']:.2f}\")"
}

stamp "ladder 1.7B SC/LC (seed 0)"
for COND in sc lc; do
  if [ -f $R/eval_dpo_${COND}_17b.json ]; then stamp "skip 17b $COND (done)"; continue; fi
  dpo $M17 $R/dpo_${COND}_17b $D/train_$COND.jsonl 0 0.1 4 4
  ev $M17 $R/dpo_${COND}_17b/adapter $R/eval_dpo_${COND}_17b.json 16
done

stamp "beta sweep on DPO-LC (seed 0)"
for BETA in 0.05 0.3; do
  if [ -f $R/eval_dpo_lc_beta${BETA}.json ]; then stamp "skip beta $BETA (done)"; continue; fi
  dpo $M06 $R/dpo_lc_beta${BETA} $D/train_lc.jsonl 0 $BETA 8 2
  ev $M06 $R/dpo_lc_beta${BETA}/adapter $R/eval_dpo_lc_beta${BETA}.json 32
done

stamp "ladder 4B (weights + VRAM guarded)"
for COND in sc lc; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | head -1)
  SIZE=$(du -sk $M4B 2>/dev/null | cut -f1)
  if [ "${SIZE:-0}" -lt 7000000 ]; then echo "skip 4B $COND: weights incomplete ($SIZE bytes)" | tee -a $R/deferred_4b.txt
  elif [ "$FREE" -lt 21000 ]; then echo "skip 4B $COND: only ${FREE} MiB free" | tee -a $R/deferred_4b.txt
  else
    dpo $M4B $R/dpo_${COND}_4b $D/train_$COND.jsonl 0 0.1 2 8
    ev $M4B $R/dpo_${COND}_4b/adapter $R/eval_dpo_${COND}_4b.json 8
  fi
done

stamp "resume complete"
