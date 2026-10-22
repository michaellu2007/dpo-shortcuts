#!/bin/bash
# v3 full grid on the 6-task dataset (arith, extract, ordering, counting,
# secondmax, wordprob; 100 pairs/task/condition).
# GPU: pick the device with the most free VRAM at start. 4B stays VRAM-guarded.
set -e
export HF_HUB_OFFLINE=1
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$GPU
echo "using GPU $GPU"
cd "$(dirname "$0")/code"
D=../data/v3
R=../runs/v3
mkdir -p $R
M06=Qwen/Qwen3-0.6B
M17=/root/models/Qwen3-1.7B
M4B=/root/models/Qwen3-4B

t0=$(date +%s)
stamp() { echo "[$(( $(date +%s) - t0 ))s] $1"; }

dpo() { model=$1; out=$2; data=$3; seed=$4; beta=$5; bs=$6; ga=$7; shift 7
  python3 train_dpo.py --model $model --data $data --out $out --seed $seed --beta $beta \
    --batch-size $bs --grad-accum $ga "$@" > ${out}_train.log 2>&1
}
ev() { model=$1; adapter=$2; out=$3; bs=$4
  python3 run_eval.py --model $model --adapter $adapter --eval-file $D/eval.jsonl \
    --out $out --batch-size $bs > $out.log 2>&1
  python3 -c "import json;s=json.load(open('$out'))['summary'];print(f\"  -> total={s['acc_total']:.3f} by_task={s['acc_by_task']} inv={s['invalid_rate']:.2f}\")"
}

stamp "base eval (0.6B)"
python3 run_eval.py --model $M06 --eval-file $D/eval.jsonl --out $R/eval_base.json \
  --batch-size 16 > $R/log_base.txt 2>&1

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

stamp "ladder 4B (VRAM-guarded)"
for COND in sc lc; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | head -1)
  SIZE=$(du -sk $M4B 2>/dev/null | cut -f1)
  if [ "${SIZE:-0}" -lt 7000000 ]; then echo "skip 4B $COND: weights incomplete" | tee -a $R/deferred_4b.txt
  elif [ "$FREE" -lt 21000 ]; then echo "skip 4B $COND: only ${FREE} MiB free" | tee -a $R/deferred_4b.txt
  else
    dpo $M4B $R/dpo_${COND}_4b $D/train_$COND.jsonl 0 0.1 2 8
    ev $M4B $R/dpo_${COND}_4b/adapter $R/eval_dpo_${COND}_4b.json 8
  fi
done

stamp "v3 grid complete"
