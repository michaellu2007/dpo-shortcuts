#!/bin/bash
# v3 full grid — shared-machine hardened version:
#   * picks the freest GPU before EVERY python invocation
#   * retries with cooldown on OOM / transient failures
#   * idempotent: skips any stage whose eval json already exists
set -e
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/code"
D=../data/v3
R=../runs/v3
mkdir -p $R
M06=${M06:-Qwen/Qwen3-0.6B}
M17=${M17:-Qwen/Qwen3-1.7B}
M4B=${M4B:-Qwen/Qwen3-4B}

t0=$(date +%s)
stamp() { echo "[$(( $(date +%s) - t0 ))s] $1"; }

pick_gpu() { # min_free_mib -> best gpu index or -1
  local min=${1:-3000} best=-1 idx free
  local best_free=$min
  while IFS=, read -r idx free; do
    idx=$(echo $idx | tr -d ' '); free=$(echo $free | tr -d ' ')
    if [ "$free" -ge "$min" ] && [ "$free" -gt "$best_free" ]; then best=$idx; best_free=$free; fi
  done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
  echo "$best"
}

retry() { # min_free_mib logfile cmd...
  local min=$1 logf=$2; shift 2
  local attempt
  for attempt in $(seq 1 150); do
    local g; g=$(pick_gpu "$min")
    if [ "$g" = "-1" ]; then
      echo "  [attempt $attempt] no GPU with >=${min}MiB free; cooling 240s" | tee -a "$logf"
      sleep 240; continue
    fi
    if CUDA_VISIBLE_DEVICES=$g "$@" > "$logf" 2>&1; then
      echo "  ok (GPU $g, attempt $attempt)"; return 0
    fi
    echo "  [attempt $attempt] failed on GPU $g; cooling 240s" | tee -a "$logf"
    tail -2 "$logf" | head -1; sleep 240
  done
  echo "  GIVING UP after 150 attempts" | tee -a "$logf"; return 1
}

dpo_stage() { # name model data seed beta bs ga [extra...]
  local name=$1 model=$2 data=$3 seed=$4 beta=$5 bs=$6 ga=$7; shift 7
  [ -f "$R/eval_$name.json" ] && { stamp "skip $name (done)"; return 0; }
  stamp "train $name"
  retry 2800 "$R/${name}_train.log" \
    python3 train_dpo.py --model "$model" --data "$data" --out "$R/$name" \
      --seed "$seed" --beta "$beta" --batch-size "$bs" --grad-accum "$ga" "$@"
  stamp "eval $name"
  retry 2200 "$R/eval_$name.json.log" \
    python3 run_eval.py --model "$model" --adapter "$R/$name/adapter" \
      --eval-file "$D/eval.jsonl" --out "$R/eval_$name.json" --batch-size 32
  python3 -c "import json;s=json.load(open('$R/eval_$name.json'))['summary'];print(f\"  -> total={s['acc_total']:.3f} inv={s['invalid_rate']:.2f}\")"
}

sft_stage() { # name data seed
  local name=$1 data=$2 seed=$3
  [ -f "$R/eval_$name.json" ] && { stamp "skip $name (done)"; return 0; }
  stamp "train $name"
  retry 2800 "$R/${name}_train.log" \
    python3 train_sft.py --data "$data" --out "$R/$name" \
      --seed "$seed" --epochs 6 --batch-size 2 --grad-accum 8
  stamp "eval $name"
  retry 2200 "$R/eval_$name.json.log" \
    python3 run_eval.py --model "$M06" --adapter "$R/$name/adapter" \
      --eval-file "$D/eval.jsonl" --out "$R/eval_$name.json" --batch-size 32
  python3 -c "import json;s=json.load(open('$R/eval_$name.json'))['summary'];print(f\"  -> total={s['acc_total']:.3f} inv={s['invalid_rate']:.2f}\")"
}

if [ ! -f "$R/eval_base.json" ]; then
  stamp "base eval"
  retry 2200 "$R/log_base.txt" \
    python3 run_eval.py --model "$M06" --eval-file "$D/eval.jsonl" \
      --out "$R/eval_base.json" --batch-size 16
fi

for COND in sc lc; do
  for SEED in 0 1 2; do
    dpo_stage "dpo_${COND}_s${SEED}" "$M06" "$D/train_$COND.jsonl" "$SEED" 0.1 2 8
    sft_stage "sft_${COND}_s${SEED}" "$D/sft_$COND.jsonl" "$SEED"
    dpo_stage "dpo_${COND}_flip_s${SEED}" "$M06" "$D/train_$COND.jsonl" "$SEED" 0.1 2 8 --flip-frac 0.1
  done
done

for COND in sc lc; do
  dpo_stage "dpo_${COND}_17b" "$M17" "$D/train_$COND.jsonl" 0 0.1 2 8
done

stamp "ladder 4B (VRAM-guarded)"
for COND in sc lc; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | head -1)
  SIZE=$(du -sk "$M4B" 2>/dev/null | cut -f1)
  if [ "${SIZE:-0}" -lt 7000000 ]; then echo "skip 4B $COND: weights incomplete" | tee -a "$R/deferred_4b.txt"
  elif [ "$FREE" -lt 21000 ]; then echo "skip 4B $COND: only ${FREE} MiB free" | tee -a "$R/deferred_4b.txt"
  else
    dpo_stage "dpo_${COND}_4b" "$M4B" "$D/train_$COND.jsonl" 0 0.1 2 8
  fi
done

stamp "v3 grid complete"
