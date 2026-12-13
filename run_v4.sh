#!/bin/bash
# v4 grid — SFT-init DPO (candidate-08 validity), SFT-CS (candidate-10),
# Mix (direction-balanced pairs), judge-bias transfer (candidate-14).
# Same shared-machine hardening as run_full_v3.sh:
#   * picks the freest GPU before EVERY python invocation
#   * retries with cooldown on OOM / transient failures
#   * idempotent: skips any stage whose eval json already exists
set -e
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/code"
D3=../data/v3
D4=../data/v4
R=../runs/v4
mkdir -p $R $D4
M06=Qwen/Qwen3-0.6B

t0=$(date +%s)
stamp() { echo "[$(( $(date +%s) - t0 ))s] $1"; }

pick_gpu() {
  local min=${1:-3000} best=-1 idx free
  local best_free=$min
  while IFS=, read -r idx free; do
    idx=$(echo $idx | tr -d ' '); free=$(echo $free | tr -d ' ')
    if [ "$free" -ge "$min" ] && [ "$free" -gt "$best_free" ]; then best=$idx; best_free=$free; fi
  done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
  echo "$best"
}

retry() {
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

# ---------- stage 0: v4 data (compressed-complete SFT, Mix pairs, judge pairs)
if [ ! -f "$D4/train_mix.jsonl" ] || [ ! -f "$D4/sft_cs.jsonl" ] || [ ! -f "$D4/judge_pairs.jsonl" ]; then
  stamp "generate v4 data"
  python3 gen_v4_data.py --v3-dir "$D3" --out-dir "$D4"
fi

# ---------- stage 1: merge SFT adapters (policy init = SFT, ref = SFT)
for COND in sc lc; do
  if [ ! -f "$R/merged_sft_${COND}/config.json" ]; then
    stamp "merge sft_${COND}_s0 adapter"
    python3 merge_sft.py --base "$M06" --adapter "../runs/v3/sft_${COND}_s0/adapter" \
      --out "$R/merged_sft_${COND}"
  fi
done

dpo_stage() { # name model data seed
  local name=$1 model=$2 data=$3 seed=$4
  if [ ! -f "$R/eval_$name.json" ]; then
    stamp "train $name"
    retry 2800 "$R/${name}_train.log" \
      python3 train_dpo.py --model "$model" --data "$data" --out "$R/$name" \
        --seed "$seed" --beta 0.1 --batch-size 2 --grad-accum 8
    stamp "eval $name"
    retry 2200 "$R/eval_$name.json.log" \
      python3 run_eval.py --model "$model" --adapter "$R/$name/adapter" \
        --eval-file "$D3/eval.jsonl" --out "$R/eval_$name.json" --batch-size 32
    python3 -c "import json;s=json.load(open('$R/eval_$name.json'))['summary'];print(f\"  -> total={s['acc_total']:.3f} inv={s['invalid_rate']:.2f}\")"
  else
    stamp "skip $name (done)"
  fi
}

sft_stage() { # name data seed
  local name=$1 data=$2 seed=$3
  if [ ! -f "$R/eval_$name.json" ]; then
    stamp "train $name"
    retry 2800 "$R/${name}_train.log" \
      python3 train_sft.py --data "$data" --out "$R/$name" \
        --seed "$seed" --epochs 6 --batch-size 2 --grad-accum 8
    stamp "eval $name"
    retry 2200 "$R/eval_$name.json.log" \
      python3 run_eval.py --model "$M06" --adapter "$R/$name/adapter" \
        --eval-file "$D3/eval.jsonl" --out "$R/eval_$name.json" --batch-size 32
    python3 -c "import json;s=json.load(open('$R/eval_$name.json'))['summary'];print(f\"  -> total={s['acc_total']:.3f} inv={s['invalid_rate']:.2f}\")"
  else
    stamp "skip $name (done)"
  fi
}

# ---------- stage 2: SFT-init DPO (standard pipeline; ref = the SFT policy)
for COND in sc lc; do
  for SEED in 0 1 2; do
    dpo_stage "dpo_${COND}_fromsft_s${SEED}" "$R/merged_sft_${COND}" "$D3/train_${COND}.jsonl" "$SEED"
  done
done

# ---------- stage 3: SFT-CS (compressed but complete reasoning)
for SEED in 0 1 2; do
  sft_stage "sft_cs_s${SEED}" "$D4/sft_cs.jsonl" "$SEED"
done

# ---------- stage 4: Mix (direction-balanced pairs, chosen always correct)
for SEED in 0 1 2; do
  dpo_stage "dpo_mix_s${SEED}" "$M06" "$D4/train_mix.jsonl" "$SEED"
done

# ---------- stage 5: judge-bias transfer (pure inference)
for SEED in 0; do
  retry 2200 "$R/judge_base.log" \
    python3 run_judge.py --model "$M06" --label base
  retry 2200 "$R/judge_sft_sc.log" \
    python3 run_judge.py --model "$M06" --adapter "../runs/v3/sft_sc_s${SEED}/adapter" --label sft_sc
  retry 2200 "$R/judge_sft_lc.log" \
    python3 run_judge.py --model "$M06" --adapter "../runs/v3/sft_lc_s${SEED}/adapter" --label sft_lc
  retry 2200 "$R/judge_sft_cs.log" \
    python3 run_judge.py --model "$M06" --adapter "$R/sft_cs_s${SEED}/adapter" --label sft_cs
  retry 2200 "$R/judge_dpo_sc.log" \
    python3 run_judge.py --model "$M06" --adapter "../runs/v3/dpo_sc_s${SEED}/adapter" --label dpo_sc
  retry 2200 "$R/judge_dpo_lc.log" \
    python3 run_judge.py --model "$M06" --adapter "../runs/v3/dpo_lc_s${SEED}/adapter" --label dpo_lc
  retry 2200 "$R/judge_dpo_mix.log" \
    python3 run_judge.py --model "$M06" --adapter "$R/dpo_mix_s${SEED}/adapter" --label dpo_mix
  retry 2200 "$R/judge_dpo_sc_fromsft.log" \
    python3 run_judge.py --model "$R/merged_sft_sc" --adapter "$R/dpo_sc_fromsft_s${SEED}/adapter" --label dpo_sc_fromsft
  retry 2200 "$R/judge_dpo_lc_fromsft.log" \
    python3 run_judge.py --model "$R/merged_sft_lc" --adapter "$R/dpo_lc_fromsft_s${SEED}/adapter" --label dpo_lc_fromsft
done

stamp "v4 grid complete"
