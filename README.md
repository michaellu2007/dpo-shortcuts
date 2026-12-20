# dpo-shortcuts — What Does Preference Tuning Delete?

**CS40008.01 Natural Language Processing and Large Language Models (Fall 2026) · Individual Project (Candidate #8 + #10 + #14)**

- **Final Report (ACL 6-page format + appendices):** [report/report.pdf](report/report.pdf) ([source](report/report.tex))
- **Full Experiment Record (v1–v4 runs, seeds, configs, compute):** [experiment-record.md](experiment-record.md)
- **Earlier Checkpoints:** [proposal.md](proposal.md) (Oct 21) · [progress-update.md](progress-update.md) (Nov 23) · [experiment-plan.md](experiment-plan.md) (v1–v3 log)

---

## Core Question & Key Findings

Pairwise preference data bundles **correctness** with surface cues such as **length / narrated reasoning**. Prior work asks how to stop DPO from *learning* verbosity; we ask what preference tuning **deletes** when the punished feature is load-bearing. Using six program-generated, machine-checkable tasks with mirror constructions (**SC**: short-correct vs. long-wrong; **LC**: long-correct vs. short-wrong; chosen is always correct), we find:

| Family (Qwen3, post-audit rescored) | Acc (3-seed mean ± sd) | No-ans. | Mean Tok. | WordProb | 2nd-max | Extract |
|---|---:|---:|---:|---:|---:|---:|
| untuned 0.6B | 0.453 | 0.00 | 44 | 0.67 | 0.38 | 0.25 |
| SFT-SC (answers only) | 0.748 ± 0.005 | 0.00 | 11 | **0.01** | **0.81** | 1.00 |
| SFT-LC (full traces) | **0.974 ± 0.001** | 0.00 | 74 | 0.89 | 0.96 | 1.00 |
| SFT-CS (compressed, complete) | **0.968 ± 0.007** | 0.00 | 48 | **0.88** | 0.95 | 1.00 |
| DPO-SC (0.6B) | **0.083 ± 0.050** | 0.10* | 12 | 0.00 | 0.00 | 0.31 |
| DPO-LC (0.6B) | 0.462 ± 0.061 | 0.29 | 104 | 0.83 | 0.37 | 0.10 |
| DPO-Mix (direction-balanced) | **0.633 ± 0.011** | 0.22 | 68 | 0.64 | 0.70 | 0.00 |
| SFT-anchored DPO-SC | 0.186 ± 0.026 | 0.08 | 9 | 0.00 | 0.19 | 0.00 |
| SFT-anchored DPO-LC | 0.369 ± 0.072 | 0.27 | 86 | 0.27 | 0.03 | 0.11 |
| untuned 1.7B | **0.906** | 0.01 | 73 | 0.93 | 0.70 | 1.00 |
| DPO-SC 1.7B | 0.500 | 0.13 | 83 | 0.87 | 0.08 | 0.27 |
| DPO-LC 1.7B | 0.800 | 0.05 | 78 | 0.80 | 0.93 | 0.85 |

*\*Under the scorer's stricter `invalid` flag (which also flags unparseable integer payloads such as echoed `Answer: <integer>`), DPO-SC 0.6B reaches 51% invalid (67% template echoes).*

1. **Working-memory boundary vs. DPO non-selectivity**: Answer-only `SFT-SC` erases spontaneous drafting cleanly and collapses *only* WordProb (`0.67 → 0.01`) while improving 2nd-max (`0.38 → 0.81`, despite 80% base drafting). `DPO-SC` on identical pairs poisons 5/6 tasks (`0.083`).
2. **Textbook SFT anchoring & 1.7B scaling do not rescue DPO**: SFT-anchored DPO still loses 56–61 points from its SFT anchor (`0.748 → 0.186`, `0.974 → 0.369`). Adding the untuned 1.7B control (`0.906`) shows both 1.7B DPO polarities still land below baseline (`0.500`, `0.800`).
3. **Constructive fixes**: Compressed-complete supervision (`SFT-CS`) matches `SFT-LC` (`0.968`) at 36% fewer unique supervision tokens and internalizes WordProb (`0.88` acc at `7%` drafting); direction-balanced `DPO-Mix` recovers `0.083 → 0.633` (though Extract stays `0.00`).
4. **Judge trap & verifier audit**: Untuned 0.6B already picks longer *wrong* answers 78% of the time; long-preference training produces 81–100% unparseable judge verdicts. Fixing a greedy-regex parser bug moved DPO-SC 1.7B from `0.367 → 0.500` (48/50 corrected items were WordProb template echoes).

---

## Reproduction

```bash
pip install torch transformers trl peft datasets accelerate matplotlib numpy
export HF_ENDPOINT=https://hf-mirror.com   # optional mirror if huggingface.co is unreachable

# 1. Generate v3 six-task dataset (600 pairs/condition, 360 held-out eval, zero overlap)
python code/gen_data.py --n-per-condition 600 --n-eval 360 --seed 17 --out-dir data/v3

# 2. Run v3 main grid (base, 0.6B DPO/SFT/flip x 3 seeds, 1.7B ladder)
bash run_full_v3.sh
# Also evaluate untuned 1.7B control:
python code/run_eval.py --model Qwen/Qwen3-1.7B --eval-file data/v3/eval.jsonl --out runs/v3/eval_base_17b.json

# 3. Run v4 intervention arms (SFT-anchored DPO, SFT-CS, DPO-Mix, pairwise judge audit)
bash run_v4.sh

# 4. Rescore, run mediation & bootstrap analysis, regenerate report tables/macros, and build PDF
bash finalize.sh
```

> **Hardware**: Single NVIDIA RTX 4090 (24 GB VRAM); 0.6B LoRA r=16 peaks at 3.4 GB VRAM (~2–4 min/run). Total compute across v1–v4 ≈ 3.5 GPU-hours.

---

## Repository Structure

```text
code/
  common.py               Six task generators, wrong-answer templates, fixed Answer: parser
  chat.py                 Qwen3 chat template (enable_thinking=False) + exact-match scorer
  gen_data.py             v3 training pairs (SC/LC), SFT chosen sets, and held-out eval split
  gen_v4_data.py          v4 data: SFT-CS compressed traces (scorer-checked), DPO-Mix, judge pairs
  train_dpo.py            LoRA DPO trainer (TRL DPOTrainer, bf16, supports --flip-frac)
  train_sft.py            LoRA SFT control (completion-only loss)
  merge_sft.py            Merge SFT LoRA into base weights for SFT-anchored DPO (ref = SFT)
  run_eval.py             Greedy generation + scoring (archives full raw generations)
  run_judge.py            Pairwise A/B judge evaluation in both presentation orders
  rescore.py              Post-hoc CPU rescorer (fixes greedy-regex template-echo bug)
  recompute_judge.py      Recomputes response-level swap consistency from saved judge records
  mediation.py            Drafting-rate operationalization & Spearman damage correlation
  analyze_v4.py           Paired bootstrap CIs/p-values, token efficiency, and report figures
  fill_numbers.py         Generates report/generated/*.tex tables and prose macros
  calibrate_difficulty.py Task difficulty calibration sweep (30–70% untuned target band)
  analyze08.py / analysis_deep.py  v2/v3 audit matrix and failure taxonomy scripts
report/
  report.tex / report.pdf Official ACL 6-page final report (+ references & appendices)
  refs.bib                Verified bibliography (acl_natbib.bst)
  acl.sty / acl_natbib.bst Official ACL LaTeX style files
  figs/                   fig_families, fig_mediation, fig_judge (PDF + PNG)
  generated/              Auto-generated LaTeX tables and v4numbers.tex macros
run_pilot.sh / run_full.sh / run_full_v3.sh / run_v4.sh / finalize.sh
experiment-record.md      Concise v1–v4 experiment ledger (configs, seeds, artifacts, audits)
experiment-plan.md        Historical v1–v3 design notes and early results
proposal.md / progress-update.md / related-work.md
```
