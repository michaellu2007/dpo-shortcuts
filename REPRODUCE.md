# Reproduction Guide — `dpo-shortcuts`

This guide gives the fastest path to verify all numbers, tables, and figures in [`report/report.pdf`](report/report.pdf) offline (CPU only, < 15 seconds) and to re-run the full training and evaluation pipeline on GPU.

> Heavy model weights, LoRA adapters, raw dataset JSONLs, and full generation dumps are excluded from Git (`data/` and `runs/` are in `.gitignore`). Lightweight aggregated JSON summaries (`results/`, ~170 KB, zero weights) are included so every table and figure can be regenerated offline.

---

## 1. Quick Offline Verification (CPU only, ~10 seconds)

Requires Python 3.10+ with `numpy` and `matplotlib`:

```bash
pip install numpy matplotlib
python -m compileall -q code/
python code/make_v6_assets.py
```

This reads only `results/*.json` and regenerates:
- **LaTeX tables (`report/generated/`):**
  - `main_v6_table.tex` — Table 1 (Qwen3-0.6B low-LR 3-seed core, 1.7B/4B ladder, Llama-3.2-3B cross-family replication)
  - `gsm8k_table.tex` — Table 2 (real GSM8K in-domain & zero-shot transfer, $n=200$)
  - `highlr_table.tex` — Appendix Table 3 (high-LR `1e-4` collapse grid, SC $\beta$-sweep, high-LR `DPO+NLL` rescue)
  - `contrast_v6_table.tex` — Appendix Table 4 (17 paired-bootstrap contrasts, 10,000 resamples)
  - `judge_v6_table.tex` — Appendix Table 5 (12-model dual-protocol Judge v6 audit)
- **Figures (`report/figs/`):**
  - `fig_overview.{pdf,png}` (Figure 1), `fig_decoupling.{pdf,png}` (Figure 2), `fig_judge_v6.{pdf,png}` (Figure 3), `fig_mediation_v6.{pdf,png}` (Appendix Figure 4)

To rebuild the ACL PDF locally (TeX Live 2024+ with `booktabs`, `microtype`, `amsmath`, `amssymb`, `times`):

```bash
cd report
pdflatex -interaction=nonstopmode report.tex
bibtex report
pdflatex -interaction=nonstopmode report.tex
pdflatex -interaction=nonstopmode report.tex
```

Expected output: `report.pdf`, **11 pages** (Pages 1–6 main text including Limitations, Conclusion, and AI-Assistance Disclosure; Pages 7–8 References; Pages 8–11 Appendices A–D).

---

## 2. Included Result Archives (`results/`)

| File | Contents |
|---|---|
| `results/v4_tables.json` | v3/v4 high-LR (`1e-4`) 3-seed means, 15 paired-bootstrap contrasts, token efficiency, legacy 16-tok judge |
| `results/mediation.json` | Per-task drafting rates (`>40` chars before `Answer:`) and Spearman correlations |
| `results/rescored_summary.json` | Before/after diff from fixing the greedy-regex verifier bug (`rfind("Answer:")`) |
| `results/token_stats.json` | Unique 1-epoch completion token counts (`sft_sc`, `sft_cs`, `sft_lc`) |
| `results/v5_summary.json` | v5 LR ablation (`2e-5`, `1e-5`), SC $\beta$-sweep (`0.05`–`0.5`), Qwen3-4B runs, TRL implicit rewards (`r_c`, `r_r`) |
| `results/v6_summary.json` | v6 3-seed `2e-5` core, `LN-DPO`, `DPO+NLL`, 3-ep SFT, clean-template ablation, 1.7B `2e-5`, 4B `SFT-SC`/`s1`/`LN`/`NLL`, 15 v6 bootstrap contrasts |
| `results/gsm8k_summary.json` | Qwen3-0.6B/4B GSM8K ($n=200$) strict/lenient EM, drafting splits, 384-tok truncation rates |
| `results/judge_v6_summary.json` | 12-model dual-protocol Judge v6 (logit forced-choice + 200-token `Verdict:`) |
| `results/case_studies.json` | Verbatim Qwen3-4B paired outputs (`wordprob_4b`, `secondmax_4b`, `gsm8k_4b`) |
| `results/wordprob_4b_diag.json` | Per-task 4B accuracy, drafting rates, and mean pre-answer lengths |
| `results/llama_summary.json` | Complete Llama-3.2-3B-Instruct cross-family replication (7 synthetic + 6 GSM8K evals + verbatim cases) |

---

## 3. Data Generation (Deterministic, CPU only)

```bash
# v3 main synthetic pool (600 train pairs/cond, 360 held-out eval prompts, zero overlap)
python code/gen_data.py --n-per-condition 600 --n-eval 360 --seed 17 --out-dir data/v3

# v4 derived sets (compressed-complete SFT-CS, balanced DPO-Mix, 720 judge pairs)
python code/gen_v4_data.py --v3-dir data/v3 --out-dir data/v4 --mix-seed 2026

# v6 clean-template control (strips parenthetical hints, aligns bottom-end Order, fixes Extract short_wrong)
python code/gen_clean_data.py --v3-dir data/v3 --out-dir data/v6/clean

# v6 GSM8K benchmark (500 train pairs, 200 test problems from openai/gsm8k "main")
python code/gsm8k_exp.py prepare --out-dir data/v6/gsm8k --n-train 500 --n-eval 200 --seed 17
```

---

## 4. Full GPU Reproduction Pipeline (RTX 4090, 24 GB VRAM)

Install dependencies from `requirements.txt`. All orchestrator scripts accept standard Hugging Face IDs or local model directories via environment variables (no hardcoded paths or credentials):

```bash
# 1. v3 6-task grid (Qwen3-0.6B 3 seeds + Qwen3-1.7B 1 seed)
M17=Qwen/Qwen3-1.7B bash run_full_v3.sh

# 2. v4 interventions (SFT-anchored DPO, SFT-CS, DPO-Mix, legacy judge) & CPU audits
bash run_v4.sh
bash finalize.sh

# 3. v5 LR ablation, SC beta-sweep, and Qwen3-4B scale ladder
M4B=Qwen/Qwen3-4B bash run_v5.sh

# 4. v6 rigor extension (GSM8K, LN-DPO, DPO+NLL, 3-ep SFT, clean-template, 3-seed 2e-5)
#    plus optional cross-family Llama-3.2-3B-Instruct replication
V6_OUT=./runs/v6 V6_DATA=./data/v6 PROJ_DATA=./data/v3 PROJ_V4=./data/v4 \
M06=Qwen/Qwen3-0.6B M17=Qwen/Qwen3-1.7B M4B=Qwen/Qwen3-4B \
LLAMA3B=unsloth/Llama-3.2-3B-Instruct bash run_v6.sh

# 5. Dual-protocol Judge v6 (example)
python code/run_judge_v6.py --model Qwen/Qwen3-4B --label base_4b \
  --pairs data/v4/judge_pairs.jsonl --out-dir runs/v6

# 6. Aggregate into results/*.json
python code/summarize_v6.py --proj-runs runs --v6-runs runs/v6 \
  --v3-eval data/v3/eval.jsonl --gsm8k-eval data/v6/gsm8k/gsm8k_eval.jsonl --out-dir results
python code/summarize_llama.py --runs-dir runs/v6 \
  --v3-eval data/v3/eval.jsonl --gsm8k-eval data/v6/gsm8k/gsm8k_eval.jsonl --out results/llama_summary.json
```

See [`experiment-record.md`](experiment-record.md) for exact hyperparameters, pinned library versions, run ledger, compute accounting (`~13.2 GPU-h` total across v1–v6b), and audit log.
