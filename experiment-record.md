# Experiment Record — `dpo-shortcuts`

> Concise, traceable record of configurations, data splits, runs, audits, and compute across all six project iterations (**v1** pilot → **v2** calibrated 2-task → **v3** 6-task grid → **v4** intervention arms & regex audit → **v5** LR/$\beta$/4B decoupling → **v6** GSM8K, `LN-DPO`/`DPO+NLL` baselines, fair 3-ep SFT, clean-template ablation, 3-seed low-LR core, and dual-protocol Judge v6).

---

## 1. Environment & Model Pinning

| Component | Configuration |
|---|---|
| Base models | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `unsloth/Llama-3.2-3B-Instruct` (explicit single-GPU `bf16` load) |
| Chat template | `tokenizer.apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` everywhere |
| LoRA config | `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Optimizer & precision | `bf16`, AdamW, cosine LR schedule, 10% linear warmup, `max_length=512` (`768` on GSM8K), gradient checkpointing (DPO & 4B SFT) |
| Effective batch size | **16** (`2×8` for 0.6B/1.7B DPO; `8×2` for 0.6B SFT; `1×16` for 4B) |
| Objectives (`trl 1.15.0`) | Standard DPO (`sigmoid`, $\beta=0.1$, sweep $\{0.05, 0.3, 0.5\}$), Length-Normalized DPO (`sigmoid_norm`, $\beta=2.0$), NLL-regularized DPO (`["sigmoid","sft"]`, $\beta=0.1$, $w_{\text{NLL}}=1.0$), SFT (completion-only, 3 ep & 6 ep) |
| Decoding & scoring | Greedy (`do_sample=False`), `max_new_tokens=200` (synthetic) / `384` (GSM8K); exact-match parser (`common.parse_answer` via `rfind("Answer:")`); Judge v6: logit forced-choice (1,440 q) + 200-token `Verdict:` (720 q) |
| Hardware & stack | NVIDIA RTX 4090 (24 GB VRAM); peaks: 0.6B 1.7–3.4 GB, 1.7B 4.4–8.4 GB, 4B 9.0–9.1 GB; Python 3.10/3.11, `torch 2.6.0+cu124`, `transformers 5.17.0`, `trl 1.15.0`, `peft 0.21.2` |

---

## 2. Data Splits & Provenance (Zero Train/Eval Overlap)

| Dataset | Generator | Train | Eval | Seeds | Verification |
|---|---|---:|---:|---|---|
| v1 Pilot | `gen_data.py` (2 tasks) | 200 pairs/cond | 200 | 17 / 1017 | Deduplicated; exposed floor/ceiling tasks |
| v2 Calibrated | `gen_data.py` (2 calibrated tasks) | 500 pairs/cond | 200 | 17 / 1017 | Calibrated into 30–70% untuned band |
| v3 Main Pool | `gen_data.py --n-per-condition 600 --n-eval 360` | **600 pairs/cond** (6×100) | **360** (6×60) | 17 / 1017 | Zero overlap; 100% chosen pass, 100% rejected fail |
| v4 Derived | `gen_v4_data.py --mix-seed 2026` | `sft_cs`: 600; `train_mix`: 600 (286 SC / 314 LC) | `judge_pairs`: 720 (×2 A/B) | mix 2026 | 600/600 `sft_cs` pass scorer; prompt equality asserted |
| v6 Clean-Template | `gen_clean_data.py` | 600 pairs/cond (stripped hints) | v3 360 | 17 / 1017 | 100 Count, 100 2nd-max, 39 WordProb hints removed; 57 Order aligned; 97 Extract fixed |
| v6 GSM8K | `gsm8k_exp.py prepare` (`openai/gsm8k` main) | **500 pairs/cond** | **200** test | 17 / 1017 | `<<...>>` stripped, hint-free perturbed last step/total; 100% gold/wrong verified |

**One-epoch completion token counts (`results/token_stats.json`, 600 examples):** `sft_sc` = `6,746` (11.2/ex), `sft_cs` = `28,723` (47.9/ex, −35.7% vs `sft_lc`), `sft_lc` = `44,693` (74.5/ex).

---

## 3. Unified Run Ledger & Compute Accounting

| Stage | Date | Script / Orchestrator | Runs Executed | Seeds | Est. Compute | Key Outcome |
|---|---|---|---|---|---:|---|
| **v1 Pilot** | 2026-10-14 | `run_pilot.sh` | 6 train + 7 eval (0.6B) | `0` | ~0.2 GPU-h | DPO-LC loops (42.5% inv., 0.495) vs SFT-LC (0.900) |
| **Calibration** | 2026-10-19 | `calibrate_difficulty.py` | 7+ untuned sweeps | fixed | ~0.2 GPU-h | Selected 6 tasks in calibrated difficulty band |
| **v2 2-task Grid** | 2026-10-19 | `run_full.sh`, `run_full_resume.sh` | 18 (0.6B) + 2 (1.7B) + 2 $\beta$ + 23 eval | `0,1,2` / `0` | ~0.8 GPU-h | 0.6B Extract 0.000; 1.7B DPO 0.98–1.00 on 2 tasks |
| **v3 6-task Grid** | 2026-10-22–23 | `run_full_v3.sh` | 18 (0.6B) + 2 (1.7B) + 22 eval | `0,1,2` / `0` | ~1.4 GPU-h | 0.6B DPO-SC 0.083; SFT-SC collapses only WordProb (0.01) |
| **v4 Arms & Audits** | 2026-12-13 | `run_v4.sh`, `finalize.sh` | 12 train + 12 eval + 9 judge (16-tok) | `0,1,2` / `0` | ~0.9 GPU-h | SFT-CS 0.968; regex fix +13 pts on 1.7B SC; untuned 1.7B 0.906 |
| **v5 Decoupling & 4B** | 2026-12-20 | `run_v5.sh` | 6 LR + 3 SC $\beta$ + 3 4B DPO + 13 eval | `0` | ~1.8 GPU-h | Low LR cures format collapse & anchor loss; higher $\beta$ worsens displacement; 4B SC (`1e-4`) 0.672 (WP 0.00) |
| **v1–v5 Subtotal** | | | **68 train, 77+ eval, 9 judge** | | **~5.3 GPU-h** | Within candidate #8's 8 GPU-h ceiling |
| **v6 Rigor Extension** | 2026-12-25 | `run_v6.sh` (`train_dpo_v5.py`, `gsm8k_exp.py`, `run_judge_v6.py`) | 35 synthetic trainings/evals (incl. `LN-DPO`, `DPO+NLL`, 3-ep SFT, clean-tmpl, 3-seed `2e-5`, 1.7B `2e-5`, 4B `SFT-SC`/`s1`/`LN`/`NLL`) + 5 GSM8K trainings (10 evals) + 12 dual-protocol Judge v6 passes | `0,1,2` (core 0.6B); `0,1` (4B `2e-5`); `0` (ablations, GSM8K, judge) | **~5.9 GPU-h** (`4.88` measured train + `~1.0` eval/judge) | `LN-DPO`/`DPO+NLL` cure displacement yet leave WordProb 0.00–0.02; 4B GSM8K zero-shot 0.890→0.205; clean 0.214; 1.7B/4B low-LR resist; Judge v6 overturns 16-tok artifact (`SFT-LC 0.708`, `SFT-CS 0.735`, `4B base 0.953`) |
| **v6b Llama-3.2-3B** | 2026-12-25 | `run_v6.sh` (`LLAMA3B`) + `summarize_llama.py` | 6 synthetic trainings / 7 evals (`base`, `SFT-SC`, `DPO-SC 1e-4/2e-5`, `LN-DPO`, `DPO+NLL`, `DPO-LC`) + 2 GSM8K trainings / 6 evals (`base`, 3 xfer, 2 in-dom) | `0` | **~2.0 GPU-h** (`1.62` measured train + `~0.35` eval) | Cross-family replication: `SFT/DPO/LN/NLL` all drive WordProb to `0.00` (no low-LR resistance!); GSM8K `0.750→0.085` xfer / `0.070` in-dom vs `0.705` `LC` (`63.5-pt` gap) |
| **Grand Total** | | | **110+ trainings, 135+ evals, 21 judge passes** | | **~13.2 GPU-h** | Matches Report Appendix A |

---

## 4. Tracked Artifacts & Offline Regeneration

Heavy model weights, LoRA adapters, raw JSONLs, and full generation dumps are gitignored (`data/`, `runs/`). All tables and figures in `report/report.pdf` regenerate purely offline on CPU via `python code/make_v6_assets.py` from `results/`:

- `results/v4_tables.json`, `results/mediation.json`, `results/rescored_summary.json`, `results/token_stats.json`, `results/v5_summary.json`
- `results/v6_summary.json`, `results/gsm8k_summary.json`, `results/judge_v6_summary.json`, `results/case_studies.json`, `results/wordprob_4b_diag.json`, `results/llama_summary.json`
- Generated LaTeX tables: `report/generated/{main_v6_table,gsm8k_table,highlr_table,contrast_v6_table,judge_v6_table,v4numbers}.tex`
- Generated vector/PNG figures: `report/figs/{fig_overview,fig_decoupling,fig_judge_v6,fig_mediation_v6}.{pdf,png}`

---

## 5. Audit & Revision Log

| Date | Finding | Resolution |
|---|---|---|
| 2026-12-13 | Greedy `DOTALL` regex matched first `Answer:` instead of last (affected 7/21 v3 evals; 1.7B DPO-SC `0.367→0.500`). | Switched to `rfind("Answer:")` in `code/common.py`; rescored all archived runs. |
| 2026-12-13 | `run_judge.py` checked letter match instead of response match across A/B swaps. | Fixed via `recompute_judge.py`; replaced in v6 by dual-protocol `run_judge_v6.py`. |
| 2026-12-20–22 | Converted report to 6-page ACL format, fixed `gen_data.py` default count, completed v5 LR/$\beta$/4B audit, verified all citations against primary sources. | Committed in `df7c712`. |
| 2026-12-25 | Rigorous teacher audit flagged 6 gaps (toy-only tasks, missing `LN-DPO`/`DPO+NLL` baselines, high-LR main table, 16-tok judge truncation artifact, 6ep-vs-3ep SFT, `5.0` vs `5.3` GPU-h mismatch). | Executed full v6 P0+P1 GPU matrix (57 evals/judges), overturned 16-tok judge claim, mapped CoT-prior resistance boundary, added clean-template & GSM8K checks, rewrote 6-page ACL report with Eq. (1–3), 4 new figures, verbatim Appendix D case studies, and unified `~11.2 GPU-h` compute ledger. |
