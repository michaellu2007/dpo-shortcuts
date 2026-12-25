# What Does Preference Tuning Delete?

**Feature Suppression, Working-Memory Boundaries, and Two Failure Regimes in DPO**

*Jingyao Lu · School of Data Science, Fudan University · CS40008.01 LLMs (Fall 2026)*  
Report: [`report/report.pdf`](report/report.pdf) (6-page ACL format + references & appendices) · Experiment Record: [`experiment-record.md`](experiment-record.md)

---

## Key Findings (v1–v6b, Qwen3-0.6B / 1.7B / 4B + Llama-3.2-3B-Instruct)

We flip the usual DPO length-bias question: instead of asking how to stop DPO from *learning* verbosity, we construct mirror preference pairs where the **chosen answer is always correct** (`SC`: short-correct vs. long-wrong; `LC`: long-correct vs. short-wrong) across **six verifiable synthetic tasks**, a **hint-stripped clean-template control**, and real **GSM8K** ($n=200$ test) on **two model families** (`Qwen3` and `Llama-3.2-3B-Instruct`) to measure what preference tuning *deletes* when the punished feature is load-bearing.

1. **Two separable failure regimes:**
   - **Optimization-driven likelihood displacement** ($r_{\text{chosen}} < 0$): causes wholesale format collapse and anchor destruction at SFT-scale LR ($10^{-4}$), worsens monotonically as $\beta$ rises ($0.05 \to 0.5$: `0.236 → 0.000`), and is completely cured (`0%` invalid) by lower LR (`2e-5`, `1e-5`), length-normalized **LN-DPO**, or **DPO+NLL** (which rescues `1e-4` from `0.083 → 0.736`).
   - **Data-driven working-memory deletion:** persists across every optimization remedy. At `2e-5` on 0.6B, `LN-DPO-SC` (`0.592±0.008`) and `DPO+NLL-SC` (`0.659±0.006`) still drive `WordProb` to `0.00`; on 4B, `LN-DPO-SC` (`0.700`), `DPO+NLL-SC` (`0.767`), and `SFT-SC` (`0.797`) leave `WordProb` at `0.00–0.02`. Meanwhile `LN-DPO` explodes on `LC` (`0.136`, `61%` invalid), whereas `DPO+NLL-LC` reaches `0.928`.
2. **Real GSM8K validation & CoT-prior resistance:**
   - **0.6B in-domain GSM8K:** **47-point mirror gap** (`DPO-LC 0.515` vs. `DPO-SC 0.045`, `0%` draft; untuned `0.487` drafted vs. `0.012` non-drafted).
   - **4B zero-shot transfer (synthetic → GSM8K):** `DPO-SC (1e-4)` drops GSM8K from `0.890 → 0.205` (**−68.5 pts**, `0%` invalid, `0%` drafting, `6.4` tokens).
   - **Cross-family Llama-3.2-3B-Instruct (zero low-LR resistance!):** `SFT-SC` (`0.783`), `DPO-SC (2e-5)` (`0.572`), `LN-DPO-SC` (`0.647`), and `DPO+NLL-SC` (`0.708`) **all** drive `WordProb` to `0.00` (`0%` inv.), and GSM8K collapses from `0.750 → 0.085` (zero-shot transfer) and `0.070` vs. `0.705` `LC` (in-domain **63.5-pt mirror gap**).
   - **CoT-prior resistance (Qwen3-specific):** `1.7B DPO-SC (2e-5)` hits `0.944` (`84%` draft), `4B DPO-SC (2e-5)` (2 seeds) retains `WordProb 0.94` while dropping `2nd-max` (`0.43`) and `Count` (`0.68`), and in-domain `4B GSM8K DPO-SC (2e-5)` holds `0.900` (`100%` draft).
3. **Clean-template & fair-step SFT controls:** Stripping all parenthetical error hints leaves `DPO-SC` at `0.214` (`WordProb 0.00`) and `DPO-LC` at `0.689`. Fair 3-epoch SFT (`0.714 / 0.963`) closely matches 6-epoch SFT (`0.748 / 0.974`).
4. **Constructive data-side fixes:** Compressed-complete `SFT-CS` reaches **`0.968`** at **−36% tokens** (`WordProb 0.88` at `7%` drafting); polarity-balanced `DPO-Mix (2e-5)` reaches **`0.666±0.022`** (`0%` invalid, `WordProb 0.82`).
5. **Self-corrected audits:** Fixed a 13-point greedy-regex verifier bug (`rfind("Answer:")` on 1.7B `DPO-SC`: `0.367 → 0.500`), and replaced the v4 16-token judge truncation artifact with **dual-protocol Judge v6** (logit forced-choice + 200-token `Verdict:`): `SFT-LC` jumps to `0.708` (`0.1%` inv.), `SFT-CS` to `0.735` (`0.1%` inv.), and untuned 4B jumps from `0.769` (logit, `45%` length error) to **`0.953`** (`8.6%` length error).

---

## Quick Reproduction

```bash
# Offline regeneration of ALL report tables and figures from archived results/*.json (CPU only)
python code/make_v6_assets.py

# Full v6 GPU orchestrator (portable env vars; see run_v6.sh)
V6_OUT=./runs/v6 PROJ_DATA=./data/v3 PROJ_V4=./data/v4 \
M06=Qwen/Qwen3-0.6B M17=Qwen/Qwen3-1.7B M4B=Qwen/Qwen3-4B bash run_v6.sh
```

See [`experiment-record.md`](experiment-record.md) for pinned versions, splits, complete v1–v6b run ledger (`~13.2 GPU-h` total on RTX 4090s), and audit log.

## Repository Layout

- `code/` — task/data generators (`common.py`, `gen_data.py`, `gen_v4_data.py`, `gen_clean_data.py`, `gsm8k_exp.py`), trainers (`train_dpo.py`, `train_dpo_v5.py`, `train_sft.py`, `merge_sft.py`), evaluators & audits (`run_eval.py`, `run_judge.py`, `run_judge_v6.py`, `rescore.py`, `recompute_judge.py`), and offline analysis/figure builder (`summarize_v6.py`, `make_v6_assets.py`).
- `results/` — lightweight aggregated JSON summaries (`~170 KB`, zero model weights) backing every table and figure.
- `report/` — ACL LaTeX source (`report.tex`, `refs.bib`), generated tables (`generated/`), publication figures (`figs/`), and compiled [`report.pdf`](report/report.pdf).
- `run_full_v3.sh`, `run_v4.sh`, `run_v5.sh`, `run_v6.sh`, `finalize.sh` — stage orchestrators.
