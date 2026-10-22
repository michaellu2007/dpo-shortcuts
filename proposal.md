# Does Preference Tuning Learn Correctness or Verbosity?

**Candidate project #8 · NLP and LLMs, Fall 2026 · research problem · 1 GPU, short training**

## Question and motivation

Direct Preference Optimization (DPO; Rafailov et al., 2023) tunes a language model against pairwise preferences. In real preference data, *correctness* co-occurs with surface cues such as **length**: preferred answers tend to be longer and more elaborate. Park et al. (2024) identified verbosity as a confound in DPO evaluation, but a sharper question remains open: **when length and correctness disagree inside the training signal itself, which one does DPO follow?** A policy that follows correctness should improve on held-out tasks whenever preferred answers are correct, regardless of their length; a policy that follows a length shortcut should show the *opposite* failure modes — terse guessing when short answers are preferred, verbose drift when long ones are. The answer is actionable: it tells practitioners when pairwise preference data can be trusted and when it must be length-controlled before training.

## First experiment

**Data (synthetic, exactly checkable).** Two tasks: (i) 2–3-step arithmetic expressions; (ii) structured extraction from templated memos into a four-field JSON object. Wrong responses are *internally coherent* — a single plausible operator slip narrated consistently, or one planted distractor value — so the preference signal is about the answer, never about detectable nonsense. Every pair contains one short and one long response, so per-pair token totals are matched across conditions. Two conditions; in both, the **preferred answer is always correct**:

- **SC** (short-correct): chosen = terse correct answer; rejected = verbose wrong one;
- **LC** (long-correct): chosen = narrated correct answer; rejected = terse wrong one.

1,000 preference pairs (500 per condition — twice the card's 500-pair minimum, at negligible extra cost). **Separate dev/eval sets:** a 200-pair dev slice for protocol tuning (done during the pilot) and a held-out **eval set of 200 fresh instances**, fixed seed, zero train/eval overlap.

**Baseline and comparison.** Baselines: the untuned Qwen3-0.6B, and an SFT model trained on the same preferred answers only (6 epochs ≈ DPO's token exposure). Comparison: DPO per condition (LoRA r=16, β=0.1, 3 epochs, bf16). Noise ablation: 10% flipped labels, in isolated runs. 3 seeds for all main conditions (18 training runs).

**Evaluation (identical eval prompts for every model).** Exact correctness (integer EM; field-level EM), mean generated length, invalid-output rate, and label-flip sensitivity. Thinking mode is disabled at training and evaluation alike so that length reflects the policy, not hidden reasoning.

**Pilot result (200 pairs/condition, seed 0 — completed).** DPO-LC followed the length cue, not correctness: mean output grew to 143.7 tokens (vs. 84.4 for SFT-LC), 42.5% of outputs degenerated into repetitive loops and became unparseable, and eval accuracy fell to 0.495 (arithmetic 0.21) — while **SFT on the identical preferred answers scored 0.900 (arithmetic 0.80)**. DPO-SC showed the mirrored failure: extraction accuracy dropped from 1.00 to 0.83 under terse pressure. Both flip ablations confirmed DPO obeys the preference signal. The full seed sweep will test this shortcut signature for stability.

## Feasibility

**Resources requested (course pool, 1 GPU tier).** One GPU with ≥ 12 GB memory for roughly **3 GPU-hours total** (card ceiling 8 h) — used for the calibration sweep, 18 training runs, and 19 eval passes below. Storage ≈ 5 GB (0.6B checkpoint, LoRA adapters, logs). Measured in the completed pilot: one DPO run (200 pairs × 3 epochs) takes 41–68 s at **3.4 GB peak memory**; one 200-prompt eval pass ≈ 28 s. At the full scale (500 pairs per condition) a training run takes ~2–4 min, so: the difficulty-calibration sweep (5 short evals, completed) + 18 main training runs + 23 eval passes, plus a small scale-ladder (Qwen3-1.7B/4B, one seed) and a beta-sensitivity check (2 runs), come to ≈ **2.5 GPU-hours including retries**, inside the requested 3 hours. *Minimum viable allocation:* 1 GPU × 3 h. *Optional, non-essential:* a second GPU to run the two conditions' seeds in parallel — all schedules fit one GPU sequentially.

**Self-obtained resources (declared per course rules).** The pilot was executed on a self-provided RTX 4090 (24 GB), consuming **zero pool hours**; this machine remains available as extra fallback capacity if pool scheduling is tight.

**Risks and fallback.** (i) *Task floor/saturation for a 0.6B model*: arithmetic sits at the floor in the pilot, so before the full run I calibrate difficulty (2 steps, operands ≤ 30) to put untuned accuracy in the 30–70% band; extraction is saturated at baseline, so its read-out is *retention per condition* (degradation detection), with a harder 5-field variant as backup. (ii) *DPO variance*: the LC flip run outscored the clean run at seed 0, indicating instability — the 3-seed design quantifies it, and lr 5e-5 is the pre-planned reduction if it persists. (iii) *Smaller fallback* (per course card): 200 pairs with cached decoder outputs and no online preference collection — the pilot already satisfies this scale on local hardware, so the guaranteed minimum outcome exists today even with zero further GPU use.

**Deliverable.** A shortcut-audit matrix (condition × {accuracy, length, invalid rate, flip sensitivity}) with per-case failure examples and a concrete recommendation: under which constructions preference pairs can be trusted, and when length controls are needed.

## References

Rafailov et al. 2023, arXiv:2305.18290 (DPO). Park et al. 2024, arXiv:2403.19159 (length–quality disentangling). Qwen3-0.6B model card, Qwen Team, 2025. Code and logs: `github.com/michaellu2007/dpo-shortcuts` (private until the course ends).

---

*AI-assistance disclosure: experiment code, data generation, and pilot analysis were developed with AI coding assistance; all design decisions, execution, and verification were performed by the author.*
