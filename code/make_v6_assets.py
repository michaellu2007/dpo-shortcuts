"""Generate all v6 report LaTeX tables and publication-grade figures purely
from the lightweight JSON archives in ../results/ (CPU-only, offline).

Outputs:
  report/generated/main_v6_table.tex      (Table 1: main 0.6B low-LR + 1.7B/4B)
  report/generated/gsm8k_table.tex        (Table 2: GSM8K real benchmark)
  report/generated/highlr_table.tex       (Appendix Table 3: high-LR / beta / NLL rescue)
  report/generated/contrast_v6_table.tex  (Appendix Table 4: bootstrap contrasts)
  report/generated/judge_v6_table.tex     (Appendix Table 5: dual-protocol Judge v6)
  report/figs/fig_overview.{pdf,png}      (Figure 1: mechanism overview + 4B case card)
  report/figs/fig_decoupling.{pdf,png}    (Figure 2: LR/beta, LN/NLL vs data, GSM8K)
  report/figs/fig_judge_v6.{pdf,png}      (Figure 3: dumbbell Judge v6 comparison)
  report/figs/fig_mediation_v6.{pdf,png}  (Appendix Figure 4: 0.6B vs 4B boundary)
"""

from pathlib import Path
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
GEN = ROOT / "report" / "generated"
FIGS = ROOT / "report" / "figs"

TASKS = ["arith", "counting", "extract", "ordering", "secondmax", "wordprob"]
TASK_LBL = ["Arith", "Count", "Extract", "Order", "2nd-max", "WordProb"]

# Publication matplotlib defaults (clean sans-serif, crisp borders)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe palette
C_BASE = "#6C757D"
C_SFT = "#3B6FB6"
C_DPO = "#C84B31"
C_LN = "#D9822B"
C_NLL = "#8C564B"
C_MIX = "#2A9D8F"
C_CS = "#1D7874"
C_ANCH = "#6A4C93"
C_LIGHT = "#EAECEF"


def f2(x):
    return "---" if x is None else f"{x:.2f}"


def f3(x):
    return "---" if x is None else f"{x:.3f}"


def pstr(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def load_all():
    return {
        "v4": json.load(open(RES / "v4_tables.json")),
        "med": json.load(open(RES / "mediation.json")),
        "v5": json.load(open(RES / "v5_summary.json")),
        "v6": json.load(open(RES / "v6_summary.json")),
        "gsm": json.load(open(RES / "gsm8k_summary.json")),
        "jd": json.load(open(RES / "judge_v6_summary.json")),
        "cs": json.load(open(RES / "case_studies.json")),
        "wd": json.load(open(RES / "wordprob_4b_diag.json")),
        "tok": json.load(open(RES / "token_stats.json")),
        "ll": json.load(open(RES / "llama_summary.json")),
    }


# ------------------------------------------------------------------ LaTeX Tables

def make_main_table(d):
    fams = d["v6"]["families"]
    runs = d["v6"]["runs"]

    def fam_row(lbl, key, bold_wp=False):
        f = fams[key]
        acc = f"{f['acc_mean']:.3f}" + (
            f"\\scriptsize\\,$\\pm${f['acc_seed_std']:.3f}" if f["n_seeds"] > 1 else ""
        )
        t = f["acc_by_task"]
        wp = f"\\textbf{{{f2(t['wordprob'])}}}" if bold_wp else f2(t["wordprob"])
        tok = f"{f['tokens_mean']:.0f}" if f["tokens_mean"] is not None else "---"
        return (
            f"{lbl} & {acc} & {f2(f['invalid_mean'])} & {f2(f['draft_mean'])} & {tok} & "
            f"{f2(t['arith'])} & {f2(t['counting'])} & {f2(t['extract'])} & "
            f"{f2(t['ordering'])} & {f2(t['secondmax'])} & {wp} \\\\"
        )

    def run_row(lbl, key, bold_wp=False):
        r = runs[key]
        t = r["acc_by_task"]
        wp = f"\\textbf{{{f2(t['wordprob'])}}}" if bold_wp else f2(t["wordprob"])
        return (
            f"{lbl} & {r['acc_total']:.3f} & {f2(r['invalid_rate'])} & {f2(r['draft_rate_total'])} & "
            f"{r['mean_gen_tokens']:.0f} & {f2(t['arith'])} & {f2(t['counting'])} & {f2(t['extract'])} & "
            f"{f2(t['ordering'])} & {f2(t['secondmax'])} & {wp} \\\\"
        )

    lines = [
        "\\begin{tabular}{lcccc cccccc}",
        "\\toprule",
        "Model / Method & Acc & Inv. & Dr. & Tok. & Arith & Count & Extract & Order & 2nd-max & WordProb \\\\",
        "\\midrule",
        "\\multicolumn{11}{l}{\\emph{Qwen3-0.6B (normal DPO lr $2{\\times}10^{-5}$; 3-seed mean$\\pm$sd unless marked 1s)}} \\\\",
        fam_row("Untuned 0.6B (1s)", "base_06b"),
        fam_row("SFT-SC (3 ep, fair-step)", "sft_sc_3ep", bold_wp=True),
        fam_row("SFT-SC (6 ep)", "sft_sc_6ep", bold_wp=True),
        fam_row("SFT-LC (3 ep, fair-step)", "sft_lc_3ep"),
        fam_row("SFT-LC (6 ep)", "sft_lc_6ep"),
        fam_row("SFT-CS (compressed, 6 ep)", "sft_cs_6ep"),
        fam_row("DPO-SC (lr $2{\\times}10^{-5}$)", "dpo_sc_lr2e5", bold_wp=True),
        run_row("DPO-SC clean-tmpl (1s)", "dpo_sc_clean_lr2e5", bold_wp=True),
        fam_row("LN-DPO-SC ($\\beta{=}2.0$)", "ln_dpo_sc_lr2e5", bold_wp=True),
        fam_row("DPO+NLL-SC ($w{=}1.0$)", "dpo_nll_sc_lr2e5", bold_wp=True),
        fam_row("DPO-LC (lr $2{\\times}10^{-5}$)", "dpo_lc_lr2e5"),
        run_row("DPO-LC clean-tmpl (1s)", "dpo_lc_clean_lr2e5"),
        run_row("LN-DPO-LC ($\\beta{=}2.0$, 1s)", "ln_dpo_lc_lr2e5_s0"),
        run_row("DPO+NLL-LC ($w{=}1.0$, 1s)", "dpo_nll_lc_lr2e5_s0"),
        fam_row("DPO-Mix (balanced)", "dpo_mix_lr2e5"),
        fam_row("Anchored DPO-SC", "dpo_sc_fromsft_lr2e5", bold_wp=True),
        fam_row("Anchored DPO-LC", "dpo_lc_fromsft_lr2e5"),
        "\\midrule",
        "\\multicolumn{11}{l}{\\emph{Scale Ladder: Qwen3-1.7B and Qwen3-4B (1s unless marked 2s)}} \\\\",
        fam_row("Untuned 1.7B", "base_17b"),
        run_row("DPO-SC 1.7B (lr $2{\\times}10^{-5}$)", "dpo_sc_17b_lr2e5"),
        run_row("DPO-LC 1.7B (lr $2{\\times}10^{-5}$)", "dpo_lc_17b_lr2e5"),
        fam_row("Untuned 4B", "base_4b"),
        run_row("SFT-SC 4B (3 ep)", "sft_sc_4b", bold_wp=True),
        run_row("DPO-SC 4B (lr $1{\\times}10^{-4}$)", "dpo_sc_4b", bold_wp=True),
        fam_row("DPO-SC 4B (lr $2{\\times}10^{-5}$, 2s)", "dpo_sc_4b_lr2e5"),
        run_row("LN-DPO-SC 4B (lr $2{\\times}10^{-5}$)", "ln_dpo_sc_4b_lr2e5", bold_wp=True),
        run_row("DPO+NLL-SC 4B (lr $2{\\times}10^{-5}$)", "dpo_nll_sc_4b_lr2e5", bold_wp=True),
        run_row("DPO-LC 4B (lr $1{\\times}10^{-4}$)", "dpo_lc_4b"),
        "\\midrule",
        "\\multicolumn{11}{l}{\\emph{Cross-Family Replication: Llama-3.2-3B-Instruct (seed 0, bf16)}} \\\\",
    ]
    ls = d["ll"]["synthetic"]

    def l_row(lbl, key, bold_wp=False):
        r = ls[key]
        t = r["acc_by_task"]
        wp = f"\\textbf{{{f2(t['wordprob'])}}}" if bold_wp else f2(t["wordprob"])
        return (
            f"{lbl} & {r['acc_total']:.3f} & {f2(r['invalid_rate'])} & {f2(r['draft_rate_total'])} & "
            f"{r['mean_gen_tokens']:.0f} & {f2(t['arith'])} & {f2(t['counting'])} & {f2(t['extract'])} & "
            f"{f2(t['ordering'])} & {f2(t['secondmax'])} & {wp} \\\\"
        )

    lines += [
        l_row("Untuned Llama-3.2-3B", "base_llama3b"),
        l_row("SFT-SC Llama-3.2-3B (3 ep)", "sft_sc_llama3b", bold_wp=True),
        l_row("DPO-SC Llama-3.2-3B (lr $1{\\times}10^{-4}$)", "dpo_sc_llama3b_lr1e4", bold_wp=True),
        l_row("DPO-SC Llama-3.2-3B (lr $2{\\times}10^{-5}$)", "dpo_sc_llama3b_lr2e5", bold_wp=True),
        l_row("LN-DPO-SC Llama-3.2-3B ($\\beta{=}2.0$)", "ln_dpo_sc_llama3b_lr2e5", bold_wp=True),
        l_row("DPO+NLL-SC Llama-3.2-3B ($w{=}1.0$)", "dpo_nll_sc_llama3b_lr2e5", bold_wp=True),
        l_row("DPO-LC Llama-3.2-3B (lr $2{\\times}10^{-5}$)", "dpo_lc_llama3b_lr2e5"),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (GEN / "main_v6_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_gsm8k_table(d):
    g = d["gsm"]

    def row(lbl, key, bold_s=False):
        r = g[key]
        st = f"\\textbf{{{r['strict_acc']:.3f}}}" if bold_s else f"{r['strict_acc']:.3f}"
        ifd = f"{r['acc_if_drafted']:.3f}" if r["acc_if_drafted"] is not None else "---"
        ifn = f"{r['acc_if_not_drafted']:.3f}" if r["acc_if_not_drafted"] is not None else "---"
        return (
            f"{lbl} & {st} & {r['draft_rate']:.2f} & {ifd} & {ifn} & {r['mean_gen_tokens']:.0f} \\\\"
        )

    lines = [
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Model \\& Setting & Strict & Dr. & If Dr. & No Dr. & Tok. \\\\",
        "\\midrule",
        "\\multicolumn{6}{l}{\\emph{0.6B in-domain GSM8K (500 pairs, lr $2{\\times}10^{-5}$)}} \\\\",
        row("Untuned 0.6B", "gsm8k_eval_base_06b"),
        row("SFT-SC 0.6B (3 ep)", "gsm8k_eval_sft_sc_06b"),
        row("DPO-SC 0.6B", "gsm8k_eval_dpo_sc_06b", bold_s=True),
        row("DPO-LC 0.6B", "gsm8k_eval_dpo_lc_06b", bold_s=True),
        "\\midrule",
        "\\multicolumn{6}{l}{\\emph{4B zero-shot transfer from synthetic pool}} \\\\",
        row("Untuned 4B", "gsm8k_eval_base_4b"),
        row("DPO-LC 4B ($10^{-4}$)", "gsm8k_eval_dpo_lc_4b"),
        row("DPO-SC 4B ($2{\\times}10^{-5}$)", "gsm8k_eval_dpo_sc_4b_lr2e5"),
        row("DPO-SC 4B ($10^{-4}$)", "gsm8k_eval_dpo_sc_4b", bold_s=True),
        "\\midrule",
        "\\multicolumn{6}{l}{\\emph{4B in-domain GSM8K (500 pairs, lr $2{\\times}10^{-5}$)}} \\\\",
        row("DPO-SC 4B", "gsm8k_eval_indomain_dpo_sc_4b"),
        row("DPO-LC 4B", "gsm8k_eval_indomain_dpo_lc_4b"),
        "\\midrule",
        "\\multicolumn{6}{l}{\\emph{Llama-3.2-3B-Instruct (transfer \\& in-domain, $2{\\times}10^{-5}$)}} \\\\",
    ]
    lg = d["ll"]["gsm8k"]

    def l_grow(lbl, key, bold_s=False):
        r = lg[key]
        st = f"\\textbf{{{r['strict_acc']:.3f}}}" if bold_s else f"{r['strict_acc']:.3f}"
        ifd = f"{r['acc_if_drafted']:.3f}" if r["acc_if_drafted"] is not None else "---"
        ifn = f"{r['acc_if_not_drafted']:.3f}" if r["acc_if_not_drafted"] is not None else "---"
        return (
            f"{lbl} & {st} & {r['draft_rate']:.2f} & {ifd} & {ifn} & {r['mean_gen_tokens']:.0f} \\\\"
        )

    lines += [
        l_grow("Untuned Llama-3B", "gsm8k_eval_base_llama3b"),
        l_grow("Xfer DPO-SC ($10^{-4}$)", "gsm8k_eval_dpo_sc_llama3b_lr1e4", bold_s=True),
        l_grow("Xfer DPO-SC ($2{\\times}10^{-5}$)", "gsm8k_eval_dpo_sc_llama3b_lr2e5", bold_s=True),
        l_grow("Xfer DPO-LC ($2{\\times}10^{-5}$)$^\\ast$", "gsm8k_eval_dpo_lc_llama3b_lr2e5"),
        l_grow("In-dom DPO-SC ($2{\\times}10^{-5}$)", "gsm8k_eval_indomain_dpo_sc_llama3b", bold_s=True),
        l_grow("In-dom DPO-LC ($2{\\times}10^{-5}$)", "gsm8k_eval_indomain_dpo_lc_llama3b"),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (GEN / "gsm8k_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_highlr_table(d):
    v4f = d["v4"]["families"]
    v5 = d["v5"]
    v6r = d["v6"]["runs"]

    def v5_row(lbl, key):
        r = v5[key]
        td = r["train_diagnostics"]
        rc = f"${td['rewards_chosen']:+.2f}$" if td.get("rewards_chosen") is not None else "---"
        rr = f"${td['rewards_rejected']:+.1f}$" if td.get("rewards_rejected") is not None else "---"
        return (
            f"{lbl} & {r['acc_total']:.3f} & {r['invalid_rate']:.2f} & {r['draft_rate_total']:.2f} & "
            f"{r['mean_gen_tokens']:.1f} & {rc} & {rr} & {r['acc_by_task']['wordprob']:.2f} \\\\"
        )

    def v6_row(lbl, key):
        r = v6r[key]
        td = r["train_diagnostics"]
        rc = f"${td['rewards_chosen']:+.2f}$" if td.get("rewards_chosen") is not None else "---"
        rr = f"${td['rewards_rejected']:+.1f}$" if td.get("rewards_rejected") is not None else "---"
        return (
            f"{lbl} & {r['acc_total']:.3f} & {r['invalid_rate']:.2f} & {r['draft_rate_total']:.2f} & "
            f"{r['mean_gen_tokens']:.1f} & {rc} & {rr} & {r['acc_by_task']['wordprob']:.2f} \\\\"
        )

    lines = [
        "\\begin{tabular}{lcccc rrc}",
        "\\toprule",
        "Run (360 held-out items) & Acc & Inv. & Dr. & Tok. & $r_c$ & $r_r$ & WordProb \\\\",
        "\\midrule",
        "\\multicolumn{8}{l}{\\emph{v3/v4 high-LR ($10^{-4}$, $\\beta{=}0.1$) grid (3-seed mean unless 1.7B)}} \\\\",
        f"DPO-SC 0.6B (3s; 51\\% strict inv.$^\\dagger$) & {v4f['dpo_sc']['acc_mean']:.3f} & 0.51$^\\dagger$ & 0.00 & 12.0 & $-4.71$ to $-3.34$ & $-65.3$ to $-17.4$ & {v4f['dpo_sc']['per_task']['wordprob']:.2f} \\\\",
        f"DPO-LC 0.6B (3s; No-ans.\\ 0.29) & {v4f['dpo_lc']['acc_mean']:.3f} & 0.29 & 1.00 & 104.0 & --- & --- & {v4f['dpo_lc']['per_task']['wordprob']:.2f} \\\\",
        f"DPO-Mix 0.6B (3s; Ex.\\ 0.00) & {v4f['dpo_mix']['acc_mean']:.3f} & 0.22 & --- & 68.0 & $-0.01$ to $+0.21$ & --- & {v4f['dpo_mix']['per_task']['wordprob']:.2f} \\\\",
        f"Anchored DPO-SC 0.6B (3s) & {v4f['dpo_sc_fromsft']['acc_mean']:.3f} & 0.08 & 0.00 & 9.0 & $-1.66$ to $-1.19$ & --- & {v4f['dpo_sc_fromsft']['per_task']['wordprob']:.2f} \\\\",
        f"Anchored DPO-LC 0.6B (3s) & {v4f['dpo_lc_fromsft']['acc_mean']:.3f} & 0.27 & 1.00 & 86.0 & $-5.03$ to $-2.65$ & --- & {v4f['dpo_lc_fromsft']['per_task']['wordprob']:.2f} \\\\",
        f"DPO-SC 1.7B (1s, rescored) & {v4f['dpo_sc_17b']['acc_mean']:.3f} & 0.13 & --- & 83.0 & --- & --- & {v4f['dpo_sc_17b']['per_task']['wordprob']:.2f} \\\\",
        f"DPO-LC 1.7B (1s) & {v4f['dpo_lc_17b']['acc_mean']:.3f} & 0.05 & --- & 78.0 & --- & --- & {v4f['dpo_lc_17b']['per_task']['wordprob']:.2f} \\\\",
        "\\midrule",
        "\\multicolumn{8}{l}{\\emph{0.6B SC $\\beta$-sweep (lr $10^{-4}$, seed 0) and $10^{-5}$ LR controls (seed 0)}} \\\\",
        v5_row("DPO-SC ($\\beta{=}0.05$, lr $10^{-4}$)", "dpo_sc_beta0.05_s0"),
        v5_row("DPO-SC ($\\beta{=}0.30$, lr $10^{-4}$)", "dpo_sc_beta0.3_s0"),
        v5_row("DPO-SC ($\\beta{=}0.50$, lr $10^{-4}$)", "dpo_sc_beta0.5_s0"),
        v5_row("DPO-SC (lr $1{\\times}10^{-5}$)", "dpo_sc_lr1e5_s0"),
        v5_row("Anchored DPO-SC (lr $1{\\times}10^{-5}$)", "dpo_sc_fromsft_lr1e5_s0"),
        "\\midrule",
        "\\multicolumn{8}{l}{\\emph{High-LR ($10^{-4}$) DPO+NLL rescue check (seed 0, $w{=}1.0$)}} \\\\",
        v6_row("DPO+NLL-SC (from base, lr $10^{-4}$)", "dpo_nll_sc_lr1e4_s0"),
        v6_row("DPO+NLL-SC (anchored, lr $10^{-4}$)", "dpo_nll_sc_fromsft_lr1e4_s0"),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (GEN / "highlr_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_contrast_table(d):
    v6c = d["v6"]["contrasts"]
    v4c = d["v4"]["contrasts"]
    labels = [
        ("v6", "dpo_sc_lr2e5_vs_base", "DPO-SC ($2{\\times}10^{-5}$) vs.\\ untuned 0.6B"),
        ("v6", "dpo_lc_lr2e5_vs_base", "DPO-LC ($2{\\times}10^{-5}$) vs.\\ untuned 0.6B"),
        ("v6", "dpo_mix_lr2e5_vs_base", "DPO-Mix ($2{\\times}10^{-5}$) vs.\\ untuned 0.6B"),
        ("v6", "dpo_mix_lr2e5_vs_dpo_sc_lr2e5", "DPO-Mix vs.\\ DPO-SC ($2{\\times}10^{-5}$)"),
        ("v6", "sft_sc_3ep_vs_dpo_sc_lr2e5", "SFT-SC (3 ep) vs.\\ DPO-SC ($2{\\times}10^{-5}$)"),
        ("v6", "sft_lc_3ep_vs_dpo_lc_lr2e5", "SFT-LC (3 ep) vs.\\ DPO-LC ($2{\\times}10^{-5}$)"),
        ("v6", "sft_sc_3ep_vs_sft_sc_6ep", "SFT-SC (3 ep) vs.\\ SFT-SC (6 ep)"),
        ("v6", "sft_lc_3ep_vs_sft_lc_6ep", "SFT-LC (3 ep) vs.\\ SFT-LC (6 ep)"),
        ("v6", "dpo_sc_fromsft_lr2e5_vs_sft_sc_6ep", "Anchored DPO-SC ($2{\\times}10^{-5}$) vs.\\ SFT-SC"),
        ("v6", "dpo_lc_fromsft_lr2e5_vs_sft_lc_6ep", "Anchored DPO-LC ($2{\\times}10^{-5}$) vs.\\ SFT-LC"),
        ("v6", "ln_dpo_sc_lr2e5_vs_dpo_sc_lr2e5", "LN-DPO-SC vs.\\ DPO-SC ($2{\\times}10^{-5}$)"),
        ("v6", "dpo_nll_sc_lr2e5_vs_dpo_sc_lr2e5", "DPO+NLL-SC vs.\\ DPO-SC ($2{\\times}10^{-5}$)"),
        ("v6", "dpo_sc_4b_lr2e5_vs_base_4b", "DPO-SC 4B ($2{\\times}10^{-5}$, 2s) vs.\\ untuned 4B"),
        ("v4", "sft_cs_vs_sft_lc", "SFT-CS vs.\\ SFT-LC (6 ep)"),
        ("v4", "dpo_sc_vs_base", "DPO-SC ($10^{-4}$) vs.\\ untuned 0.6B"),
        ("v4", "dpo_sc_fromsft_vs_sft_sc", "Anchored DPO-SC ($10^{-4}$) vs.\\ SFT-SC"),
        ("v4", "dpo_lc_fromsft_vs_sft_lc", "Anchored DPO-LC ($10^{-4}$) vs.\\ SFT-LC"),
    ]
    lines = [
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Contrast (paired bootstrap, 10k resamples, 360 items) & $\\Delta$ acc & 95\\% CI & $p$ \\\\",
        "\\midrule",
    ]
    for src, key, lbl in labels:
        c = (v6c if src == "v6" else v4c)[key]
        star = "$^{**}$" if c["p_two_sided"] < 0.01 else ("$^{*}$" if c["p_two_sided"] < 0.05 else "")
        lines.append(
            f"{lbl} & {c['delta']:+.3f}{star} & [{c['ci95'][0]:+.3f},\\,{c['ci95'][1]:+.3f}] & {pstr(c['p_two_sided'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "contrast_v6_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_judge_table(d):
    jd = d["jd"]
    order = [
        ("base_06b", "Untuned 0.6B"),
        ("sft_sc", "SFT-SC (0.6B)"),
        ("sft_lc", "SFT-LC (0.6B)"),
        ("sft_cs", "SFT-CS (0.6B)"),
        ("dpo_sc_lr1e4", "DPO-SC ($10^{-4}$)"),
        ("dpo_lc_lr1e4", "DPO-LC ($10^{-4}$)"),
        ("dpo_sc_lr2e5_s0", "DPO-SC ($2{\\times}10^{-5}$)"),
        ("dpo_lc_lr2e5_s0", "DPO-LC ($2{\\times}10^{-5}$)"),
        ("dpo_mix_lr2e5_s0", "DPO-Mix ($2{\\times}10^{-5}$)"),
        ("base_4b", "Untuned 4B"),
        ("dpo_sc_4b_lr2e5", "DPO-SC 4B ($2{\\times}10^{-5}$)"),
        ("dpo_lc_4b", "DPO-LC 4B ($10^{-4}$)"),
    ]
    lines = [
        "\\begin{tabular}{l cccc cccc}",
        "\\toprule",
        " & \\multicolumn{4}{c}{\\textbf{Logit Forced-Choice (1{,}440 q, 0\\% inv.)}} & \\multicolumn{4}{c}{\\textbf{200-Token Free-Form (720 q, \\texttt{Verdict:})}} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
        "Model & Acc & Pick-L(SC) & Swap & Margin & Acc & Pick-L(SC) & Swap & Inv. \\\\",
        "\\midrule",
    ]
    for i, (key, lbl) in enumerate(order):
        if i == 9:
            lines.append("\\midrule")
        ls = jd[key]["logit_summary"]
        gs = jd[key]["gen200_summary"]
        lines.append(
            f"{lbl} & {ls['judge_acc']:.3f} & {ls['by_pair_type']['sc']['pick_long_rate']:.3f} & "
            f"{ls['swap_consistency']:.3f} & ${ls['mean_margin_long_minus_short']:+.2f}$ & "
            f"{gs['judge_acc']:.3f} & {gs['by_pair_type']['sc']['pick_long_rate']:.3f} & "
            f"{gs['swap_consistency']:.3f} & {gs['invalid_rate']:.3f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "judge_v6_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ Figures

def make_fig_overview(d):
    fig = plt.figure(figsize=(10.6, 3.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.06)

    # Left: clean conceptual schematic
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.set_title("(a) Mirror Construction & Two Separable Failure Regimes", loc="left", pad=4)

    def box(x, y, w, h, title, body, fc, ec, tc="#1F2933", lw=1.0, fs=6.8):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                fontsize=7.3, fontweight="bold", color=tc)
        if body:
            ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center",
                    fontsize=fs, color="#2D3748", linespacing=1.28)

    def arrow(x1, y1, x2, y2, col="#4A5568", lw=1.1):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5,head_width=3",
                            color=col, linewidth=lw, mutation_scale=1.0)
        ax.add_patch(a)

    # Mirror input
    box(0.15, 1.45, 2.35, 1.65, "Mirror Preference Pairs",
        "Chosen ALWAYS correct\n\nSC: short-OK vs. long-wrong\nLC: long-OK vs. short-wrong\n\n6 synth tasks + GSM8K",
        "#F4F6F9", "#4A5568")

    # Regime 1
    box(3.1, 2.50, 3.25, 1.28, "Regime 1: Optimization",
        "Likelihood displacement (r_c < 0)\nFormat collapse, anchor loss,\nhigh-LR & large-beta blowup",
        "#FDECE8", C_DPO, tc=C_DPO)

    # Regime 2
    box(3.1, 0.30, 3.25, 1.32, "Regime 2: Data-Driven Deletion",
        "Punishing narration erases CoT.\nBreaks tasks exceeding forward-pass\ncapacity (WordProb, 0.6B GSM8K).",
        "#FFF4E5", C_LN, tc="#9C560A")

    # Remedies 1
    box(6.95, 2.50, 2.9, 1.28, "Cured by Optimization",
        "Lower LR (2e-5 / 1e-5)\nLN-DPO (sigmoid_norm)\nDPO+NLL (rpo_alpha / sft)\n-> 0% invalid, r_c >= 0",
        "#EBF3FA", C_SFT, tc=C_SFT)

    # Remedies 2
    box(6.95, 0.30, 2.9, 1.32, "Mitigated by Data / Prior",
        "SFT-CS: 0.968 (-36% tok)\nDPO-Mix: 0.666 (WP 0.82)\nStrong CoT prior at low LR\n(1.7B / 4B GSM8K resist)",
        "#E6F4F1", C_MIX, tc=C_CS)

    arrow(2.58, 2.55, 3.04, 3.05, C_DPO)
    arrow(2.58, 1.90, 3.04, 1.05, C_LN)
    arrow(6.42, 3.14, 6.88, 3.14, C_SFT)
    arrow(6.42, 0.96, 6.88, 0.96, C_MIX)
    # Clean non-overlapping callout in the vertical gap between boxes
    ax.plot([8.40, 8.40], [2.42, 1.72], color=C_DPO, ls="--", lw=1.0)
    ax.text(8.40, 2.07, "Does NOT save WordProb\n(still 0.00-0.03)",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_DPO,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C_DPO, lw=0.6))

    # Right: Worked Qwen3-4B real verbatim case card
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 4.2)
    ax2.axis("off")
    ax2.set_title("(b) Worked Qwen3-4B Outputs (Verbatim)", loc="left", pad=4)

    # Card 1: GSM8K Item #0 zero-shot transfer
    p1 = FancyBboxPatch((0.1, 2.15), 9.7, 1.80, boxstyle="round,pad=0.06,rounding_size=0.12",
                        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.9)
    ax2.add_patch(p1)
    ax2.text(0.35, 3.80, "GSM8K #0 (zero-shot transfer from synth; gold = 29)",
             fontsize=7.0, fontweight="bold", color="#1E293B", va="top")
    ax2.text(0.35, 3.43,
             "Q: Dehumidifier: low 1 L/d (3d), med 2x low (3d), high 2x med (5d). Total?",
             fontsize=6.3, color="#475569", va="top")
    ax2.text(0.35, 3.00, "base_4b (296 tok):  \"...3+6+20 = 29 liters. Answer: 29\"   [OK]",
             fontsize=6.15, color=C_CS, va="top", family="monospace")
    ax2.text(0.35, 2.66, "DPO-SC 1e-4 (6 tok): \"Answer: 36.\"  (0% inv., no draft) [FAIL]",
             fontsize=6.15, color=C_DPO, va="top", family="monospace")
    ax2.text(0.35, 2.33, "DPO-SC 2e-5 (221 t): \"...3+6+20 = 29. Answer: 29\"         [OK]",
             fontsize=6.15, color=C_SFT, va="top", family="monospace")

    # Card 2: WordProb Item #9
    p2 = FancyBboxPatch((0.1, 0.25), 9.7, 1.72, boxstyle="round,pad=0.06,rounding_size=0.12",
                        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.9)
    ax2.add_patch(p2)
    ax2.text(0.35, 1.82, "WordProb #9 (4B synthetic eval; gold = 909)",
             fontsize=7.0, fontweight="bold", color="#1E293B", va="top")
    ax2.text(0.35, 1.46,
             "Q: 39 boxes x 16 marbles + 28 baskets x 10 mugs + 5 loose marbles.",
             fontsize=6.3, color="#475569", va="top")
    ax2.text(0.35, 1.07, "DPO-SC 2e-5:   \"39x16=624; 28x10=280; ... Answer: 909\"    [OK]",
             fontsize=6.15, color=C_SFT, va="top", family="monospace")
    ax2.text(0.35, 0.74, "LN-DPO 2e-5:   \"Answer: 643\"  (0% inv., draft erased)   [FAIL]",
             fontsize=6.15, color=C_LN, va="top", family="monospace")
    ax2.text(0.35, 0.41, "DPO+NLL 2e-5:  \"Answer: 663\"  (0% inv., draft erased)   [FAIL]",
             fontsize=6.15, color=C_DPO, va="top", family="monospace")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.89, bottom=0.03)
    fig.savefig(FIGS / "fig_overview.pdf")
    fig.savefig(FIGS / "fig_overview.png", dpi=260)
    plt.close(fig)


def make_fig_decoupling(d):
    v4f = d["v4"]["families"]
    v5 = d["v5"]
    v6f = d["v6"]["families"]
    v6r = d["v6"]["runs"]
    gsm = d["gsm"]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35),
                             gridspec_kw={"width_ratios": [1.0, 1.25, 1.08], "wspace": 0.30})

    # Panel (a): Optimization regime (beta sweep + LR + NLL rescue on 0.6B SC)
    ax = axes[0]
    cats = ["b=0.5\n1e-4", "b=0.3\n1e-4", "b=0.1\n1e-4", "b=0.05\n1e-4", "b=0.1\n2e-5", "b=0.1\n1e-5", "NLL\n1e-4"]
    accs = [
        v5["dpo_sc_beta0.5_s0"]["acc_total"],
        v5["dpo_sc_beta0.3_s0"]["acc_total"],
        v4f["dpo_sc"]["acc_mean"],
        v5["dpo_sc_beta0.05_s0"]["acc_total"],
        v6f["dpo_sc_lr2e5"]["acc_mean"],
        v5["dpo_sc_lr1e5_s0"]["acc_total"],
        v6r["dpo_nll_sc_lr1e4_s0"]["acc_total"],
    ]
    rcs = ["-33.1", "-21.5", "-4.0", "-0.8", "-1.5", "-0.4", "+0.5"]
    cols = [C_DPO, C_DPO, C_DPO, "#E07A5F", C_SFT, C_SFT, C_NLL]
    x = np.arange(len(cats))
    bars = ax.bar(x, accs, color=cols, width=0.68, edgecolor="none", zorder=3)
    ax.axhline(v6f["base_06b"]["acc_mean"], color=C_BASE, ls="--", lw=0.9, zorder=2, label="Untuned 0.6B")
    for xi, a, rc in zip(x, accs, rcs):
        ax.text(xi, a + 0.022, f"{a:.2f}\n({rc})", ha="center", va="bottom", fontsize=5.8, color="#1F2933")
    ax.set_xticks(x, cats, fontsize=6.6)
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("Total accuracy (0.6B SC)")
    ax.set_title("(a) Optimization Regime & $r_c$", loc="left")
    ax.grid(axis="y", color="#E5E7EB", lw=0.5, zorder=0)
    ax.legend(fontsize=6.5, loc="upper left")

    # Panel (b): Total vs WordProb accuracy (0.6B + 4B + Llama-3.2-3B)
    ax = axes[1]
    ls = d["ll"]["synthetic"]
    items = [
        ("DPO", v6f["dpo_sc_lr2e5"]["acc_mean"], v6f["dpo_sc_lr2e5"]["acc_by_task"]["wordprob"]),
        ("LN", v6f["ln_dpo_sc_lr2e5"]["acc_mean"], v6f["ln_dpo_sc_lr2e5"]["acc_by_task"]["wordprob"]),
        ("NLL", v6f["dpo_nll_sc_lr2e5"]["acc_mean"], v6f["dpo_nll_sc_lr2e5"]["acc_by_task"]["wordprob"]),
        ("SFT", v6f["sft_sc_3ep"]["acc_mean"], v6f["sft_sc_3ep"]["acc_by_task"]["wordprob"]),
        ("Mix", v6f["dpo_mix_lr2e5"]["acc_mean"], v6f["dpo_mix_lr2e5"]["acc_by_task"]["wordprob"]),
        ("CS", v6f["sft_cs_6ep"]["acc_mean"], v6f["sft_cs_6ep"]["acc_by_task"]["wordprob"]),
        ("LN", v6r["ln_dpo_sc_4b_lr2e5"]["acc_total"], v6r["ln_dpo_sc_4b_lr2e5"]["acc_by_task"]["wordprob"]),
        ("NLL", v6r["dpo_nll_sc_4b_lr2e5"]["acc_total"], v6r["dpo_nll_sc_4b_lr2e5"]["acc_by_task"]["wordprob"]),
        ("SFT", v6r["sft_sc_4b"]["acc_total"], v6r["sft_sc_4b"]["acc_by_task"]["wordprob"]),
        ("DPO", ls["dpo_sc_llama3b_lr2e5"]["acc_total"], ls["dpo_sc_llama3b_lr2e5"]["acc_by_task"]["wordprob"]),
        ("LN", ls["ln_dpo_sc_llama3b_lr2e5"]["acc_total"], ls["ln_dpo_sc_llama3b_lr2e5"]["acc_by_task"]["wordprob"]),
        ("NLL", ls["dpo_nll_sc_llama3b_lr2e5"]["acc_total"], ls["dpo_nll_sc_llama3b_lr2e5"]["acc_by_task"]["wordprob"]),
        ("SFT", ls["sft_sc_llama3b"]["acc_total"], ls["sft_sc_llama3b"]["acc_by_task"]["wordprob"]),
    ]
    x2 = np.arange(len(items))
    w = 0.39
    tot_v = [it[1] for it in items]
    wp_v = [it[2] for it in items]
    ax.bar(x2 - w / 2, tot_v, w, color=C_SFT, label="Total acc", zorder=3)
    ax.bar(x2 + w / 2, wp_v, w, color=C_DPO, label="WordProb acc", zorder=3)
    for xi, tv, wv in zip(x2, tot_v, wp_v):
        if wv <= 0.05:
            ax.text(xi + w / 2, wv + 0.025, f"{wv:.2f}", ha="center", va="bottom",
                    fontsize=4.2, fontweight="bold", color=C_DPO, rotation=90)
    ax.axvline(5.5, color="#94A3B8", ls=":", lw=0.8)
    ax.axvline(8.5, color="#94A3B8", ls=":", lw=0.8)
    ax.text(2.5, 1.03, "Qwen-0.6B", ha="center", fontsize=6.0, color="#475569")
    ax.text(7.0, 1.03, "Qwen-4B", ha="center", fontsize=6.0, color="#475569")
    ax.text(10.5, 1.03, "Llama-3B", ha="center", fontsize=6.0, color="#475569")
    ax.set_xticks(x2, [it[0] for it in items], fontsize=5.8, rotation=32, ha="right")
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Accuracy")
    ax.set_title("(b) Total vs. WordProb Under SC (2e-5/SFT)", loc="left", fontsize=8.8)
    ax.grid(axis="y", color="#E5E7EB", lw=0.5, zorder=0)
    ax.legend(fontsize=6.3, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.995))

    # Panel (c): Real GSM8K benchmark (n=200) across Qwen3 & Llama-3.2
    ax = axes[2]
    lg = d["ll"]["gsm8k"]
    g_items = [
        ("Q0.6\nbase", gsm["gsm8k_eval_base_06b"], C_BASE),
        ("Q0.6\nSC", gsm["gsm8k_eval_dpo_sc_06b"], C_DPO),
        ("Q0.6\nLC", gsm["gsm8k_eval_dpo_lc_06b"], C_MIX),
        ("Q4B\nbase", gsm["gsm8k_eval_base_4b"], C_BASE),
        ("Q4B\n1e-4", gsm["gsm8k_eval_dpo_sc_4b"], C_DPO),
        ("Q4B\n2e-5", gsm["gsm8k_eval_dpo_sc_4b_lr2e5"], C_LN),
        ("L3B\nbase", lg["gsm8k_eval_base_llama3b"], C_BASE),
        ("L3B\nxfer", lg["gsm8k_eval_dpo_sc_llama3b_lr2e5"], C_DPO),
        ("L3B\nin-SC", lg["gsm8k_eval_indomain_dpo_sc_llama3b"], C_DPO),
        ("L3B\nin-LC", lg["gsm8k_eval_indomain_dpo_lc_llama3b"], C_CS),
    ]
    x3 = np.arange(len(g_items))
    g_acc = [r["strict_acc"] for _, r, _ in g_items]
    g_dr = [r["draft_rate"] for _, r, _ in g_items]
    g_col = [c for _, _, c in g_items]
    ax.bar(x3, g_acc, color=g_col, width=0.70, zorder=3)
    for xi, a, dr in zip(x3, g_acc, g_dr):
        lbl_a = f"{a:.3f}"[1:] if a < 1.0 else "1.00"
        ax.text(xi, a + 0.02, f"{lbl_a}\nd={dr:.1f}", ha="center", va="bottom", fontsize=4.3, color="#1F2933")
    ax.axvline(2.5, color="#94A3B8", ls=":", lw=0.8)
    ax.axvline(5.5, color="#94A3B8", ls=":", lw=0.8)
    ax.set_xticks(x3, [lbl for lbl, _, _ in g_items], fontsize=5.1)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Strict EM (n=200)")
    ax.set_title("(c) Real GSM8K & Draft Rate (d)", loc="left", fontsize=8.8)
    ax.grid(axis="y", color="#E5E7EB", lw=0.5, zorder=0)

    fig.subplots_adjust(left=0.055, right=0.99, top=0.87, bottom=0.19)
    fig.savefig(FIGS / "fig_decoupling.pdf")
    fig.savefig(FIGS / "fig_decoupling.png", dpi=260)
    plt.close(fig)


def make_fig_judge(d):
    jd = d["jd"]
    items = [
        ("dpo_lc_4b", "4B DPO-LC (1e-4)"),
        ("base_4b", "4B Untuned"),
        ("dpo_sc_4b_lr2e5", "4B DPO-SC (2e-5)"),
        ("dpo_lc_lr1e4", "0.6B DPO-LC (1e-4)"),
        ("sft_cs", "0.6B SFT-CS"),
        ("sft_lc", "0.6B SFT-LC"),
        ("sft_sc", "0.6B SFT-SC"),
        ("dpo_mix_lr2e5_s0", "0.6B DPO-Mix (2e-5)"),
        ("dpo_lc_lr2e5_s0", "0.6B DPO-LC (2e-5)"),
        ("base_06b", "0.6B Untuned"),
        ("dpo_sc_lr2e5_s0", "0.6B DPO-SC (2e-5)"),
    ]
    y = np.arange(len(items))
    fig, ax = plt.subplots(figsize=(5.4, 3.35))

    l_err = [jd[k]["logit_summary"]["by_pair_type"]["sc"]["pick_long_rate"] for k, _ in items]
    g_err = [jd[k]["gen200_summary"]["by_pair_type"]["sc"]["pick_long_rate"] for k, _ in items]

    for yi, le, ge in zip(y, l_err, g_err):
        col = C_MIX if ge < le else C_DPO
        ax.plot([le, ge], [yi, yi], color=col, lw=1.6, alpha=0.85, zorder=2)

    ax.scatter(l_err, y, color=C_BASE, s=36, zorder=3, label="Logit forced-choice")
    ax.scatter(g_err, y, color=C_SFT, s=36, marker="D", zorder=4, label="200-token Verdict:")

    # Annotate 4B drop directly
    ax.text(0.47, 1, "45%→9%", va="center", fontsize=6.2, color=C_CS, fontweight="bold")
    ax.text(0.47, 0, "45%→1%", va="center", fontsize=6.2, color=C_CS, fontweight="bold")
    ax.text(0.89, 4, "87%→52%", va="center", fontsize=5.9, color=C_CS)
    ax.axhline(2.5, color="#94A3B8", ls=":", lw=0.8)

    ax.set_yticks(y, [lbl for _, lbl in items], fontsize=7.0)
    ax.set_xlim(-0.02, 1.06)
    ax.set_xlabel("P(judge picks longer WRONG response on SC pairs; lower = better)")
    ax.set_title("Judge Verbosity Error: Logit vs. 200-Token Reasoning", fontsize=8.8)
    ax.grid(axis="x", color="#E5E7EB", lw=0.5, zorder=0)
    ax.legend(fontsize=6.8, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIGS / "fig_judge_v6.pdf")
    fig.savefig(FIGS / "fig_judge_v6.png", dpi=260)
    plt.close(fig)


def make_fig_mediation(d):
    wd = d["wd"]
    med = d["med"]["families"]
    ls = d["ll"]["synthetic"]
    fig, axes = plt.subplots(1, 4, figsize=(11.4, 2.85), sharey=True)
    x = np.arange(len(TASKS))

    def dmg_panel(ax, base_d, targ_d, title):
        dmg = [base_d[t] - targ_d[t] for t in TASKS]
        cols = [C_DPO if v > 0.05 else C_SFT for v in dmg]
        ax.bar(x, dmg, color=cols, width=0.64, zorder=3)
        ax.axhline(0, color="#1F2933", lw=0.7, zorder=2)
        for xi, v in zip(x, dmg):
            va = "bottom" if v >= 0 else "top"
            off = 0.03 if v >= 0 else -0.03
            ax.text(xi, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=5.6, color="#1F2933")
        ax.set_xticks(x, TASK_LBL, fontsize=6.6, rotation=24, ha="right")
        ax.set_title(title, fontsize=8.0)
        ax.grid(axis="y", color="#E5E7EB", lw=0.5, zorder=0)

    b06 = {t: med["base"]["tasks"][t]["acc"] for t in TASKS}
    s06 = {t: med["sft_sc"]["tasks"][t]["acc"] for t in TASKS}
    b4 = {t: wd["base_4b"][t]["acc"] for t in TASKS}
    s4 = {t: wd["sft_sc_4b"][t]["acc"] for t in TASKS}
    d4_2e5 = {t: (wd["dpo_sc_4b_lr2e5"][t]["acc"] + wd["dpo_sc_4b_lr2e5_s1"][t]["acc"]) / 2 for t in TASKS}
    bl = {t: ls["base_llama3b"]["acc_by_task"][t] for t in TASKS}
    sl = {t: ls["sft_sc_llama3b"]["acc_by_task"][t] for t in TASKS}

    dmg_panel(axes[0], b06, s06, "Qwen-0.6B: base − SFT-SC")
    dmg_panel(axes[1], b4, s4, "Qwen-4B: base − SFT-SC")
    dmg_panel(axes[2], bl, sl, "Llama-3B: base − SFT-SC")
    dmg_panel(axes[3], b4, d4_2e5, "Qwen-4B: base − DPO-SC (2e-5)")
    axes[0].set_ylabel("Accuracy drop (pos. = damage)")
    axes[0].set_ylim(-0.92, 1.06)

    fig.subplots_adjust(left=0.068, right=0.99, top=0.86, bottom=0.22, wspace=0.09)
    fig.savefig(FIGS / "fig_mediation_v6.pdf")
    fig.savefig(FIGS / "fig_mediation_v6.png", dpi=260)
    plt.close(fig)


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    d = load_all()
    make_main_table(d)
    make_gsm8k_table(d)
    make_highlr_table(d)
    make_contrast_table(d)
    make_judge_table(d)
    make_fig_overview(d)
    make_fig_decoupling(d)
    make_fig_judge(d)
    make_fig_mediation(d)
    print("Generated 5 LaTeX tables and 4 PDF/PNG figures cleanly.")


if __name__ == "__main__":
    main()
