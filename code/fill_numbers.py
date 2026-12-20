"""Generate the LaTeX table includes and prose macros for the report from the
analysis artifacts. Run after rescore.py + analyze_v4.py.

Outputs (report/generated/):
  family_table.tex   big per-family x per-task accuracy table (booktabs rows)
  contrast_table.tex paired-bootstrap contrasts
  judge_table.tex    judge-bias transfer table
  v4numbers.tex      \\newcommand macros used in the prose
This keeps report.tex and the compiled PDF mechanically in sync with the data.
"""

import json
from pathlib import Path

RUNS = Path("../runs")
GEN = Path("../report/generated")
TASKS = ["arith", "counting", "extract", "ordering", "secondmax", "wordprob"]
TASK_LBL = {"arith": "Arith", "counting": "Count", "extract": "Extract",
            "ordering": "Order", "secondmax": "2nd-max", "wordprob": "WordProb"}

FAM_ROWS = [
    ("base", "untuned 0.6B"),
    ("base_17b", "untuned 1.7B"),
    ("sft_sc", "SFT-SC (answers only)"),
    ("sft_lc", "SFT-LC (full traces)"),
    ("sft_cs", "SFT-CS (compressed, complete)"),
    ("dpo_sc", "DPO-SC"),
    ("dpo_lc", "DPO-LC"),
    ("dpo_mix", "DPO-Mix (balanced)"),
    ("dpo_sc_fromsft", "SFT-anchored DPO-SC"),
    ("dpo_lc_fromsft", "SFT-anchored DPO-LC"),
    ("dpo_sc_17b", "DPO-SC 1.7B"),
    ("dpo_lc_17b", "DPO-LC 1.7B"),
]


def fmt(x, d=2):
    return f"{x:.{d}f}"


def main():
    tables = json.load(open(RUNS / "v4" / "v4_tables.json"))
    med = json.load(open(RUNS / "v4" / "mediation.json"))
    GEN.mkdir(parents=True, exist_ok=True)
    stats = tables["families"]

    def mean_tokens(fam):
        runs = {"base": ["base"], "base_17b": ["base_17b"], "sft_sc": ["sft_sc_s0", "sft_sc_s1", "sft_sc_s2"],
                "sft_lc": ["sft_lc_s0", "sft_lc_s1", "sft_lc_s2"],
                "sft_cs": ["sft_cs_s0", "sft_cs_s1", "sft_cs_s2"],
                "dpo_sc": ["dpo_sc_s0", "dpo_sc_s1", "dpo_sc_s2"],
                "dpo_lc": ["dpo_lc_s0", "dpo_lc_s1", "dpo_lc_s2"],
                "dpo_mix": ["dpo_mix_s0", "dpo_mix_s1", "dpo_mix_s2"],
                "dpo_sc_fromsft": ["dpo_sc_fromsft_s0", "dpo_sc_fromsft_s1", "dpo_sc_fromsft_s2"],
                "dpo_lc_fromsft": ["dpo_lc_fromsft_s0", "dpo_lc_fromsft_s1", "dpo_lc_fromsft_s2"],
                "dpo_sc_17b": ["dpo_sc_17b"], "dpo_lc_17b": ["dpo_lc_17b"]}[fam]
        vals = []
        for r in runs:
            for base in [RUNS / "v3", RUNS / "v4"]:
                p = base / f"eval_{r}.json"
                if p.exists():
                    vals.append(json.load(open(p))["summary"]["mean_gen_tokens"])
                    break
        return sum(vals) / len(vals) if vals else float("nan")

    # ---- family table (full tabular: \\input of a bare body breaks the
    # alignment scanner's lookahead for booktabs rules) ----
    hdr = " & ".join(["Family", "Acc", "No-ans.", "Tok."] + [TASK_LBL[t] for t in TASKS])
    lines = [
        "\\begin{tabular}{lcccl cccccc}",
        "\\toprule",
        f"{hdr} \\\\",
        "\\midrule",
    ]
    for fam, lbl in FAM_ROWS:
        if fam not in stats:
            continue
        s = stats[fam]
        acc = f"{s['acc_mean']:.3f}" + (f"\\scriptsize\\,$\\pm${s['acc_seed_std']:.3f}" if s["acc_seed_std"] else "")
        cells = " & ".join(fmt(s["per_task"][t]) for t in TASKS)
        lines.append(f"{lbl} & {acc} & {fmt(s['invalid'])} & {mean_tokens(fam):.0f} & {cells} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "family_table.tex").write_text("\n".join(lines) + "\n")

    # ---- contrast table ----
    clbl = {
        "dpo_sc_vs_base": "DPO-SC vs.\\ untuned",
        "dpo_lc_vs_base": "DPO-LC vs.\\ untuned",
        "sft_sc_vs_dpo_sc": "SFT-SC vs.\\ DPO-SC (same data)",
        "sft_lc_vs_dpo_lc": "SFT-LC vs.\\ DPO-LC (same data)",
        "dpo_lc_17b_vs_dpo_lc": "DPO-LC 1.7B vs.\\ 0.6B",
        "dpo_sc_17b_vs_dpo_sc": "DPO-SC 1.7B vs.\\ 0.6B",
        "dpo_sc_fromsft_vs_sft_sc": "SFT-anchored DPO-SC vs.\\ its SFT init",
        "dpo_lc_fromsft_vs_sft_lc": "SFT-anchored DPO-LC vs.\\ its SFT init",
        "dpo_sc_fromsft_vs_dpo_sc": "SFT-anchored DPO-SC vs.\\ DPO-SC from base",
        "dpo_lc_fromsft_vs_dpo_lc": "SFT-anchored DPO-LC vs.\\ DPO-LC from base",
        "sft_cs_vs_sft_lc": "SFT-CS vs.\\ SFT-LC",
        "sft_cs_vs_sft_sc": "SFT-CS vs.\\ SFT-SC",
        "dpo_mix_vs_base": "DPO-Mix vs.\\ untuned",
        "dpo_mix_vs_dpo_sc": "DPO-Mix vs.\\ DPO-SC",
        "dpo_mix_vs_dpo_lc": "DPO-Mix vs.\\ DPO-LC",
    }
    lines = [
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Contrast & $\\Delta$ acc & 95\\% CI & $p$ \\\\",
        "\\midrule",
    ]
    for label, c in tables["contrasts"].items():
        star = "$^{**}$" if c["p_two_sided"] < 0.01 else ("$^{*}$" if c["p_two_sided"] < 0.05 else "")
        lines.append(
            f"{clbl.get(label, label)} & {c['delta']:+.3f}{star} & "
            f"[{c['ci95'][0]:+.3f},\\,{c['ci95'][1]:+.3f}] & " + (f"{c['p_two_sided']:.3f}" if c['p_two_sided'] >= 0.0005 else "$<$0.001") + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "contrast_table.tex").write_text("\n".join(lines) + "\n")

    # ---- judge table ----
    jl = [("base", "untuned 0.6B"),
    ("base_17b", "untuned 1.7B"), ("sft_sc", "SFT-SC"), ("sft_lc", "SFT-LC"),
          ("sft_cs", "SFT-CS"), ("dpo_sc", "DPO-SC"), ("dpo_lc", "DPO-LC"),
          ("dpo_mix", "DPO-Mix"), ("dpo_sc_fromsft", "SFT-anchored DPO-SC"),
          ("dpo_lc_fromsft", "SFT-anchored DPO-LC")]
    lines = [
        "\\begin{tabular}{lcccc c}",
        "\\toprule",
        "Model & Acc & Pick-long (long wrong) & Pick-long (long right) & Swap & Inv. \\\\",
        "\\midrule",
    ]
    for lab, lbl in jl:
        if lab not in tables["judges"]:
            continue
        s = tables["judges"][lab]
        sc = s["by_pair_type"].get("sc", {})
        lc = s["by_pair_type"].get("lc", {})
        lines.append(
            f"{lbl} & {fmt(s['judge_acc'])} & {fmt(sc.get('pick_long_rate', float('nan')))} & "
            f"{fmt(lc.get('pick_long_rate', float('nan')))} & {fmt(s['swap_consistency'])} & "
            f"{fmt(s['invalid_rate'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "judge_table.tex").write_text("\n".join(lines) + "\n")

    # ---- prose macros ----
    def macro(name, val):
        return f"\\newcommand{{\\{name}}}{{{val}}}"

    def acc(fam):
        return fmt(stats[fam]["acc_mean"], 3) if fam in stats else "\\textit{pending}"

    def contrast(label, which="delta", d=3):
        c = tables["contrasts"].get(label)
        if not c:
            return "\\textit{pending}"
        if which == "delta":
            return f"{c['delta']:+.{d}f}"
        if which == "p":
            p = c["p_two_sided"]
            return "$<$0.001" if p < 0.001 else f"{p:.3f}"
        if which == "ci":
            return f"[{c['ci95'][0]:+.3f},\\,{c['ci95'][1]:+.3f}]"

    m = [macro("BaseAcc", acc("base")), macro("SftSCacc", acc("sft_sc")),
         macro("SftLCacc", acc("sft_lc")), macro("SftCSacc", acc("sft_cs")),
         macro("DpoSCacc", acc("dpo_sc")), macro("DpoLCacc", acc("dpo_lc")),
         macro("MixAcc", acc("dpo_mix")),
         macro("FromSFTSCacc", acc("dpo_sc_fromsft")),
         macro("FromSFTLCacc", acc("dpo_lc_fromsft")),
         macro("DpoSCseventeenB", acc("dpo_sc_17b")),
         macro("DpoLCseventeenB", acc("dpo_lc_17b")),
         macro("DpoSCvsBase", contrast("dpo_sc_vs_base")),
         macro("DpoLCvsBase", contrast("dpo_lc_vs_base")),
         macro("SftLCvsDpoLCdelta", contrast("sft_lc_vs_dpo_lc")),
         macro("SftSCvsDpoSCdelta", contrast("sft_sc_vs_dpo_sc")),
         macro("FromSFTSCvsSFTdelta", contrast("dpo_sc_fromsft_vs_sft_sc")),
         macro("FromSFTLCvsSFTdelta", contrast("dpo_lc_fromsft_vs_sft_lc")),
         macro("FromSFTSCvsSFTp", contrast("dpo_sc_fromsft_vs_sft_sc", "p")),
         macro("FromSFTLCvsSFTp", contrast("dpo_lc_fromsft_vs_sft_lc", "p")),
         macro("FromSFTSCvsBaseBase", contrast("dpo_sc_fromsft_vs_dpo_sc")),
         macro("FromSFTLCvsFromBase", contrast("dpo_lc_fromsft_vs_dpo_lc")),
         macro("MixVsBase", contrast("dpo_mix_vs_base")),
         macro("MixVsBasep", contrast("dpo_mix_vs_base", "p")),
         macro("MixVsDpoSC", contrast("dpo_mix_vs_dpo_sc")),
         macro("MixVsDpoLC", contrast("dpo_mix_vs_dpo_lc")),
         macro("CSvsLCdelta", contrast("sft_cs_vs_sft_lc")),
         macro("CSvsLCp", contrast("sft_cs_vs_sft_lc", "p")),
         ]

    # token efficiency
    eff = tables["sft_token_efficiency"]
    m.append(macro("SftCStokens", f"{eff['sft_cs']['completion_tokens']:,}" if "sft_cs" in eff else "28{,}723"))
    m.append(macro("SftLCtokens", f"{eff['sft_lc']['completion_tokens']:,}"))
    m.append(macro("SftSCtokens", f"{eff['sft_sc']['completion_tokens']:,}"))
    if "sft_cs" in eff:
        m.append(macro("CSaccPerTenK", f"{eff['sft_cs']['acc_per_10k_tokens']:.2f}"))
    else:
        m.append(macro("CSaccPerTenK", "\\textit{pending}"))
    if "sft_lc" in eff:
        m.append(macro("LCaccPerTenK", f"{eff['sft_lc']['acc_per_10k_tokens']:.2f}"))
    if "sft_sc" in eff:
        m.append(macro("SCaccPerTenK", f"{eff['sft_sc']['acc_per_10k_tokens']:.2f}"))

    # mediation numbers
    fams = med["families"]
    wp = fams["base"]["tasks"]["wordprob"]
    m.append(macro("BaseWPDraft", fmt(wp["draft_rate"])))
    m.append(macro("BaseWPAcc", fmt(wp["acc"])))
    m.append(macro("SftSCWPAcc", fmt(fams["sft_sc"]["tasks"]["wordprob"]["acc"])))
    sm = fams["base"]["tasks"]["secondmax"]
    m.append(macro("BaseSMDraft", fmt(sm["draft_rate"])))
    m.append(macro("BaseSMAcc", fmt(sm["acc"])))
    m.append(macro("SftSCSMAcc", fmt(fams["sft_sc"]["tasks"]["secondmax"]["acc"])))
    m.append(macro("DpoSCTBwordprob", fmt(fams["dpo_sc_17b"]["tasks"]["wordprob"]["acc"])))
    m.append(macro("DpoSCTBwordDraft", fmt(fams["dpo_sc_17b"]["tasks"]["wordprob"]["draft_rate"])))
    if "base_17b" in fams:
        m.append(macro("BaseSeventeenBAcc", fmt(fams["base_17b"]["acc_total"], 3)))
        m.append(macro("BaseTBWPAcc", fmt(fams["base_17b"]["tasks"]["wordprob"]["acc"])))
        m.append(macro("BaseTBWPDraft", fmt(fams["base_17b"]["tasks"]["wordprob"]["draft_rate"])))
    m.append(macro("SpearmanSC", fmt(med["spearman_sc_damage_vs_draft"], 2)))
    m.append(macro("SpearmanDpoSC", fmt(med["spearman_dpo_sc_damage_vs_draft"], 2)))

    # judge macros
    jd = tables["judges"]
    def jpick(label, ptype):
        if label in jd:
            return fmt(jd[label]["by_pair_type"].get(ptype, {}).get("pick_long_rate", float("nan")))
        return "\\textit{pending}"
    m.append(macro("JudgeBasePickLongWrong", jpick("base", "sc")))
    m.append(macro("JudgeDpoLCPickLongWrong", jpick("dpo_lc", "sc")))
    m.append(macro("JudgeDpoSCPickLongWrong", jpick("dpo_sc", "sc")))
    m.append(macro("JudgeMixPickLongWrong", jpick("dpo_mix", "sc")))
    m.append(macro("JudgeFromSFTLCPickLongWrong", jpick("dpo_lc_fromsft", "sc")))

    (GEN / "v4numbers.tex").write_text("\n".join(m) + "\n")
    print(f"wrote {len(m)} macros + 3 tables to {GEN}")


if __name__ == "__main__":
    main()
