"""Aggregate v4 results (rescored) into tables, contrasts, and report figures.

Families (v3 rescored unless noted):
  base, sft_{sc,lc}, dpo_{sc,lc}           main v3 grid
  dpo_{sc,lc}_fromsft (v4)                 SFT-init DPO, ref = SFT (standard pipeline)
  sft_cs (v4)                              compressed-but-complete supervision
  dpo_mix (v4)                             direction-balanced pairs
  dpo_{sc,lc}_17b                          scale ladder

Outputs: ../runs/v4/v4_summary.md, v4_tables.json, and figures in ../report/figs/.
"""

import json
import random
from pathlib import Path

RUNS = Path("../runs")
V3 = RUNS / "v3" / "rescored"
V4 = RUNS / "v4" / "rescored"
OUT_MD = RUNS / "v4" / "v4_summary.md"
FIGS = Path("../report/figs")
TASKS = ["arith", "counting", "extract", "ordering", "secondmax", "wordprob"]

FAMILIES = {
    "base": (V3, ["base"]),
    "base_17b": (V3, ["base_17b"]),
    "sft_sc": (V3, ["sft_sc_s0", "sft_sc_s1", "sft_sc_s2"]),
    "sft_lc": (V3, ["sft_lc_s0", "sft_lc_s1", "sft_lc_s2"]),
    "sft_cs": (V4, ["sft_cs_s0", "sft_cs_s1", "sft_cs_s2"]),
    "dpo_sc": (V3, ["dpo_sc_s0", "dpo_sc_s1", "dpo_sc_s2"]),
    "dpo_lc": (V3, ["dpo_lc_s0", "dpo_lc_s1", "dpo_lc_s2"]),
    "dpo_mix": (V4, ["dpo_mix_s0", "dpo_mix_s1", "dpo_mix_s2"]),
    "dpo_sc_fromsft": (V4, ["dpo_sc_fromsft_s0", "dpo_sc_fromsft_s1", "dpo_sc_fromsft_s2"]),
    "dpo_lc_fromsft": (V4, ["dpo_lc_fromsft_s0", "dpo_lc_fromsft_s1", "dpo_lc_fromsft_s2"]),
    "dpo_sc_17b": (V3, ["dpo_sc_17b"]),
    "dpo_lc_17b": (V3, ["dpo_lc_17b"]),
}


def load_family(subdir, runs):
    """Per-instance correctness matrices: {run: [bool|None x 360]}."""
    per_run = {}
    for name in runs:
        p = subdir / f"eval_{name}.json"
        if not p.exists():
            return None
        recs = json.load(open(p))["records"]
        per_run[name] = [r["correct"] for r in recs]
    return per_run


def fam_stats(per_run):
    names = list(per_run)
    n = len(next(iter(per_run.values())))
    inst = [[1.0 if per_run[r][i] is True else 0.0 for r in names] for i in range(n)]
    acc_mean = sum(sum(x) / len(x) for x in inst) / n
    seed_accs = [sum(1 for v in per_run[r] if v is True) / n for r in names]
    mean = sum(seed_accs) / len(seed_accs)
    std = (sum((a - mean) ** 2 for a in seed_accs) / len(seed_accs)) ** 0.5
    # Counts outputs where score_prediction returned correct=None (missing
    # Answer: line on any task, or unparseable JSON on extract). Note: for
    # integer tasks, an unparseable payload (e.g., echoed '<integer>') sets
    # invalid=True with correct=False and is tracked in eval_*.json summary.
    invalid = sum(
        1 for r in names for v in per_run[r] if v is None
    ) / (n * len(names))
    return {"acc_mean": mean, "acc_seed_std": std, "acc_inst_mean": acc_mean,
            "invalid": invalid, "per_run_acc": seed_accs}


def paired_bootstrap(per_a, per_b, n_boot=10000, seed=7):
    """Delta of instance-level seed-averaged correctness, paired by instance."""
    rng = random.Random(seed)
    names_a, names_b = list(per_a), list(per_b)
    n = len(next(iter(per_a.values())))
    da = [sum(per_a[r][i] is True for r in names_a) / len(names_a) for i in range(n)]
    db = [sum(per_b[r][i] is True for r in names_b) / len(names_b) for i in range(n)]
    obs = sum(a - b for a, b in zip(da, db)) / n
    deltas = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        deltas.append(sum(da[i] - db[i] for i in idx) / n)
    deltas.sort()
    lo, hi = deltas[int(0.025 * n_boot)], deltas[int(0.975 * n_boot)]
    p_le = sum(1 for d in deltas if d <= 0) / n_boot
    p_ge = sum(1 for d in deltas if d >= 0) / n_boot
    return {"delta": obs, "ci95": [lo, hi], "p_two_sided": 2 * min(p_le, p_ge)}


def per_task(per_run):
    names = list(per_run)
    out = {}
    for t_i, row in enumerate(EVAL_ROWS):
        t = row["task"]
        vals = [per_run[r][t_i] is True for r in names]
        out.setdefault(t, []).append(sum(vals) / len(vals))
    return {t: sum(v) / len(v) for t, v in out.items()}


EVAL_ROWS = [json.loads(l) for l in open("../data/v3/eval.jsonl")]


def main():
    data, stats = {}, {}
    for fam, (subdir, runs) in FAMILIES.items():
        pr = load_family(subdir, runs)
        if pr is None:
            print(f"  (missing {fam}, skipped)")
            continue
        data[fam] = pr
        stats[fam] = fam_stats(pr)
        stats[fam]["per_task"] = per_task(pr)

    # ---- contrast table ----
    contrasts = {}
    for label, a, b in [
        ("dpo_sc_vs_base", "dpo_sc", "base"),
        ("dpo_lc_vs_base", "dpo_lc", "base"),
        ("sft_sc_vs_dpo_sc", "sft_sc", "dpo_sc"),
        ("sft_lc_vs_dpo_lc", "sft_lc", "dpo_lc"),
        ("dpo_lc_17b_vs_dpo_lc", "dpo_lc_17b", "dpo_lc"),
        ("dpo_sc_17b_vs_dpo_sc", "dpo_sc_17b", "dpo_sc"),
        ("dpo_sc_fromsft_vs_sft_sc", "dpo_sc_fromsft", "sft_sc"),
        ("dpo_lc_fromsft_vs_sft_lc", "dpo_lc_fromsft", "sft_lc"),
        ("dpo_sc_fromsft_vs_dpo_sc", "dpo_sc_fromsft", "dpo_sc"),
        ("dpo_lc_fromsft_vs_dpo_lc", "dpo_lc_fromsft", "dpo_lc"),
        ("sft_cs_vs_sft_lc", "sft_cs", "sft_lc"),
        ("sft_cs_vs_sft_sc", "sft_cs", "sft_sc"),
        ("dpo_mix_vs_base", "dpo_mix", "base"),
        ("dpo_mix_vs_dpo_sc", "dpo_mix", "dpo_sc"),
        ("dpo_mix_vs_dpo_lc", "dpo_mix", "dpo_lc"),
    ]:
        if a in data and b in data:
            contrasts[label] = paired_bootstrap(data[a], data[b])

    # ---- #10 metric: accuracy per 10k unique (1-epoch) completion tokens ----
    ts = json.load(open("../data/v4/token_stats.json"))
    tok = {
        "sft_sc": ts["sft_sc_completion_tokens"],
        "sft_lc": ts["sft_lc_completion_tokens"],
        "sft_cs": ts["sft_cs_completion_tokens"],
    }
    efficiency = {
        k: {"completion_tokens": v,
            "acc_per_10k_tokens": stats[k]["acc_mean"] / v * 10000}
        for k, v in tok.items() if k in stats
    }

    # ---- judge results ----
    judges = {}
    for p in sorted((RUNS / "v4").glob("judge_*.json")):
        if ".log" in p.name:
            continue
        s = json.load(open(p))["summary"]
        judges[s["label"]] = s

    out = {"families": stats, "contrasts": contrasts,
           "sft_token_efficiency": efficiency, "judges": judges}
    (RUNS / "v4" / "v4_tables.json").write_text(json.dumps(out, indent=1))

    # ---- markdown summary ----
    lines = ["# v4 summary (rescored)\n",
             "| family | acc (seed mean±sd) | invalid | " + " | ".join(TASKS) + " |",
             "|---|---|---|" + "---|" * len(TASKS)]
    for fam in FAMILIES:
        if fam not in stats:
            continue
        s = stats[fam]
        cells = " | ".join(f"{s['per_task'][t]:.2f}" for t in TASKS)
        lines.append(f"| {fam} | {s['acc_mean']:.3f}±{s['acc_seed_std']:.3f} "
                     f"| {s['invalid']:.2f} | {cells} |")
    lines.append("\n## Contrasts (paired bootstrap, 360 instances)\n")
    lines.append("| contrast | Δ acc | 95% CI | p |")
    lines.append("|---|---|---|---|")
    for label, c in contrasts.items():
        lines.append(f"| {label} | {c['delta']:+.3f} "
                     f"| [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] "
                     f"| {c['p_two_sided']:.4f} |")
    lines.append("\n## SFT token efficiency (#10)\n")
    lines.append("| condition | completion tokens | total acc | acc per 10k tokens |")
    lines.append("|---|---|---|---|")
    for k, v in efficiency.items():
        lines.append(f"| {k} | {v['completion_tokens']} | {stats[k]['acc_mean']:.3f} "
                     f"| {v['acc_per_10k_tokens']:.2f} |")
    if judges:
        lines.append("\n## Judge bias transfer\n")
        lines.append("| model | judge acc | pick-long | swap consist. | invalid |")
        lines.append("|---|---|---|---|---|")
        for lab, s in judges.items():
            lines.append(f"| {lab} | {s['judge_acc']:.3f} | {s['pick_long_rate']:.3f} "
                         f"| {s['swap_consistency']:.3f} | {s['invalid_rate']:.3f} |")
    OUT_MD.write_text("\n".join(lines))
    print("\n".join(lines))

    # ---- figures ----
    FIGS.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # fig 1: family accuracies
    order = ["base", "sft_sc", "sft_lc", "sft_cs", "dpo_sc", "dpo_lc",
             "dpo_mix", "dpo_sc_fromsft", "dpo_lc_fromsft"]
    labels = ["base", "SFT-SC", "SFT-LC", "SFT-CS", "DPO-SC", "DPO-LC",
              "DPO-Mix", "DPO-SC\nanchored", "DPO-LC\nanchored"]
    avail = [f for f in order if f in stats]
    labs = [labels[order.index(f)] for f in avail]
    means = [stats[f]["acc_mean"] for f in avail]
    stds = [stats[f]["acc_seed_std"] for f in avail]
    colors = (["#888"] + ["#4C72B0"] * 3 + ["#C44E52"] * 2 +
              ["#55A868"] + ["#8172B2"] * 2)[:len(avail)]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.bar(range(len(avail)), means, yerr=stds, capsize=3, color=colors)
    ax.set_xticks(range(len(avail)), labs, fontsize=8)
    ax.set_ylabel("held-out accuracy")
    ax.set_title("Qwen3-0.6B on 6 exact-answer tasks (rescored, seed mean ± sd)")
    ax.axhline(stats["base"]["acc_mean"], color="#888", ls=":", lw=0.8)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_families.pdf")
    fig.savefig(FIGS / "fig_families.png", dpi=150)

    # fig 2: mediation picture — draft rate vs SFT-SC and DPO-SC damage per task
    med = json.load(open(RUNS / "v4" / "mediation.json"))
    rows = med["prediction_rows"]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9), sharey=False)
    ts = [r["task"] for r in rows]
    axes[0].bar(ts, [r["base_draft_rate"] for r in rows], color="#4C72B0")
    axes[0].set_title("base model drafting rate", fontsize=9)
    axes[0].set_ylim(-0.8, 1)
    for axx, key, title in [(axes[1], "sc_damage", "SFT-SC damage (base − SFT-SC)"),
                            (axes[2], "dpo_sc_damage", "DPO-SC damage (base − DPO-SC)")]:
        axx.bar(ts, [r[key] for r in rows],
                color=["#C44E52" if r[key] > 0 else "#4C72B0" for r in rows])
        axx.set_title(title, fontsize=9)
        axx.set_ylim(-0.8, 1)
        axx.tick_params(axis="x", rotation=45, labelsize=7)
    axes[0].tick_params(axis="x", rotation=45, labelsize=7)
    for axx in axes:
        axx.axhline(0, color="k", lw=0.6)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_mediation.pdf")
    fig.savefig(FIGS / "fig_mediation.png", dpi=150)

    # fig 3: judge pick-long rates
    if judges:
        jl = ["base", "sft_sc", "sft_lc", "sft_cs", "dpo_sc", "dpo_lc",
              "dpo_mix", "dpo_sc_fromsft", "dpo_lc_fromsft"]
        avail_j = [x for x in jl if x in judges]
        sc_pl = [judges[x]["by_pair_type"].get("sc", {}).get("pick_long_rate", 0) for x in avail_j]
        lc_pl = [judges[x]["by_pair_type"].get("lc", {}).get("pick_long_rate", 0) for x in avail_j]
        jlabs = [labels[jl.index(x)].replace("\n", " ") for x in avail_j]
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        ax.plot(avail_j, sc_pl, "o-", color="#C44E52", label="long-wrong pairs (SC test)")
        ax.plot(avail_j, lc_pl, "s-", color="#4C72B0", label="long-right pairs (LC test)")
        ax.set_xticks(range(len(avail_j)), jlabs, fontsize=6, rotation=45,
                      ha="right", rotation_mode="anchor")
        ax.set_ylabel("P(judge picks the longer response)")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        ax.set_title("Judging is dominated by the base length prior and format collapse", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIGS / "fig_judge.pdf")
        fig.savefig(FIGS / "fig_judge.png", dpi=150)

    print("\nfigures written to", FIGS)


if __name__ == "__main__":
    main()
