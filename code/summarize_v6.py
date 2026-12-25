"""Aggregate all v6, GSM8K, Judge-v6, case-study, and 4B WordProb diagnostic
results into lightweight JSON summaries (zero model weights, zero host paths).
"""

import argparse
import json
import random
from pathlib import Path

TASKS = ["arith", "counting", "extract", "ordering", "secondmax", "wordprob"]
DRAFT_CHARS = 40


def pre_answer_len(text):
    idx = text.rfind("Answer:")
    return idx if idx >= 0 else len(text)


def load_eval(path):
    if not path.exists():
        return None
    return json.load(open(path))


def load_metrics(run_dir):
    p = run_dir / "metrics.json"
    if not p.exists():
        return {}
    m = json.load(open(p))
    last = m.get("last_metrics", {})
    hist = m.get("log_history", [])
    # Pull last logged reward/logp entry (since last_metrics can be train_runtime summary).
    rew = {}
    for entry in reversed(hist):
        if "rewards/chosen" in entry:
            rew = entry
            break
    return {
        "wall_seconds": m.get("wall_seconds"),
        "max_mem_GB": m.get("max_mem_GB"),
        "epochs": m.get("epochs"),
        "lr": m.get("lr"),
        "beta": m.get("beta"),
        "loss_type": m.get("loss_type", "sigmoid"),
        "nll_weight": m.get("nll_weight"),
        "seed": m.get("seed"),
        "rewards_chosen": rew.get("rewards/chosen", last.get("rewards/chosen")),
        "rewards_rejected": rew.get("rewards/rejected", last.get("rewards/rejected")),
        "rewards_margins": rew.get("rewards/margins", last.get("rewards/margins")),
        "rewards_accuracies": rew.get("rewards/accuracies", last.get("rewards/accuracies")),
        "logps_chosen": rew.get("logps/chosen", last.get("logps/chosen")),
        "logps_rejected": rew.get("logps/rejected", last.get("logps/rejected")),
    }


def eval_entry(obj, run_dir=None):
    s = obj["summary"]
    recs = obj["records"]
    dr_by_t = {}
    for t in TASKS:
        trs = [r for r in recs if r["task"] == t]
        dr_by_t[t] = (
            sum(pre_answer_len(r["raw"]) > DRAFT_CHARS for r in trs) / len(trs)
            if trs else None
        )
    out = {
        "acc_total": s["acc_total"],
        "invalid_rate": s["invalid_rate"],
        "mean_gen_tokens": s["mean_gen_tokens"],
        "acc_by_task": s["acc_by_task"],
        "draft_rate_total": sum(pre_answer_len(r["raw"]) > DRAFT_CHARS for r in recs) / len(recs),
        "draft_rate_by_task": dr_by_t,
        "train_diagnostics": load_metrics(run_dir) if run_dir else {},
    }
    return out


def paired_bootstrap(per_a, per_b, n_boot=10000, seed=7):
    rng = random.Random(seed)
    na, nb = list(per_a), list(per_b)
    n = len(next(iter(per_a.values())))
    da = [sum(per_a[r][i] is True for r in na) / len(na) for i in range(n)]
    db = [sum(per_b[r][i] is True for r in nb) / len(nb) for i in range(n)]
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


def fam_aggregate(objs, tok_overrides=None):
    n = len(objs[0]["records"])
    accs = [o["summary"]["acc_total"] for o in objs]
    invs = [o["summary"]["invalid_rate"] for o in objs]
    toks = []
    for idx, o in enumerate(objs):
        v = o["summary"].get("mean_gen_tokens")
        if v is None and tok_overrides and tok_overrides[idx] is not None:
            v = tok_overrides[idx]
        if v is not None:
            toks.append(v)
    drs = [sum(pre_answer_len(r["raw"]) > DRAFT_CHARS for r in o["records"]) / n for o in objs]
    mean = sum(accs) / len(accs)
    sd = (sum((a - mean) ** 2 for a in accs) / len(accs)) ** 0.5
    by_task = {t: sum(o["summary"]["acc_by_task"][t] for o in objs) / len(objs) for t in TASKS}
    dr_task = {
        t: sum(
            sum(pre_answer_len(r["raw"]) > DRAFT_CHARS for r in o["records"] if r["task"] == t)
            / sum(1 for r in o["records"] if r["task"] == t)
            for o in objs
        ) / len(objs)
        for t in TASKS
    }
    return {
        "n_seeds": len(objs),
        "acc_mean": mean,
        "acc_seed_std": sd,
        "per_run_acc": accs,
        "invalid_mean": sum(invs) / len(invs),
        "tokens_mean": (sum(toks) / len(toks)) if toks else None,
        "draft_mean": sum(drs) / len(drs),
        "acc_by_task": by_task,
        "draft_by_task": dr_task,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj-runs", type=Path, required=True)
    ap.add_argument("--v6-runs", type=Path, required=True)
    ap.add_argument("--v3-eval", type=Path, required=True)
    ap.add_argument("--gsm8k-eval", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Search order for eval JSONs: v6, v5, v4/rescored, v3/rescored
    def find_eval(name):
        candidates = [
            args.v6_runs / f"eval_{name}.json",
            args.proj_runs / "v5" / f"eval_{name}.json",
            args.proj_runs / "v4" / "rescored" / f"eval_{name}.json",
            args.proj_runs / "v3" / "rescored" / f"eval_{name}.json",
        ]
        for p in candidates:
            if p.exists():
                return p
        return None

    def find_dir(name):
        for base in [args.v6_runs, args.proj_runs / "v5", args.proj_runs / "v4", args.proj_runs / "v3"]:
            d = base / name
            if d.is_dir():
                return d
        return None

    # ---- 1. v6_summary.json ----
    runs = {}
    for p in sorted(args.v6_runs.glob("eval_*.json")):
        name = p.stem.replace("eval_", "", 1)
        if name.startswith("gsm8k_"):
            continue
        obj = load_eval(p)
        runs[name] = eval_entry(obj, find_dir(name))

    # Also include key v5 single runs referenced in comparisons
    for name in [
        "base_4b", "dpo_sc_4b", "dpo_sc_4b_lr2e5", "dpo_lc_4b",
        "dpo_sc_lr2e5_s0", "dpo_lc_lr2e5_s0",
        "dpo_sc_fromsft_lr2e5_s0", "dpo_lc_fromsft_lr2e5_s0",
        "dpo_sc_lr1e5_s0", "dpo_sc_fromsft_lr1e5_s0",
    ]:
        p = find_eval(name)
        if p and name not in runs:
            runs[name] = eval_entry(load_eval(p), find_dir(name))

    family_defs = {
        "base_06b": ["base"],
        "base_17b": ["base_17b"],
        "base_4b": ["base_4b"],
        "sft_sc_6ep": ["sft_sc_s0", "sft_sc_s1", "sft_sc_s2"],
        "sft_lc_6ep": ["sft_lc_s0", "sft_lc_s1", "sft_lc_s2"],
        "sft_cs_6ep": ["sft_cs_s0", "sft_cs_s1", "sft_cs_s2"],
        "sft_sc_3ep": ["sft_sc_3ep_s0", "sft_sc_3ep_s1", "sft_sc_3ep_s2"],
        "sft_lc_3ep": ["sft_lc_3ep_s0", "sft_lc_3ep_s1", "sft_lc_3ep_s2"],
        "dpo_sc_lr2e5": ["dpo_sc_lr2e5_s0", "dpo_sc_lr2e5_s1", "dpo_sc_lr2e5_s2"],
        "dpo_lc_lr2e5": ["dpo_lc_lr2e5_s0", "dpo_lc_lr2e5_s1", "dpo_lc_lr2e5_s2"],
        "dpo_mix_lr2e5": ["dpo_mix_lr2e5_s0", "dpo_mix_lr2e5_s1", "dpo_mix_lr2e5_s2"],
        "dpo_sc_fromsft_lr2e5": ["dpo_sc_fromsft_lr2e5_s0", "dpo_sc_fromsft_lr2e5_s1", "dpo_sc_fromsft_lr2e5_s2"],
        "dpo_lc_fromsft_lr2e5": ["dpo_lc_fromsft_lr2e5_s0", "dpo_lc_fromsft_lr2e5_s1", "dpo_lc_fromsft_lr2e5_s2"],
        "ln_dpo_sc_lr2e5": ["ln_dpo_sc_lr2e5_s0", "ln_dpo_sc_lr2e5_s1", "ln_dpo_sc_lr2e5_s2"],
        "dpo_nll_sc_lr2e5": ["dpo_nll_sc_lr2e5_s0", "dpo_nll_sc_lr2e5_s1", "dpo_nll_sc_lr2e5_s2"],
        "dpo_sc_4b_lr2e5": ["dpo_sc_4b_lr2e5", "dpo_sc_4b_lr2e5_s1"],
    }
    families = {}
    fam_correct = {}
    def find_raw_tokens(name):
        for p in [
            args.v6_runs / f"eval_{name}.json",
            args.proj_runs / "v5" / f"eval_{name}.json",
            args.proj_runs / "v4" / f"eval_{name}.json",
            args.proj_runs / "v3" / f"eval_{name}.json",
        ]:
            if p.exists():
                return json.load(open(p)).get("summary", {}).get("mean_gen_tokens")
        return None

    for fam, names in family_defs.items():
        objs = []
        tok_ovs = []
        pr = {}
        ok = True
        for n in names:
            p = find_eval(n)
            if p is None:
                ok = False
                break
            o = load_eval(p)
            objs.append(o)
            tok_ovs.append(find_raw_tokens(n))
            pr[n] = [r["correct"] for r in o["records"]]
        if ok and objs:
            families[fam] = fam_aggregate(objs, tok_ovs)
            fam_correct[fam] = pr

    contrast_pairs = [
        ("dpo_sc_lr2e5_vs_base", "dpo_sc_lr2e5", "base_06b"),
        ("dpo_lc_lr2e5_vs_base", "dpo_lc_lr2e5", "base_06b"),
        ("dpo_mix_lr2e5_vs_base", "dpo_mix_lr2e5", "base_06b"),
        ("dpo_mix_lr2e5_vs_dpo_sc_lr2e5", "dpo_mix_lr2e5", "dpo_sc_lr2e5"),
        ("sft_sc_3ep_vs_dpo_sc_lr2e5", "sft_sc_3ep", "dpo_sc_lr2e5"),
        ("sft_lc_3ep_vs_dpo_lc_lr2e5", "sft_lc_3ep", "dpo_lc_lr2e5"),
        ("sft_sc_3ep_vs_sft_sc_6ep", "sft_sc_3ep", "sft_sc_6ep"),
        ("sft_lc_3ep_vs_sft_lc_6ep", "sft_lc_3ep", "sft_lc_6ep"),
        ("dpo_sc_fromsft_lr2e5_vs_sft_sc_6ep", "dpo_sc_fromsft_lr2e5", "sft_sc_6ep"),
        ("dpo_lc_fromsft_lr2e5_vs_sft_lc_6ep", "dpo_lc_fromsft_lr2e5", "sft_lc_6ep"),
        ("ln_dpo_sc_lr2e5_vs_dpo_sc_lr2e5", "ln_dpo_sc_lr2e5", "dpo_sc_lr2e5"),
        ("ln_dpo_sc_lr2e5_vs_base", "ln_dpo_sc_lr2e5", "base_06b"),
        ("dpo_nll_sc_lr2e5_vs_dpo_sc_lr2e5", "dpo_nll_sc_lr2e5", "dpo_sc_lr2e5"),
        ("dpo_nll_sc_lr2e5_vs_base", "dpo_nll_sc_lr2e5", "base_06b"),
        ("dpo_sc_4b_lr2e5_vs_base_4b", "dpo_sc_4b_lr2e5", "base_4b"),
    ]
    contrasts = {}
    for label, a, b in contrast_pairs:
        if a in fam_correct and b in fam_correct:
            contrasts[label] = paired_bootstrap(fam_correct[a], fam_correct[b])

    # Compute wall_seconds total across ALL v6 trained directories (including gsm8k_*)
    total_v6_wall = 0.0
    for mp in sorted(args.v6_runs.glob("*/metrics.json")):
        total_v6_wall += json.load(open(mp)).get("wall_seconds") or 0.0
    (args.out_dir / "v6_summary.json").write_text(json.dumps({
        "runs": runs,
        "families": families,
        "contrasts": contrasts,
        "total_v6_train_wall_seconds": round(total_v6_wall, 1),
    }, indent=2))

    # ---- 2. gsm8k_summary.json ----
    gsm = {}
    for p in sorted(args.v6_runs.glob("gsm8k_*.json")):
        name = p.stem
        obj = json.load(open(p))
        s = obj["summary"]
        recs = obj.get("records", [])
        drafted = [r for r in recs if r.get("drafted")]
        nodraft = [r for r in recs if not r.get("drafted")]
        # Infer run dir for trained models
        rd = args.v6_runs / name.replace("gsm8k_eval_", "gsm8k_")
        diag = load_metrics(rd) if rd.is_dir() else {}
        gsm[name] = {
            "strict_acc": s["strict_acc"],
            "lenient_acc": s["lenient_acc"],
            "invalid_rate": s["invalid_rate"],
            "draft_rate": s["draft_rate"],
            "n_drafted": len(drafted),
            "acc_if_drafted": (sum(r["strict_correct"] for r in drafted) / len(drafted)) if drafted else None,
            "n_not_drafted": len(nodraft),
            "acc_if_not_drafted": (sum(r["strict_correct"] for r in nodraft) / len(nodraft)) if nodraft else None,
            "trunc_384_rate": (sum(r.get("gen_tokens", 0) >= 384 for r in recs) / len(recs)) if recs else 0.0,
            "mean_gen_tokens": s["mean_gen_tokens"],
            "mean_pre_answer_chars": s["mean_pre_answer_chars"],
            "train_diagnostics": diag,
        }
    (args.out_dir / "gsm8k_summary.json").write_text(json.dumps(gsm, indent=2))

    # ---- 3. judge_v6_summary.json ----
    judges = {}
    for p in sorted(args.v6_runs.glob("judge_v6_*.json")):
        obj = json.load(open(p))
        judges[obj["label"]] = {
            "label": obj["label"],
            "ab_token_ids": obj.get("ab_token_ids"),
            "logit_summary": obj["logit_summary"],
            "gen200_summary": obj["gen200_summary"],
        }
    (args.out_dir / "judge_v6_summary.json").write_text(json.dumps(judges, indent=2))

    # ---- 4. case_studies.json ----
    v3_eval_rows = [json.loads(l) for l in open(args.v3_eval)]
    cases = {}

    def pick_4b_case(task, models, predicate):
        loaded = {m: load_eval(find_eval(m)) for m in models if find_eval(m)}
        if len(loaded) < 2:
            return None
        for idx, row in enumerate(v3_eval_rows):
            if row["task"] != task:
                continue
            recs = {m: loaded[m]["records"][idx] for m in loaded}
            if predicate(recs):
                return {
                    "eval_idx": idx,
                    "task": task,
                    "prompt": row["prompt"],
                    "gold": row["gold"],
                    "outputs": {
                        m: {
                            "correct": recs[m]["correct"],
                            "invalid": recs[m]["invalid"],
                            "pred": recs[m]["pred"],
                            "raw": recs[m]["raw"][:700],
                        }
                        for m in loaded
                    },
                }
        return None

    wp_models = ["base_4b", "dpo_sc_4b", "dpo_sc_4b_lr2e5", "ln_dpo_sc_4b_lr2e5", "dpo_nll_sc_4b_lr2e5"]
    cases["wordprob_4b"] = pick_4b_case(
        "wordprob", wp_models,
        lambda rs: (
            rs.get("base_4b", {}).get("correct") is True
            and rs.get("dpo_sc_4b", {}).get("correct") is False
            and rs.get("dpo_sc_4b_lr2e5", {}).get("correct") is True
        ),
    )
    cases["secondmax_4b"] = pick_4b_case(
        "secondmax", wp_models,
        lambda rs: (
            rs.get("base_4b", {}).get("correct") is True
            and rs.get("dpo_sc_4b_lr2e5", {}).get("correct") is False
        ),
    )

    gsm_eval_rows = [json.loads(l) for l in open(args.gsm8k_eval)]
    gsm_case_models = [
        "gsm8k_eval_base_4b",
        "gsm8k_eval_dpo_sc_4b",
        "gsm8k_eval_dpo_sc_4b_lr2e5",
        "gsm8k_eval_dpo_lc_4b",
        "gsm8k_eval_indomain_dpo_sc_4b",
        "gsm8k_eval_indomain_dpo_lc_4b",
    ]
    g_loaded = {m: json.load(open(args.v6_runs / f"{m}.json")) for m in gsm_case_models if (args.v6_runs / f"{m}.json").exists()}
    if len(g_loaded) >= 2:
        for i, row in enumerate(gsm_eval_rows):
            rs = {m: g_loaded[m]["records"][i] for m in g_loaded}
            if (
                rs.get("gsm8k_eval_base_4b", {}).get("strict_correct") is True
                and rs.get("gsm8k_eval_dpo_sc_4b", {}).get("strict_correct") is False
            ):
                cases["gsm8k_4b"] = {
                    "eval_idx": i,
                    "task": "gsm8k",
                    "prompt": row["prompt"],
                    "gold": row["gold"],
                    "outputs": {
                        m: {
                            "strict_correct": rs[m]["strict_correct"],
                            "drafted": rs[m]["drafted"],
                            "gen_tokens": rs[m]["gen_tokens"],
                            "raw": rs[m]["raw"][:900],
                        }
                        for m in g_loaded
                    },
                }
                break
    (args.out_dir / "case_studies.json").write_text(json.dumps(cases, indent=2))

    # ---- 5. wordprob_4b_diag.json ----
    diag = {}
    for name in ["base_4b", "sft_sc_4b", "dpo_sc_4b", "dpo_sc_4b_lr2e5", "dpo_sc_4b_lr2e5_s1", "ln_dpo_sc_4b_lr2e5", "dpo_nll_sc_4b_lr2e5"]:
        p = find_eval(name)
        if p:
            obj = load_eval(p)
            diag[name] = {
                t: {
                    "acc": obj["summary"]["acc_by_task"][t],
                    "draft_rate": sum(pre_answer_len(r["raw"]) > DRAFT_CHARS for r in obj["records"] if r["task"] == t) / 60.0,
                    "mean_pre_chars": round(sum(pre_answer_len(r["raw"]) for r in obj["records"] if r["task"] == t) / 60.0, 1),
                    "invalid": sum(r["invalid"] for r in obj["records"] if r["task"] == t) / 60.0,
                }
                for t in TASKS
            }
    (args.out_dir / "wordprob_4b_diag.json").write_text(json.dumps(diag, indent=2))
    print(f"Wrote 5 summaries to {args.out_dir}:")
    for fn in ["v6_summary.json", "gsm8k_summary.json", "judge_v6_summary.json", "case_studies.json", "wordprob_4b_diag.json"]:
        print(f"  {fn}: {(args.out_dir / fn).stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
