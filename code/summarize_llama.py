"""Aggregate Llama-3.2-3B-Instruct cross-family replication results into a
lightweight JSON archive (zero model weights, zero host paths).
"""

import argparse
import json
from pathlib import Path

TASKS = ["arith", "counting", "extract", "ordering", "secondmax", "wordprob"]
DRAFT_CHARS = 40


def pre_answer_len(text):
    idx = text.rfind("Answer:")
    return idx if idx >= 0 else len(text)


def load_metrics(run_dir):
    p = run_dir / "metrics.json"
    if not p.exists():
        return {}
    m = json.load(open(p))
    last = m.get("last_metrics", {})
    hist = m.get("log_history", [])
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--v3-eval", type=Path, required=True)
    ap.add_argument("--gsm8k-eval", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    synth = {}
    for p in sorted(args.runs_dir.glob("eval_*.json")):
        name = p.stem.replace("eval_", "", 1)
        obj = json.load(open(p))
        s = obj["summary"]
        recs = obj["records"]
        dr_task = {
            t: sum(pre_answer_len(r["raw"]) > DRAFT_CHARS for r in recs if r["task"] == t)
            / sum(1 for r in recs if r["task"] == t)
            for t in TASKS
        }
        rd = args.runs_dir / name
        synth[name] = {
            "acc_total": s["acc_total"],
            "invalid_rate": s["invalid_rate"],
            "mean_gen_tokens": s["mean_gen_tokens"],
            "acc_by_task": s["acc_by_task"],
            "draft_rate_total": sum(pre_answer_len(r["raw"]) > DRAFT_CHARS for r in recs) / len(recs),
            "draft_rate_by_task": dr_task,
            "train_diagnostics": load_metrics(rd) if rd.is_dir() else {},
        }

    gsm = {}
    for p in sorted(args.runs_dir.glob("gsm8k_eval_*.json")):
        name = p.stem
        obj = json.load(open(p))
        s = obj["summary"]
        recs = obj["records"]
        drafted = [r for r in recs if r.get("drafted")]
        nodraft = [r for r in recs if not r.get("drafted")]
        rd = args.runs_dir / name.replace("gsm8k_eval_", "")
        if not rd.is_dir():
            rd = args.runs_dir / name.replace("gsm8k_eval_", "gsm8k_")
        gsm[name] = {
            "strict_acc": s["strict_acc"],
            "lenient_acc": s["lenient_acc"],
            "invalid_rate": s["invalid_rate"],
            "draft_rate": s["draft_rate"],
            "n_drafted": len(drafted),
            "acc_if_drafted": (sum(r["strict_correct"] for r in drafted) / len(drafted)) if drafted else None,
            "n_not_drafted": len(nodraft),
            "acc_if_not_drafted": (sum(r["strict_correct"] for r in nodraft) / len(nodraft)) if nodraft else None,
            "trunc_384_rate": sum(r.get("gen_tokens", 0) >= 384 for r in recs) / len(recs),
            "mean_gen_tokens": s["mean_gen_tokens"],
            "mean_pre_answer_chars": s["mean_pre_answer_chars"],
            "train_diagnostics": load_metrics(rd) if rd.is_dir() else {},
        }

    # Case studies: WordProb + GSM8K verbatim
    cases = {}
    v3_rows = [json.loads(l) for l in open(args.v3_eval)]
    wp_keys = ["base_llama3b", "sft_sc_llama3b", "dpo_sc_llama3b_lr1e4",
               "dpo_sc_llama3b_lr2e5", "ln_dpo_sc_llama3b_lr2e5", "dpo_nll_sc_llama3b_lr2e5"]
    wp_objs = {k: json.load(open(args.runs_dir / f"eval_{k}.json"))
               for k in wp_keys if (args.runs_dir / f"eval_{k}.json").exists()}
    if "base_llama3b" in wp_objs:
        for i, row in enumerate(v3_rows):
            if row["task"] != "wordprob":
                continue
            rs = {k: wp_objs[k]["records"][i] for k in wp_objs}
            if rs["base_llama3b"]["correct"] is True and rs.get("dpo_sc_llama3b_lr1e4", {}).get("correct") is False:
                cases["wordprob_llama3b"] = {
                    "eval_idx": i, "task": "wordprob", "prompt": row["prompt"], "gold": row["gold"],
                    "outputs": {k: {"correct": rs[k]["correct"], "invalid": rs[k]["invalid"],
                                    "pred": rs[k]["pred"], "raw": rs[k]["raw"][:600]} for k in wp_objs},
                }
                break

    gsm_rows = [json.loads(l) for l in open(args.gsm8k_eval)]
    gk_keys = ["gsm8k_eval_base_llama3b", "gsm8k_eval_dpo_sc_llama3b_lr1e4",
               "gsm8k_eval_dpo_sc_llama3b_lr2e5", "gsm8k_eval_dpo_lc_llama3b_lr2e5",
               "gsm8k_eval_indomain_dpo_sc_llama3b", "gsm8k_eval_indomain_dpo_lc_llama3b"]
    gk_objs = {k: json.load(open(args.runs_dir / f"{k}.json"))
               for k in gk_keys if (args.runs_dir / f"{k}.json").exists()}
    if "gsm8k_eval_base_llama3b" in gk_objs:
        for i, row in enumerate(gsm_rows):
            rs = {k: gk_objs[k]["records"][i] for k in gk_objs}
            if (rs["gsm8k_eval_base_llama3b"]["strict_correct"] is True
                and rs.get("gsm8k_eval_dpo_sc_llama3b_lr1e4", {}).get("strict_correct") is False):
                cases["gsm8k_llama3b"] = {
                    "eval_idx": i, "task": "gsm8k", "prompt": row["prompt"], "gold": row["gold"],
                    "outputs": {k: {"strict_correct": rs[k]["strict_correct"], "drafted": rs[k]["drafted"],
                                    "gen_tokens": rs[k]["gen_tokens"], "raw": rs[k]["raw"][:700]} for k in gk_objs},
                }
                break

    tot_wall = sum(
        (json.load(open(mp)).get("wall_seconds") or 0.0)
        for mp in sorted(args.runs_dir.glob("*/metrics.json"))
    )
    out = {
        "model": "unsloth/Llama-3.2-3B-Instruct",
        "synthetic": synth,
        "gsm8k": gsm,
        "case_studies": cases,
        "total_train_wall_seconds": round(tot_wall, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1024:.1f} KB), total_train={tot_wall/3600:.2f} GPU-h")


if __name__ == "__main__":
    main()
