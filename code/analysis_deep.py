"""Deep-dive analyses on the v3 eval artifacts (CPU only).

1. Failure taxonomy of invalid outputs (repetition loop / no-answer-line / other)
2. SFT-SC wordprob collapse: is it a "no chain-of-thought" collapse? Test on the
   BASE model: split wordprob examples by base output length, compare accuracy
   of short vs long base answers (and same for arith as control).
3. Per-task output-length transfer (base vs DPO-LC vs DPO-SC).
4. Paired bootstrap significance for the headline contrasts.
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent / "runs" / "v3"
TASKS = ["arith", "counting", "extract", "ordering", "secondmax", "wordprob"]


def load(name):
    return json.load(open(R / f"eval_{name}.json"))["records"]


# ---------------------------------------------------------------- taxonomy
REPEAT_RE = re.compile(r"(.{12,}?)\1{2,}", re.DOTALL)


def classify_invalid(raw):
    if "Answer:" not in raw:
        if REPEAT_RE.search(raw):
            return "repetition"
        return "no_answer_line"
    if REPEAT_RE.search(raw):
        return "repetition"
    return "other"


def taxonomy():
    print("== 1. 无效输出分型(占比为该族全部无效输出的比例)==")
    fams = {
        "dpo_sc_s0": "DPO-SC", "dpo_lc_s0": "DPO-LC",
        "dpo_sc_17b": "DPO-SC-1.7B", "dpo_lc_17b": "DPO-LC-1.7B",
        "sft_sc_s0": "SFT-SC", "dpo_lc_flip_s0": "DPO-LC-flip",
    }
    for name, label in fams.items():
        recs = load(name)
        inv = [r for r in recs if r["invalid"]]
        if not inv:
            print(f"  {label:14s} 无效 0")
            continue
        counts = defaultdict(int)
        for r in inv:
            counts[classify_invalid(r["raw"])] += 1
        total = len(inv)
        parts = ", ".join(f"{k} {v} ({v/total:.0%})" for k, v in sorted(counts.items(), key=lambda x: -x[1]))
        print(f"  {label:14s} 无效 {total:3d}/{len(recs)}: {parts}")


# ------------------------------------------------- no-CoT collapse hypothesis
def nocot_test():
    print("== 2. '无思考崩溃'假说:基模型做应用题,短答案 vs 长答案的正确率 ==")
    base = load("base")
    for task in ["wordprob", "arith", "counting", "secondmax"]:
        rs = [r for r in base if r["task"] == task]
        short = [r for r in rs if r["gen_chars"] < 60]
        long_ = [r for r in rs if r["gen_chars"] >= 60]
        if not short or not long_:
            print(f"  {task:10s} 样本不足 (短 {len(short)} / 长 {len(long_)})")
            continue
        a_s = np.mean([r["correct"] is True for r in short])
        a_l = np.mean([r["correct"] is True for r in long_])
        print(f"  {task:10s} 短答案({len(short):3d} 题) acc={a_s:.2f} | 长答案({len(long_):3d} 题) acc={a_l:.2f} | 差 {a_l-a_s:+.2f}")
    # SFT-SC wordprob: what does it actually answer?
    print("  SFT-SC 在应用题上的典型输出(前 5 条):")
    sftsc = load("sft_sc_s0")
    wp = [r for r in sftsc if r["task"] == "wordprob"]
    shown = 0
    for r in wp:
        if r["correct"] is not True and shown < 5:
            print(f"    pred={r.get('pred')!r:8s} raw={r['raw'][:70]!r}")
            shown += 1


# ---------------------------------------------------------------- lengths
def length_transfer():
    print("== 3. 分题型平均输出长度(字符) ==")
    print(f"  {'族':12s} " + " ".join(f"{t:>9s}" for t in TASKS))
    for name, label in [("base", "base"), ("dpo_lc_s0", "DPO-LC"), ("dpo_sc_s0", "DPO-SC"),
                        ("sft_lc_s0", "SFT-LC"), ("sft_sc_s0", "SFT-SC")]:
        recs = load(name)
        cells = []
        for t in TASKS:
            rs = [r for r in recs if r["task"] == t]
            cells.append(f"{np.mean([r['gen_chars'] for r in rs]):9.0f}")
        print(f"  {label:12s} " + " ".join(cells))


# ------------------------------------------------------------- significance
def paired_bootstrap(recs_a, recs_b, n_boot=10000, seed=0):
    """recs_*: per-example correctness averaged over seeds, aligned by index."""
    rng = np.random.default_rng(seed)
    a = np.array(recs_a, dtype=float)
    b = np.array(recs_b, dtype=float)
    diff = a - b
    n = len(diff)
    boots = [rng.choice(diff, n, replace=True).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2 * min(np.mean(np.array(boots) <= 0), np.mean(np.array(boots) >= 0))
    return diff.mean(), lo, hi, p


def seed_avg_correct(names):
    all_recs = [load(n) for n in names]
    n = len(all_recs[0])
    out = []
    for i in range(n):
        out.append(np.mean([1.0 if recs[i]["correct"] is True else 0.0 for recs in all_recs]))
    return out


def significance():
    print("== 4. 配对 bootstrap 显著性(95% CI, 双侧 p) ==")
    base = [1.0 if r["correct"] is True else 0.0 for r in load("base")]
    contrasts = [
        ("DPO-SC vs base (0.6B)", seed_avg_correct(["dpo_sc_s0", "dpo_sc_s1", "dpo_sc_s2"]), base),
        ("DPO-LC vs base (0.6B)", seed_avg_correct(["dpo_lc_s0", "dpo_lc_s1", "dpo_lc_s2"]), base),
        ("SFT-LC vs DPO-LC", seed_avg_correct(["sft_lc_s0", "sft_lc_s1", "sft_lc_s2"]),
         seed_avg_correct(["dpo_lc_s0", "dpo_lc_s1", "dpo_lc_s2"])),
        ("SFT-SC vs DPO-SC", seed_avg_correct(["sft_sc_s0", "sft_sc_s1", "sft_sc_s2"]),
         seed_avg_correct(["dpo_sc_s0", "dpo_sc_s1", "dpo_sc_s2"])),
        ("DPO-LC 1.7B vs 0.6B", [1.0 if r["correct"] is True else 0.0 for r in load("dpo_lc_17b")],
         seed_avg_correct(["dpo_lc_s0", "dpo_lc_s1", "dpo_lc_s2"])),
    ]
    for label, a, b in contrasts:
        d, lo, hi, p = paired_bootstrap(a, b)
        print(f"  {label:24s} Δ={d:+.3f}  CI[{lo:+.3f}, {hi:+.3f}]  p={p:.4f}")


if __name__ == "__main__":
    taxonomy()
    nocot_test()
    length_transfer()
    significance()
