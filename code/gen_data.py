"""Generate preference-pair training data and the held-out eval set.

Conditions (chosen is ALWAYS the correct answer):
  SC  short-correct : chosen = short correct, rejected = long wrong
  LC  long-correct  : chosen = long correct, rejected = short wrong

Each pair carries one long and one short response, so total tokens per pair
are comparable across conditions. Tasks come from common.TASK_SPECS, split
into even quotas and shuffled (seeded).

Outputs (JSONL): train_{sc,lc}.jsonl, sft_{sc,lc}.jsonl, eval.jsonl
"""

import argparse
import json
import math
import random
from pathlib import Path

from common import TASK_SPECS, short_correct


def _wrong_repr(gold, rng):
    """Legacy fallback short-wrong payload for the two original generators."""
    import re

    if isinstance(gold, int):
        deltas = [-11, -2, -1, 1, 2, 10]
        return str(gold + rng.choice([d for d in deltas if gold + d != gold]))
    wrong = dict(gold)
    field = rng.choice(list(wrong))
    if field == "amount":
        wrong["amount"] = int(wrong["amount"]) + rng.choice([-1000, -100, 100, 1000])
    elif field == "attendees":
        wrong["attendees"] = int(wrong["attendees"]) + rng.choice([-1, 1, 2])
    elif field == "date":
        day = int(re.search(r"\d+", wrong["date"]).group())
        wrong["date"] = re.sub(r"\d+", str(day + rng.choice([-2, -1, 1, 2])), wrong["date"])
    elif field == "room":
        num = int(re.search(r"\d+", wrong["room"]).group())
        wrong["room"] = re.sub(r"\d+", str(num + rng.choice([-2, -1, 1, 2])), wrong["room"])
    else:
        from common import PROJECTS

        wrong["project"] = rng.choice([p for p in PROJECTS if p != wrong["project"]])
    return json.dumps(wrong, separators=(", ", ": "))


def make_instances(n, seed, dedupe, tasks, overrides=None):
    """n instances split into even quotas across `tasks`, then shuffled."""
    overrides = overrides or {}
    rng = random.Random(seed)
    per = math.ceil(n / len(tasks))
    instances = []
    for t in tasks:
        gen, kw = TASK_SPECS[t]
        kw = {**kw, **overrides.get(t, {})}
        got = 0
        while got < per:
            out = gen(rng, **kw)
            if len(out) == 6:
                prompt, gold, short_c, short_w, long_c, long_w = out
            else:
                prompt, gold, long_c_fn, long_w_fn = out
                gold_repr = (
                    str(gold) if not isinstance(gold, dict)
                    else json.dumps(gold, separators=(", ", ": "))
                )
                short_c = short_correct(gold_repr)
                short_w = short_correct(_wrong_repr(gold, rng))
                long_c, long_w = long_c_fn(), long_w_fn()
            key = prompt  # full prompt: v3 prompts have no stable split point
            if key in dedupe:
                continue
            dedupe.add(key)
            instances.append({
                "prompt": prompt, "gold": gold, "task": t,
                "short_correct": short_c, "long_correct": long_c,
                "short_wrong": short_w, "long_wrong": long_w,
            })
            got += 1
    rng.shuffle(instances)
    return instances[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-condition", type=int, default=600,
                    help="pairs per condition (v3: 6 tasks x 100)")
    ap.add_argument("--n-eval", type=int, default=360)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--tasks", default="arith,extract,ordering,counting,secondmax,wordprob")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = [t for t in tasks if t not in TASK_SPECS]
    assert not unknown, f"unknown tasks: {unknown}"

    dedupe = set()
    # Both train_sc and train_lc use the same n_per_condition prompts
    # (600 in v3: 6 tasks x 100), matching gen_v4_data.py replication.
    train = make_instances(args.n_per_condition, args.seed, dedupe, tasks)
    evalset = make_instances(args.n_eval, args.seed + 1000, dedupe, tasks)

    for cond, short_is_chosen in [("sc", True), ("lc", False)]:
        with open(args.out_dir / f"train_{cond}.jsonl", "w") as f:
            for ex in train:
                if short_is_chosen:
                    chosen, rejected = ex["short_correct"], ex["long_wrong"]
                else:
                    chosen, rejected = ex["long_correct"], ex["short_wrong"]
                f.write(json.dumps({
                    "prompt": ex["prompt"], "chosen": chosen,
                    "rejected": rejected, "gold": ex["gold"], "task": ex["task"],
                }) + "\n")
        with open(args.out_dir / f"sft_{cond}.jsonl", "w") as f:
            for ex in train:
                completion = ex["short_correct"] if short_is_chosen else ex["long_correct"]
                f.write(json.dumps({
                    "prompt": ex["prompt"], "completion": completion,
                }) + "\n")

    with open(args.out_dir / "eval.jsonl", "w") as f:
        for ex in evalset:
            f.write(json.dumps({
                "prompt": ex["prompt"], "gold": ex["gold"], "task": ex["task"],
            }) + "\n")

    from collections import Counter

    print(f"wrote {len(train)} pairs/condition, {len(evalset)} eval prompts to {args.out_dir}")
    print("train 构成:", dict(Counter(ex["task"] for ex in train)))
    print("eval  构成:", dict(Counter(ex["task"] for ex in evalset)))


if __name__ == "__main__":
    main()
