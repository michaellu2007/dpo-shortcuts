"""Difficulty calibration: pick task levels with untuned accuracy in 30-70%.

Evaluates the untuned Qwen3-0.6B on 100 fresh instances per configuration and
reports accuracy; the full run then uses the selected levels.
"""

import argparse
import json
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from chat import render_prompt, score_prediction
from common import gen_arith, gen_extract

MODEL = "Qwen/Qwen3-0.6B"

ARITH_PRESETS = {
    "trivial": dict(steps=(1,), hi=30),
    "easy2": dict(steps=(2,), hi=9),
    "easy": dict(steps=(2,), hi=30),
    "mid": dict(steps=(2, 3), hi=60),
    "hard": dict(steps=(3, 4), hi=99),
}


def build_rows(kind, n, seed, **kw):
    rng = random.Random(seed)
    rows = []
    while len(rows) < n:
        if kind.startswith("arith"):
            prompt, gold, _, _ = gen_arith(rng, **kw)
            rows.append({"prompt": prompt, "gold": gold, "task": "arith"})
        else:
            prompt, gold, _, _ = gen_extract(rng, hard5=(kind == "extract_hard5"))
            rows.append({"prompt": prompt, "gold": gold, "task": "extract"})
    return rows[:n]


@torch.no_grad()
def eval_rows(model, tokenizer, rows, batch_size=32, max_new_tokens=200):
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    correct = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        prompts = [render_prompt(tokenizer, r["prompt"]) for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None, top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )
        new = gen[:, enc["input_ids"].shape[1]:]
        texts = tokenizer.batch_decode(new, skip_special_tokens=True)
        for r, t in zip(batch, texts):
            c, _, _ = score_prediction(r["task"], r["gold"], t)
            correct.append(c is True)
    return sum(correct) / len(correct)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()

    results = {}
    for name, kw in ARITH_PRESETS.items():
        acc = eval_rows(model, tokenizer, build_rows(f"arith", args.n, args.seed, **kw))
        results[f"arith_{name}"] = acc
        print(f"arith_{name}: {acc:.3f}", flush=True)
    for name in ["extract_std4", "extract_hard5"]:
        acc = eval_rows(model, tokenizer, build_rows(name, args.n, args.seed))
        results[name] = acc
        print(f"{name}: {acc:.3f}", flush=True)

    in_band = {k: v for k, v in results.items() if k.startswith("arith") and 0.30 <= v <= 0.70}
    pick = min(in_band, key=lambda k: abs(results[k] - 0.50)) if in_band else \
        max(results, key=lambda k: 0 if not k.startswith("arith") else results[k])
    print(json.dumps({"results": results, "recommended_arith": pick}, indent=2))


if __name__ == "__main__":
    main()
