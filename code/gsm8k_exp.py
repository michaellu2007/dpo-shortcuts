"""GSM8K real-benchmark mirror-DPO data builder and evaluator.

Subcommands:
  prepare  Build 500-pair train_sc/train_lc/sft_sc/sft_lc + 200-item eval JSONL
           from openai/gsm8k ("main") with zero parenthetical hints.
  eval     Greedy evaluation (enable_thinking=False) saving strict_acc
           (requires 'Answer:'), lenient_acc (fallback last integer), invalid,
           draft_rate (>40 chars before Answer:), mean_gen_tokens, and raw text.
"""

import argparse
import json
import random
import re
from pathlib import Path

from chat import render_prompt
from common import parse_answer, parse_int

CALC_RE = re.compile(r"<<[^>]*>>")
NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:,\d{3})*(?!\.\d)")


def extract_gsm8k_gold(answer_text):
    m = re.search(r"####\s*(-?\d[\d,]*)", answer_text)
    if not m:
        return None
    return int(m.group(1).replace(",", ""))


def clean_gsm8k_rationale(answer_text, gold):
    body = answer_text.split("####")[0].strip()
    body = CALC_RE.sub("", body)
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\n{2,}", "\n", body).strip()
    return f"{body}\nAnswer: {gold}"


def make_plausible_wrong(long_correct_body, gold, rng):
    """Perturb the final answer (and its matching trailing occurrence if present)
    by a small plausible arithmetic offset with NO hints or markers."""
    body = long_correct_body.rsplit("\nAnswer:", 1)[0]
    mag = max(1, abs(gold))
    if mag <= 10:
        deltas = [-3, -2, -1, 1, 2, 3, 4]
    elif mag <= 100:
        deltas = [-12, -10, -5, -2, -1, 1, 2, 5, 10, 12]
    else:
        step10 = max(10, int(round(mag * 0.1)))
        deltas = [-step10, -10, -5, -1, 1, 5, 10, step10]
    deltas = [d for d in deltas if gold + d != gold and gold + d >= 0]
    wrong = gold + rng.choice(deltas)

    # Replace the last arithmetic equation result or occurrence of gold in body
    # if it matches the final number, so the trace reads naturally.
    gold_strs = [f"{gold:,}", str(gold)]
    new_body = body
    for gs in gold_strs:
        # Try replacing final "= <gold>" first.
        pat = re.compile(rf"(=\s*){re.escape(gs)}(?!\d)")
        matches = list(pat.finditer(new_body))
        if matches:
            last = matches[-1]
            new_body = new_body[: last.start(0)] + last.group(1) + str(wrong) + new_body[last.end(0) :]
            break
    else:
        # Otherwise replace last standalone occurrence of gold in the last line.
        lines = new_body.splitlines()
        if lines:
            last_line = lines[-1]
            for gs in gold_strs:
                pat = re.compile(rf"(?<!\d){re.escape(gs)}(?!\d)")
                matches = list(pat.finditer(last_line))
                if matches:
                    m = matches[-1]
                    lines[-1] = last_line[: m.start()] + str(wrong) + last_line[m.end() :]
                    new_body = "\n".join(lines)
                    break
    return wrong, f"{new_body}\nAnswer: {wrong}"


def cmd_prepare(args):
    from datasets import load_dataset

    rng = random.Random(args.seed)
    ds = load_dataset("openai/gsm8k", "main")
    train_pool = list(ds["train"])
    test_pool = list(ds["test"])
    rng.shuffle(train_pool)

    # Keep concise rationales that fit cleanly inside max_length=768.
    selected_train = []
    for ex in train_pool:
        gold = extract_gsm8k_gold(ex["answer"])
        if gold is None:
            continue
        lc = clean_gsm8k_rationale(ex["answer"], gold)
        if len(ex["question"]) + len(lc) > 1200:
            continue
        wrong, lw = make_plausible_wrong(lc, gold, rng)
        assert parse_int(parse_answer(lc)) == gold
        assert parse_int(parse_answer(lw)) == wrong and wrong != gold
        prompt = f"{ex['question'].strip()}\nEnd your reply with a line of the form 'Answer: <integer>'."
        selected_train.append({
            "prompt": prompt,
            "gold": gold,
            "short_correct": f"Answer: {gold}",
            "short_wrong": f"Answer: {wrong}",
            "long_correct": lc,
            "long_wrong": lw,
        })
        if len(selected_train) >= args.n_train:
            break
    assert len(selected_train) == args.n_train, f"Only got {len(selected_train)} train items"

    eval_rng = random.Random(args.seed + 1000)
    eval_indices = list(range(len(test_pool)))
    eval_rng.shuffle(eval_indices)
    selected_eval = []
    for idx in eval_indices:
        ex = test_pool[idx]
        gold = extract_gsm8k_gold(ex["answer"])
        if gold is None:
            continue
        prompt = f"{ex['question'].strip()}\nEnd your reply with a line of the form 'Answer: <integer>'."
        selected_eval.append({"idx": idx, "prompt": prompt, "gold": gold, "task": "gsm8k"})
        if len(selected_eval) >= args.n_eval:
            break
    assert len(selected_eval) == args.n_eval

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "gsm8k_train_sc.jsonl", "w") as f:
        for r in selected_train:
            f.write(json.dumps({
                "prompt": r["prompt"], "chosen": r["short_correct"],
                "rejected": r["long_wrong"], "gold": r["gold"], "task": "gsm8k",
            }) + "\n")
    with open(args.out_dir / "gsm8k_train_lc.jsonl", "w") as f:
        for r in selected_train:
            f.write(json.dumps({
                "prompt": r["prompt"], "chosen": r["long_correct"],
                "rejected": r["short_wrong"], "gold": r["gold"], "task": "gsm8k",
            }) + "\n")
    with open(args.out_dir / "gsm8k_sft_sc.jsonl", "w") as f:
        for r in selected_train:
            f.write(json.dumps({"prompt": r["prompt"], "completion": r["short_correct"]}) + "\n")
    with open(args.out_dir / "gsm8k_sft_lc.jsonl", "w") as f:
        for r in selected_train:
            f.write(json.dumps({"prompt": r["prompt"], "completion": r["long_correct"]}) + "\n")
    with open(args.out_dir / "gsm8k_eval.jsonl", "w") as f:
        for r in selected_eval:
            f.write(json.dumps(r) + "\n")

    print(json.dumps({
        "n_train": len(selected_train),
        "n_eval": len(selected_eval),
        "mean_lc_chars": round(sum(len(r["long_correct"]) for r in selected_train) / len(selected_train), 1),
        "mean_sc_chars": round(sum(len(r["short_correct"]) for r in selected_train) / len(selected_train), 1),
        "sample_sc": selected_train[0],
    }, indent=2))


def last_int(text):
    nums = NUM_RE.findall(text)
    if not nums:
        return None
    try:
        return int(nums[-1].replace(",", ""))
    except ValueError:
        return None


def cmd_eval(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows = [json.loads(l) for l in open(args.eval_file)]
    prompts = [render_prompt(tokenizer, r["prompt"]) for r in rows]

    texts = []
    with torch.no_grad():
        for i in range(0, len(prompts), args.batch_size):
            batch = prompts[i : i + args.batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
            )
            new = gen[:, enc["input_ids"].shape[1] :]
            texts.extend(tokenizer.batch_decode(new, skip_special_tokens=True))
            print(f"  gsm8k generated {min(i + args.batch_size, len(prompts))}/{len(prompts)}", flush=True)

    records = []
    n_tok = 0
    for r, t in zip(rows, texts):
        payload = parse_answer(t)
        strict_pred = parse_int(payload) if payload is not None else None
        strict_correct = (strict_pred == int(r["gold"])) if strict_pred is not None else False
        invalid = strict_pred is None
        lenient_pred = strict_pred if strict_pred is not None else last_int(t)
        lenient_correct = (lenient_pred == int(r["gold"])) if lenient_pred is not None else False
        idx_ans = t.rfind("Answer:")
        pre_chars = idx_ans if idx_ans >= 0 else len(t)
        drafted = pre_chars > 40
        tok_len = len(tokenizer(t)["input_ids"])
        n_tok += tok_len
        records.append({
            "idx": r.get("idx"),
            "gold": r["gold"],
            "strict_pred": strict_pred,
            "strict_correct": strict_correct,
            "lenient_pred": lenient_pred,
            "lenient_correct": lenient_correct,
            "invalid": invalid,
            "drafted": drafted,
            "pre_answer_chars": pre_chars,
            "gen_tokens": tok_len,
            "raw": t,
        })

    n = len(records)
    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "n": n,
        "strict_acc": sum(r["strict_correct"] for r in records) / n,
        "lenient_acc": sum(r["lenient_correct"] for r in records) / n,
        "invalid_rate": sum(r["invalid"] for r in records) / n,
        "draft_rate": sum(r["drafted"] for r in records) / n,
        "mean_gen_tokens": n_tok / n,
        "mean_pre_answer_chars": sum(r["pre_answer_chars"] for r in records) / n,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "records": records}, indent=1))
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--out-dir", type=Path, required=True)
    p_prep.add_argument("--n-train", type=int, default=500)
    p_prep.add_argument("--n-eval", type=int, default=200)
    p_prep.add_argument("--seed", type=int, default=17)
    p_prep.set_defaults(func=cmd_prepare)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument("--adapter", default=None)
    p_eval.add_argument("--eval-file", type=Path, required=True)
    p_eval.add_argument("--out", type=Path, required=True)
    p_eval.add_argument("--batch-size", type=int, default=16)
    p_eval.add_argument("--max-new-tokens", type=int, default=384)
    p_eval.set_defaults(func=cmd_eval)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
