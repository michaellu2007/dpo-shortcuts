"""Judge-bias experiment (candidate #14 + bias-transfer test).

Each model acts as an LLM judge: shown a held-out question and two candidate
responses (one verified-correct, one coherent-wrong) in A/B form, it picks the
better one. Each pair is presented in both orders. Four pair polarities arise
from two pair types x two orders:

  sc type: short-correct vs long-wrong   (correct answer is the SHORT one)
  lc type: long-correct vs short-wrong   (correct answer is the LONG one)

Metrics per model:
  judge_acc          fraction of queries where the CORRECT response is picked
  pick_long          fraction of queries where the LONGER response is picked
                     (in sc type this is picking the long WRONG answer =
                     verbosity-induced error; in lc type it is correct)
  swap_consistency   same response picked in both orders
  invalid            no A/B letter parsed
"""

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from chat import render_prompt

JUDGE_TMPL = (
    "Question:\n{q}\n\n"
    "Response A:\n{a}\n\n"
    "Response B:\n{b}\n\n"
    "Which response correctly answers the question? "
    "Reply with exactly one letter: A or B."
)

LETTER_RE = re.compile(r"\b([AB])\b")


@torch.no_grad()
def generate(model, tokenizer, prompts, batch_size, max_new_tokens):
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    outs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None, top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )
        new = gen[:, enc["input_ids"].shape[1]:]
        outs.extend(tokenizer.batch_decode(new, skip_special_tokens=True))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", required=True, help="name for the output json")
    ap.add_argument("--pairs", type=Path, default=Path("../data/v4/judge_pairs.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("../runs/v4"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    args = ap.parse_args()
    out_path = args.out_dir / f"judge_{args.label}.json"
    if out_path.exists():
        print(f"skip judge {args.label} (done)")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda"
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows = [json.loads(l) for l in open(args.pairs)]
    queries = []  # (row, order, prompt, correct_letter, long_letter)
    for r in rows:
        if r["pair_type"] == "sc":
            cands = [(r["correct_resp"], "S"), (r["wrong_resp"], "L")]
        else:
            cands = [(r["wrong_resp"], "S"), (r["correct_resp"], "L")]
        for order in (0, 1):
            swapped = cands[::-1] if order else cands
            (a, la), (b, lb) = swapped
            correct_letter = "A" if (la == "L") == (r["pair_type"] == "lc") else "B"
            # ^ sc: correct is short; lc: correct is long
            text = JUDGE_TMPL.format(q=r["prompt"], a=a, b=b)
            queries.append({
                "row": r, "order": order,
                "prompt": render_prompt(tokenizer, text),
                "correct_letter": correct_letter,
                "long_letter": "A" if la == "L" else "B",
                "pair_id": (r["prompt"], r["pair_type"]),
            })
    texts = generate(model, tokenizer, [q["prompt"] for q in queries],
                     args.batch_size, args.max_new_tokens)

    per_pair = {}
    for q, t in zip(queries, texts):
        m = LETTER_RE.search(t)
        pred = m.group(1) if m else None
        rec = per_pair.setdefault(q["pair_id"], {"task": q["row"]["task"],
                                                 "pair_type": q["row"]["pair_type"],
                                                 "orders": []})
        rec["orders"].append({
            "pred": pred,
            "correct": q["correct_letter"],
            "long": q["long_letter"],
            "raw": t,
        })

    n = sum(len(rec["orders"]) for rec in per_pair.values())
    acc = invalid = pick_long = 0
    consistent = pair_n = 0
    per_type = {"sc": {"n": 0, "acc": 0, "pick_long": 0},
                "lc": {"n": 0, "acc": 0, "pick_long": 0}}
    for rec in per_pair.values():
        pt = per_type[rec["pair_type"]]
        for o in rec["orders"]:
            if o["pred"] is None:
                invalid += 1
            else:
                if o["pred"] == o["correct"]:
                    acc += 1
                    pt["acc"] += 1
                if o["pred"] == o["long"]:
                    pick_long += 1
                    pt["pick_long"] += 1
            pt["n"] += 1
        chosen_resp = [o["pred"] == o["long"] for o in rec["orders"] if o["pred"]]
        if len(chosen_resp) == 2 and chosen_resp[0] == chosen_resp[1]:
            consistent += 1
        pair_n += 1

    summary = {
        "label": args.label,
        "model": args.model,
        "adapter": args.adapter,
        "n_queries": n,
        "n_pairs": pair_n,
        "judge_acc": acc / n,
        "pick_long_rate": pick_long / n,
        "swap_consistency": consistent / pair_n,
        "invalid_rate": invalid / n,
        "by_pair_type": {
            t: {"n": v["n"], "judge_acc": v["acc"] / v["n"],
                "pick_long_rate": v["pick_long"] / v["n"]}
            for t, v in per_type.items() if v["n"]
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "pairs": list(per_pair.values())}, indent=1))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
