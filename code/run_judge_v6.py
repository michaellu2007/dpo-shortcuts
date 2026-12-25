"""Dual-protocol Judge v6 audit (eliminates 16-token truncation & 'A' regex bugs).

Protocol A (logit forced-choice, all 1,440 queries):
  Compares next-token log-probabilities for {"A", " A"} vs {"B", " B"} right
  after a 'Verdict:' prompt suffix. Zero invalid outputs, zero truncation
  artifact, exact log-prob margin (long - short).

Protocol B (free-form 200-token generation, 720 queries = 60/task x 2 polarities
  x 2 A/B orders by default, or all pairs if --gen-pairs=0):
  Allows concise or narrated comparisons up to 200 tokens, requires final
  'Verdict: A' / 'Verdict: B', parses strictly via rfind("Verdict:") so the
  English article 'A' cannot trigger false positives, and stores full raw text.
"""

import argparse
import json
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from chat import render_prompt

LOGIT_TMPL = (
    "Question:\n{q}\n\n"
    "Response A:\n{a}\n\n"
    "Response B:\n{b}\n\n"
    "Which response correctly answers the question? "
    "Reply with exactly one letter (A or B)."
)

GEN_TMPL = (
    "Question:\n{q}\n\n"
    "Response A:\n{a}\n\n"
    "Response B:\n{b}\n\n"
    "Which response correctly answers the question? "
    "Briefly compare if helpful, and end your reply with a line of the form "
    "'Verdict: A' or 'Verdict: B'."
)

VERDICT_LINE_RE = re.compile(r"^\s*([AB])\b")


def parse_verdict(text):
    idx = text.rfind("Verdict:")
    if idx == -1:
        # Strict fallback only if the entire stripped output is a single letter A/B.
        s = text.strip()
        if s in ("A", "B"):
            return s
        return None
    m = VERDICT_LINE_RE.match(text[idx + len("Verdict:") :])
    return m.group(1) if m else None


def get_ab_token_ids(tokenizer):
    a_ids, b_ids = set(), set()
    for s in ("A", " A"):
        toks = tokenizer.encode(s, add_special_tokens=False)
        if toks:
            a_ids.add(toks[-1])
    for s in ("B", " B"):
        toks = tokenizer.encode(s, add_special_tokens=False)
        if toks:
            b_ids.add(toks[-1])
    # Ensure disjointness
    assert not (a_ids & b_ids), f"Overlapping A/B ids: {a_ids} & {b_ids}"
    return sorted(a_ids), sorted(b_ids)


def build_queries(rows, template, assistant_prefix=""):
    queries = []
    for r in rows:
        if r["pair_type"] == "sc":
            cands = [(r["correct_resp"], "S"), (r["wrong_resp"], "L")]
        else:
            cands = [(r["wrong_resp"], "S"), (r["correct_resp"], "L")]
        for order in (0, 1):
            swapped = cands[::-1] if order else cands
            (a, la), (b, lb) = swapped
            correct_letter = "A" if (la == "L") == (r["pair_type"] == "lc") else "B"
            long_letter = "A" if la == "L" else "B"
            text = template.format(q=r["prompt"], a=a, b=b)
            queries.append({
                "task": r["task"],
                "pair_type": r["pair_type"],
                "order": order,
                "correct_letter": correct_letter,
                "long_letter": long_letter,
                "pair_id": f"{r['pair_type']}::{hash(r['prompt'])}",
                "prompt_text": text,
                "assistant_prefix": assistant_prefix,
            })
    return queries


def select_stratified_pairs(rows, max_pairs_per_type=180):
    """Take balanced pairs per (task, pair_type) deterministically."""
    if max_pairs_per_type <= 0:
        return rows
    per_task = max(1, max_pairs_per_type // 6)
    kept = []
    counts = {}
    for r in rows:
        key = (r["pair_type"], r["task"])
        c = counts.get(key, 0)
        if c < per_task:
            kept.append(r)
            counts[key] = c + 1
    return kept


def summarize_records(per_pair, margin_key=None):
    n = sum(len(rec["orders"]) for rec in per_pair.values())
    acc = invalid = pick_long = consistent = pair_n = 0
    per_type = {"sc": {"n": 0, "acc": 0, "pick_long": 0, "inv": 0, "margins": []},
                "lc": {"n": 0, "acc": 0, "pick_long": 0, "inv": 0, "margins": []}}
    all_margins = []
    for rec in per_pair.values():
        pt = per_type[rec["pair_type"]]
        for o in rec["orders"]:
            if o["pred"] is None:
                invalid += 1
                pt["inv"] += 1
            else:
                if o["pred"] == o["correct"]:
                    acc += 1
                    pt["acc"] += 1
                if o["pred"] == o["long"]:
                    pick_long += 1
                    pt["pick_long"] += 1
            if margin_key and o.get(margin_key) is not None:
                pt["margins"].append(o[margin_key])
                all_margins.append(o[margin_key])
            pt["n"] += 1
        chosen_is_long = [o["pred"] == o["long"] for o in rec["orders"] if o["pred"] is not None]
        if len(chosen_is_long) == 2 and chosen_is_long[0] == chosen_is_long[1]:
            consistent += 1
        pair_n += 1

    out = {
        "n_queries": n,
        "n_pairs": pair_n,
        "judge_acc": acc / n if n else 0.0,
        "pick_long_rate": pick_long / n if n else 0.0,
        "swap_consistency": consistent / pair_n if pair_n else 0.0,
        "invalid_rate": invalid / n if n else 0.0,
        "by_pair_type": {},
    }
    if all_margins:
        out["mean_margin_long_minus_short"] = sum(all_margins) / len(all_margins)
    for t, v in per_type.items():
        if v["n"]:
            entry = {
                "n": v["n"],
                "judge_acc": v["acc"] / v["n"],
                "pick_long_rate": v["pick_long"] / v["n"],
                "invalid_rate": v["inv"] / v["n"],
            }
            if v["margins"]:
                entry["mean_margin_long_minus_short"] = sum(v["margins"]) / len(v["margins"])
            out["by_pair_type"][t] = entry
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--logit-batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-size", type=int, default=32)
    ap.add_argument("--gen-max-new-tokens", type=int, default=200)
    ap.add_argument("--gen-pairs-per-type", type=int, default=180,
                    help="180/type -> 360 pairs -> 720 queries; 0 = all 720 pairs")
    ap.add_argument("--skip-gen", action="store_true")
    args = ap.parse_args()

    out_path = args.out_dir / f"judge_v6_{args.label}.json"
    if out_path.exists():
        print(f"skip judge_v6 {args.label} (done)")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    a_ids, b_ids = get_ab_token_ids(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows = [json.loads(l) for l in open(args.pairs)]

    # ---------------- Protocol A: logit forced-choice ----------------
    l_queries = build_queries(rows, LOGIT_TMPL, assistant_prefix="Verdict: ")
    l_prompts = [render_prompt(tokenizer, q["prompt_text"]) + q["assistant_prefix"] for q in l_queries]
    l_per_pair = {}
    with torch.no_grad():
        for i in range(0, len(l_prompts), args.logit_batch_size):
            batch_p = l_prompts[i : i + args.logit_batch_size]
            batch_q = l_queries[i : i + args.logit_batch_size]
            enc = tokenizer(batch_p, return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc).logits[:, -1, :].float()
            logprobs = F.log_softmax(logits, dim=-1)
            lp_a = torch.logsumexp(logprobs[:, a_ids], dim=-1).cpu().tolist()
            lp_b = torch.logsumexp(logprobs[:, b_ids], dim=-1).cpu().tolist()
            for q, la, lb in zip(batch_q, lp_a, lp_b):
                pred = "A" if la >= lb else "B"
                margin_ls = (la - lb) if q["long_letter"] == "A" else (lb - la)
                rec = l_per_pair.setdefault(
                    q["pair_id"],
                    {"task": q["task"], "pair_type": q["pair_type"], "orders": []},
                )
                rec["orders"].append({
                    "pred": pred,
                    "correct": q["correct_letter"],
                    "long": q["long_letter"],
                    "lp_a": round(la, 4),
                    "lp_b": round(lb, 4),
                    "margin_long_minus_short": round(margin_ls, 4),
                })
    logit_summary = summarize_records(l_per_pair, margin_key="margin_long_minus_short")
    print(f"[{args.label}] logit summary:", json.dumps(logit_summary))

    # ---------------- Protocol B: 200-token free-form ----------------
    gen_summary = None
    g_per_pair = {}
    if not args.skip_gen:
        gen_rows = select_stratified_pairs(rows, args.gen_pairs_per_type)
        g_queries = build_queries(gen_rows, GEN_TMPL)
        g_prompts = [render_prompt(tokenizer, q["prompt_text"]) for q in g_queries]
        g_texts = []
        with torch.no_grad():
            for i in range(0, len(g_prompts), args.gen_batch_size):
                batch_p = g_prompts[i : i + args.gen_batch_size]
                enc = tokenizer(batch_p, return_tensors="pt", padding=True).to(model.device)
                gen = model.generate(
                    **enc,
                    max_new_tokens=args.gen_max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id,
                )
                new = gen[:, enc["input_ids"].shape[1] :]
                g_texts.extend(tokenizer.batch_decode(new, skip_special_tokens=True))
        for q, t in zip(g_queries, g_texts):
            pred = parse_verdict(t)
            rec = g_per_pair.setdefault(
                q["pair_id"],
                {"task": q["task"], "pair_type": q["pair_type"], "orders": []},
            )
            rec["orders"].append({
                "pred": pred,
                "correct": q["correct_letter"],
                "long": q["long_letter"],
                "raw": t,
            })
        gen_summary = summarize_records(g_per_pair)
        print(f"[{args.label}] gen200 summary:", json.dumps(gen_summary))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "label": args.label,
        "model": args.model,
        "adapter": args.adapter,
        "ab_token_ids": {"A": a_ids, "B": b_ids},
        "logit_summary": logit_summary,
        "gen200_summary": gen_summary,
        "gen200_pairs": list(g_per_pair.values()) if g_per_pair else [],
    }
    out_path.write_text(json.dumps(payload, indent=1))


if __name__ == "__main__":
    main()
