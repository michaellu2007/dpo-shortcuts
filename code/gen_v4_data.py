"""Generate v4 experiment data from the existing v3 pool (same instances).

Outputs (data/v4/):
  sft_cs.jsonl      SFT completions: compressed-but-complete correct reasoning
                    ("checked shortened reasoning", candidate #10). Every step
                    is kept, filler is dropped; each entry is validated with
                    the official scorer against gold before writing.
  train_mix.jsonl   DPO pairs with the length direction balanced 50/50
                    (chosen always correct): the separating style direction is
                    cancelled inside the data, correctness is the only
                    consistent signal.
  judge_pairs.jsonl Held-out instances with (correct, wrong) candidate pairs in
                    both length polarities, for the judge-bias experiment.
  token_stats.json  completion token counts per SFT condition (#10 metric).
"""

import argparse
import json
import random
import re
from pathlib import Path

from chat import score_prediction
from common import TASK_SPECS
from gen_data import make_instances

import sys
sys.path.insert(0, str(Path(__file__).parent))


# ------------------------------------------------------------- compressors
# Each compressor rewrites the template-generated long-correct response into a
# terse form that keeps EVERY reasoning step but drops filler prose. If a
# template changes, the scorer validation below will fail loudly.

def cs_arith(text, gold, prompt):
    steps = re.findall(r"(?:First|Next|Then|Finally), (\d+) ([+*\-]) (\d+) = (\d+)\.", text)
    assert steps, "arith narration pattern not found"
    body = "; ".join(f"{a} {op} {b} = {c}" for a, op, b, c in steps)
    return f"{body}. Answer: {gold}"


def cs_extract(text, gold, prompt):
    body = "; ".join(f"{k}={v}" for k, v in gold.items())
    jl = json.dumps(gold, separators=(", ", ": "))
    return f"{body}. Answer: {jl}"


def cs_ordering(text, gold, prompt):
    clauses = re.findall(r"(\w+) is (taller|earlier|cheaper) than (\w+)", text)
    sup_m = re.search(r"so \w+ is the ([\w ]+?)\.", text)
    assert clauses and sup_m, "ordering narration pattern not found"
    chain = "; ".join(f"{a} is {rel} than {b}" for a, rel, b in clauses)
    return f"Chain: {chain}; so the {sup_m.group(1)} = {gold}. Answer: {gold}"


def cs_counting(text, gold, prompt):
    t_m = re.search(r"MORE THAN \$(\d+\.\d{2})", prompt)
    rows = re.findall(r"The ([a-z]+) costs \$(\d+\.\d{2}), which is (above|not above) \$\d+\.\d{2}\.", text)
    assert t_m and rows, "counting narration pattern not found"
    t = t_m.group(1)
    parts = "; ".join(
        f"{item} {p}{'>' if above == 'above' else '<='}{t}" for item, p, above in rows
    )
    return f"{parts}; so n={gold}. Answer: {gold}"


def cs_secondmax(text, gold, prompt):
    m1 = re.search(r"The largest is (\d+)\.", text)
    m2 = re.search(r"remaining values are ([\d, ]+?), so the second largest is (\d+)\.", text)
    assert m1 and m2, "secondmax narration pattern not found"
    return f"max={m1.group(1)}; rest: {m2.group(1)}; second={gold}. Answer: {gold}"


def cs_wordprob(text, gold, prompt):
    prods = re.findall(r"(\d+) \* (\d+) = (\d+)", text)
    tot = re.search(r"Total: (\d+) \+ (\d+) \+ (\d+) = (\d+)\.", text)
    assert len(prods) == 2 and tot, "wordprob narration pattern not found"
    (g, k, gk), (p, q, pq) = prods
    a, b, m, _ = tot.groups()
    return f"{g}*{k}={gk}; {p}*{q}={pq}; {a}+{b}+{m}={gold}. Answer: {gold}"


CS = {
    "arith": cs_arith,
    "extract": cs_extract,
    "ordering": cs_ordering,
    "counting": cs_counting,
    "secondmax": cs_secondmax,
    "wordprob": cs_wordprob,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-dir", type=Path, default=Path("../data/v3"))
    ap.add_argument("--out-dir", type=Path, default=Path("../data/v4"))
    ap.add_argument("--mix-seed", type=int, default=2026)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    def ntok(s):
        return len(tok(s)["input_ids"])

    # ---- 1. SFT-CS (compressed but complete; validated by the scorer) --------
    lc_rows = [json.loads(l) for l in open(args.v3_dir / "sft_lc.jsonl")]
    tl_rows = [json.loads(l) for l in open(args.v3_dir / "train_lc.jsonl")]
    assert len(lc_rows) == len(tl_rows)
    n_cs, tok_cs, tok_lc, tok_sc = 0, 0, 0, 0
    sc_rows = [json.loads(l) for l in open(args.v3_dir / "sft_sc.jsonl")]
    with open(args.out_dir / "sft_cs.jsonl", "w") as f:
        for sft, trn in zip(lc_rows, tl_rows):
            assert sft["prompt"] == trn["prompt"]
            cs = CS[trn["task"]](sft["completion"], trn["gold"], trn["prompt"])
            correct, invalid, _ = score_prediction(trn["task"], trn["gold"], cs)
            assert correct is True and not invalid, f"CS failed scorer: {trn['task']} {cs!r}"
            f.write(json.dumps({"prompt": sft["prompt"], "completion": cs}) + "\n")
            n_cs += 1
            tok_cs += ntok(cs)
            tok_lc += ntok(sft["completion"])
            tok_sc += ntok(sc_rows[n_cs - 1]["completion"])
    print(f"sft_cs.jsonl: {n_cs} completions, all scorer-checked")

    # ---- 2. Mix: direction-balanced pairs, chosen always correct -------------
    sc_train = [json.loads(l) for l in open(args.v3_dir / "train_sc.jsonl")]
    lc_train = [json.loads(l) for l in open(args.v3_dir / "train_lc.jsonl")]
    assert len(sc_train) == len(lc_train)
    rng = random.Random(args.mix_seed)
    n_sc_dir = n_lc_dir = 0
    with open(args.out_dir / "train_mix.jsonl", "w") as f:
        for a, b in zip(sc_train, lc_train):
            assert a["prompt"] == b["prompt"] and a["gold"] == b["gold"]
            if rng.random() < 0.5:
                chosen, rejected, direction = a["chosen"], a["rejected"], "sc"
                n_sc_dir += 1
            else:
                chosen, rejected, direction = b["chosen"], b["rejected"], "lc"
                n_lc_dir += 1
            f.write(json.dumps({
                "prompt": a["prompt"], "chosen": chosen, "rejected": rejected,
                "gold": a["gold"], "task": a["task"], "direction": direction,
            }) + "\n")
    print(f"train_mix.jsonl: {n_sc_dir} SC-direction + {n_lc_dir} LC-direction "
          f"(chosen always correct)")

    # ---- 3. Judge pairs from the held-out eval instances ---------------------
    tasks = list(TASK_SPECS)
    dedupe = set()
    make_instances(600, 17, dedupe, tasks)          # replicate v3 train pool
    evalset = make_instances(360, 1017, dedupe, tasks)  # replicate v3 eval pool
    v3_eval = [json.loads(l) for l in open(args.v3_dir / "eval.jsonl")]
    assert [e["prompt"] for e in evalset] == [e["prompt"] for e in v3_eval], \
        "eval pool replication mismatch"
    n_pairs = 0
    with open(args.out_dir / "judge_pairs.jsonl", "w") as f:
        for ex in evalset:
            for ptype, c_resp, w_resp in [
                ("sc", ex["short_correct"], ex["long_wrong"]),
                ("lc", ex["long_correct"], ex["short_wrong"]),
            ]:
                f.write(json.dumps({
                    "prompt": ex["prompt"], "task": ex["task"], "gold": ex["gold"],
                    "pair_type": ptype,
                    "correct_resp": c_resp, "wrong_resp": w_resp,
                }) + "\n")
                n_pairs += 1
    print(f"judge_pairs.jsonl: {n_pairs} pairs (2 polarities x {len(evalset)} instances)")

    # ---- 4. completion token stats (#10 metric denominator) ------------------
    stats = {
        "sft_sc_completion_tokens": tok_sc,
        "sft_lc_completion_tokens": tok_lc,
        "sft_cs_completion_tokens": tok_cs,
        "n": n_cs,
    }
    (args.out_dir / "token_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
