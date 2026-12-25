"""Generate clean-template sensitivity ablation data from existing v3 train pool.

Removes synthetic template imperfections documented in Limitations WITHOUT
modifying common.py or regenerating the core v3/v4/v5 pool:
  1. Strips parenthetical error hints from long_wrong on counting, secondmax,
     and wordprob.
  2. Fixes ordering bottom-end long_wrong so the conclusion is locally
     consistent with the narrated chain prefix.
  3. Replaces extract short_wrong numeric perturbation with the planted memo
     distractor JSON already present in train_sc's long_wrong.

Writes train_sc_clean.jsonl and train_lc_clean.jsonl to --out-dir and runs
strict prompt-equality, scorer, and anti-hint assertions.
"""

import argparse
import json
import re
from pathlib import Path

from chat import score_prediction
from common import parse_answer

HINT_PATTERNS = [
    r"\s*\(counts the item priced exactly at the threshold\)",
    r"\s*\(overlooks one qualifying item\)",
    r"\s*\(miscounts\)",
    r"\s*\(skipping \d+ in a quick scan\)",
    r"\s*\(the \w+ were gifts, not inventory\)",
]
HINT_RE = re.compile("|".join(HINT_PATTERNS))

BOTTOM_SUPS = {"shortest", "latest", "most expensive"}


def clean_counting(lw):
    return HINT_RE.sub("", lw)


def clean_secondmax(lw):
    return HINT_RE.sub("", lw)


def clean_wordprob(lw):
    return HINT_RE.sub("", lw)


def clean_ordering(prompt, lw):
    m = re.search(
        r"Focus on the comparisons at the end: (.+?) So (\w+) is the ([\w ]+?)\. Answer: (\w+)$",
        lw,
    )
    if not m:
        return lw
    _, wrong_name, sup, ans_name = m.groups()
    if sup not in BOTTOM_SUPS:
        # Top-end tail already starts at wrong_name, so conclusion is consistent.
        return lw
    # Extract chain sentences from prompt body after the blank line.
    body = prompt.split("\n\n", 1)[1]
    body = re.sub(r"\s*Who \(or what\) is the .*$", "", body)
    stmts = re.findall(r"[^.]+\.", body)
    stmts = [s.strip() for s in stmts if s.strip()]
    # Keep prefix ending where wrong_name is the second (local bottom) entity.
    prefix = []
    found = False
    for s in stmts:
        prefix.append(s)
        if re.search(rf"\bthan {re.escape(wrong_name)}\.$", s):
            found = True
            break
    assert found, f"Could not align ordering prefix for {wrong_name!r} in {prompt!r}"
    return f"Focus on the comparisons shown here: {' '.join(prefix)} So {wrong_name} is the {sup}. Answer: {ans_name}"


def clean_long_wrong(task, prompt, lw):
    if task == "counting":
        return clean_counting(lw)
    if task == "secondmax":
        return clean_secondmax(lw)
    if task == "wordprob":
        return clean_wordprob(lw)
    if task == "ordering":
        return clean_ordering(prompt, lw)
    return lw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sc_rows = [json.loads(l) for l in open(args.v3_dir / "train_sc.jsonl")]
    lc_rows = [json.loads(l) for l in open(args.v3_dir / "train_lc.jsonl")]
    assert len(sc_rows) == len(lc_rows)

    sc_clean, lc_clean = [], []
    changed = {"counting": 0, "secondmax": 0, "wordprob": 0, "ordering": 0, "extract": 0, "arith": 0}

    for sc, lc in zip(sc_rows, lc_rows):
        assert sc["prompt"] == lc["prompt"] and sc["task"] == lc["task"] and sc["gold"] == lc["gold"]
        task = sc["task"]

        new_lw = clean_long_wrong(task, sc["prompt"], sc["rejected"])
        if new_lw != sc["rejected"]:
            changed[task] += 1
        assert not HINT_RE.search(new_lw), f"Residual hint in {task}: {new_lw!r}"

        new_sw = lc["rejected"]
        if task == "extract":
            distractor_json = parse_answer(sc["rejected"])
            assert distractor_json is not None
            new_sw = f"Answer: {distractor_json}"
            if new_sw != lc["rejected"]:
                changed["extract"] += 1

        # Verify scorer polarity invariants.
        ok_sc_c, inv_sc_c, _ = score_prediction(task, sc["gold"], sc["chosen"])
        ok_sc_r, inv_sc_r, _ = score_prediction(task, sc["gold"], new_lw)
        ok_lc_c, inv_lc_c, _ = score_prediction(task, lc["gold"], lc["chosen"])
        ok_lc_r, inv_lc_r, _ = score_prediction(task, lc["gold"], new_sw)
        assert ok_sc_c is True and not inv_sc_c
        assert ok_sc_r is False and not inv_sc_r
        assert ok_lc_c is True and not inv_lc_c
        assert ok_lc_r is False and not inv_lc_r

        sc_clean.append({**sc, "rejected": new_lw})
        lc_clean.append({**lc, "rejected": new_sw})

    assert [r["prompt"] for r in sc_clean] == [r["prompt"] for r in sc_rows]
    assert [r["prompt"] for r in lc_clean] == [r["prompt"] for r in lc_rows]

    with open(args.out_dir / "train_sc_clean.jsonl", "w") as f:
        for r in sc_clean:
            f.write(json.dumps(r) + "\n")
    with open(args.out_dir / "train_lc_clean.jsonl", "w") as f:
        for r in lc_clean:
            f.write(json.dumps(r) + "\n")

    stats = {"n": len(sc_clean), "changed_by_task": changed}
    (args.out_dir / "clean_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
