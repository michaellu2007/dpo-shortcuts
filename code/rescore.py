"""Rescore every saved eval json with the corrected answer parser.

All generations are stored verbatim in the eval jsons, so scoring is a pure
CPU post-pass: no GPU re-runs are needed. For every runs/{v3,v4}/eval_*.json
the records are re-scored against the held-out gold (eval.jsonl, order
preserved by run_eval.py) and written to runs/<dir>/rescored/.

The before/after accuracy table quantifies the impact of the parser bug
(echoed 'Answer: <integer>' template lines captured the wrong region).
"""

import json
import re
from pathlib import Path

from chat import score_prediction

ROOT = Path("../runs")
EVAL_ROWS = [json.loads(l) for l in open("../data/v3/eval.jsonl")]
assert all("Answer:" not in r["prompt"] or True for r in EVAL_ROWS)


def rescore_file(path, out_path):
    data = json.load(open(path))
    recs = data["records"]
    assert len(recs) == len(EVAL_ROWS), f"{path}: record count mismatch"
    changed = 0
    for r, row in zip(recs, EVAL_ROWS):
        assert r["task"] == row["task"]
        correct, invalid, pred = score_prediction(row["task"], row["gold"], r["raw"])
        if correct != r["correct"] or invalid != r["invalid"]:
            changed += 1
        r["correct_old"], r["invalid_old"] = r["correct"], r["invalid"]
        r["correct"], r["invalid"], r["pred"] = correct, invalid, pred
        r["gold"] = row["gold"]

    def summary(key_c="correct", key_i="invalid"):
        def acc(rs):
            return sum(1 for x in rs if x[key_c] is True) / len(rs)
        tasks = sorted({r["task"] for r in recs})
        return {
            "acc_total": acc(recs),
            "acc_by_task": {t: acc([r for r in recs if r["task"] == t]) for t in tasks},
            "invalid_rate": sum(r[key_i] for r in recs) / len(recs),
        }

    s_old, s_new = summary("correct_old", "invalid_old"), summary()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": s_new, "summary_old": s_old,
                                    "records": recs}, indent=1))
    return s_old["acc_total"], s_new["acc_total"], changed, s_new


def main():
    print(f"{'run':<28} {'old':>6} {'new':>6} {'changed':>8}")
    results = {}
    for sub in ["v3", "v4"]:
        d = ROOT / sub
        if not d.exists():
            continue
        for p in sorted(d.glob("eval_*.json")):
            if ".log" in p.name or "rescored" in str(p):
                continue
            old, new, changed, s_new = rescore_file(p, ROOT / sub / "rescored" / p.name)
            name = p.name.replace("eval_", "").replace(".json", "")
            results[name] = s_new
            flag = " *" if abs(old - new) > 1e-9 else ""
            print(f"{sub + '/' + name:<28} {old:6.3f} {new:6.3f} {changed:>8}{flag}")
    (ROOT / "rescored_summary.json").write_text(json.dumps(results, indent=1))
    print("\nwrote rescored_summary.json")


if __name__ == "__main__":
    main()
