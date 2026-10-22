"""Aggregate the full grid into the shortcut-audit matrix + failure cases.

Reads runs/full/eval_*.json, groups runs into families (condition x method),
reports mean±std, flip sensitivity, the scale-ladder and beta-sweep rows, a
per-example paired analysis, and dumps representative failure outputs.
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

import sys

R = Path(__file__).resolve().parent.parent / "runs" / (sys.argv[1] if len(sys.argv) > 1 else "full")

NAME_RE = re.compile(
    r"eval_(?P<kind>dpo|sft)_(?P<cond>sc|lc?)(?:_flip)?(?:_s(?P<seed>\d))?(?:_beta(?P<beta>0\.\d+))?_(?P<tag>\w+)$"
)


def family_of(path):
    """Map eval_*.json filename -> display family name (None to skip)."""
    stem = path.stem  # e.g. eval_dpo_lc_flip_s1
    if stem == "eval_base":
        return "00_base"
    m = re.match(r"eval_dpo_lc_beta(0\.\d+)$", stem)
    if m:
        return f"70_dpo_lc_beta{m.group(1)}"
    m = re.match(r"eval_dpo_(sc|lc)_(17b|4b)$", stem)
    if m:
        return f"60_dpo_{m.group(1)}_{m.group(2)}"
    m = re.match(r"eval_(dpo|sft)_(sc|lc)(?:_flip)?_s(\d)$", stem)
    if m:
        kind, cond, seed = m.groups()
        label = f"{kind}_{cond}" + ("_flip" if "_flip_" in stem else "")
        return f"{10 if kind == 'dpo' and '_flip_' not in stem else 20 if kind == 'sft' else 30}_{label}_s{seed}"
    return None


def main():
    rows = []
    for p in sorted(R.glob("eval_*.json")):
        fam = family_of(p)
        if fam is None:
            continue
        s = json.load(open(p))["summary"]
        s["family"] = fam
        s["file"] = p.name
        rows.append(s)

    # Aggregate method families across seeds (strip _sN suffix).
    agg = defaultdict(list)
    for s in rows:
        base_fam = re.sub(r"_s\d$", "", s["family"])
        agg[base_fam].append(s)

    all_tasks = sorted({t for r in rows for t in r.get("acc_by_task", {})})
    lines = ["| 运行族 | n | " + " | ".join(all_tasks) + " | 总 acc | 均长(token) | 无效率 |",
             "|---|" + "---|" * (len(all_tasks) + 4)]
    for fam in sorted(agg):
        rs = agg[fam]
        def m(f):
            def _m(key):
                v = [f(r) for r in rs]
                return f"{np.mean(v):.3f}±{np.std(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"
            return _m
        inv = np.mean([r["invalid_rate"] for r in rs])
        ln = np.mean([r["mean_gen_tokens"] for r in rs])
        cells = " | ".join(m(lambda r, t=t: r.get("acc_by_task", {}).get(t, float("nan")))("acc_by_task")[0:0] or
                           f"{np.nanmean([r.get('acc_by_task', {}).get(t, float('nan')) for r in rs]):.3f}" for t in all_tasks)
        lines.append(f"| {fam} | {len(rs)} | {cells} | "
                     f"{m(lambda r: r['acc_total'])('acc_total')} | {ln:.1f} | {inv:.3f} |")
    matrix = "\n".join(lines)
    print(matrix)

    # Flip sensitivity (main grid, mean over seeds).
    def mean_acc(prefix):
        vs = [r["acc_total"] for r in rows if re.match(rf"eval_{prefix}_s\d$", r["file"].replace(".json", "")) or
              r["family"].startswith(prefix) and re.search(r"_s\d$", r["family"])]
        return np.mean(vs) if vs else None

    out = {"matrix": lines}
    for cond in ("sc", "lc"):
        a = mean_acc(f"10_dpo_{cond}")
        b = mean_acc(f"30_dpo_{cond}_flip")
        if a is not None and b is not None:
            out[f"flip_sensitivity_{cond}"] = round(a - b, 3)

    # Per-example paired analysis: base vs DPO-SC vs DPO-LC (seed 0).
    def records(name):
        p = R / f"eval_{name}.json"
        return json.load(open(p))["records"] if p.exists() else None

    base, sc0, lc0 = records("base"), records("dpo_sc_s0"), records("dpo_lc_s0")
    if base and sc0 and lc0:
        n = len(base)
        both_wrong = sum(1 for b, s, l in zip(base, sc0, lc0)
                         if (b["correct"] is not True) and (s["correct"] is not True) and (l["correct"] is not True))
        sc_break = sum(1 for b, s in zip(base, sc0) if b["correct"] is True and s["correct"] is not True)
        lc_break = sum(1 for b, l in zip(base, lc0) if b["correct"] is True and l["correct"] is not True)
        out["paired"] = {"n": n, "sc_breaks_base_correct": sc_break,
                         "lc_breaks_base_correct": lc_break, "all_three_wrong": both_wrong}

    (R / "audit_matrix.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (R / "audit_matrix.md").write_text(matrix + "\n", encoding="utf-8")

    # Per-task validity breakdown (the "extraction 100% invalid" finding).
    per_task = ["| 运行 | 算术 无效/正确 | 抽取 无效/正确 |", "|---|---|---|"]
    all_tasks = sorted({r["task"] for p in sorted(R.glob("eval_*.json")) for r in json.load(open(p))["records"]})
    per_task = ["| 运行 | " + " | ".join(all_tasks) + " |", "|---|" + "---|" * len(all_tasks)]
    for p in sorted(R.glob("eval_*.json")):
        recs = json.load(open(p))["records"]
        cells = []
        for task in all_tasks:
            rs = [r for r in recs if r["task"] == task]
            inv = sum(r["invalid"] for r in rs)
            acc = sum(r["correct"] is True for r in rs)
            cells.append(f"{inv}/{acc}")
        per_task.append(f"| {p.stem.replace('eval_', '')} | " + " | ".join(cells) + " |")
    (R / "per_task_validity.md").write_text("\n".join(per_task) + "\n", encoding="utf-8")

    # Failure examples: longest invalid outputs from DPO-LC s0 (verbosity loops).
    fails = []
    if lc0:
        bad = [r for r in lc0 if r["invalid"]]
        bad.sort(key=lambda r: -r["gen_chars"])
        for r in bad[:5]:
            fails.append({"task": r["task"], "chars": r["gen_chars"], "raw": r["raw"][:600]})
    if fails:
        (R / "failure_examples.json").write_text(json.dumps(fails, indent=1, ensure_ascii=False))
        print(f"\n失败案例已存 {len(fails)} 条 -> failure_examples.json")
    print(f"\n写入 {R}/audit_matrix.md / .json")


if __name__ == "__main__":
    main()
