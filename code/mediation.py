"""Behavioral mediation analysis on the saved v3 generations (CPU only).

Question: is the SC-condition capability collapse *mediated* by the suppression
of the drafting/narration behavior? Operatationalization:

  drafted  = the text before the final 'Answer:' line exceeds DRAFT_CHARS
             characters (base model drafts ~269 chars on word problems and
             direct-answers arithmetic, so 40 chars separates the modes).

Outputs (runs/v4/mediation.json + printed tables):
  - per model family x task: acc, draft rate, acc among drafted vs non-drafted
  - base-model draft rate per task = the behavioral 'narration is load-bearing'
    operationalization
  - Spearman consistency: SC damage (base_acc - sft_sc_acc) vs base draft rate
    across the six tasks; same for LC damage (should NOT track draft rate)
  - prediction matrix rows for the report
"""

import json
import re
from collections import defaultdict
from pathlib import Path

RUNS = Path("../runs/v3/rescored")
OUT = Path("../runs/v4/mediation.json")
DRAFT_CHARS = 40
TASKS = ["arith", "counting", "extract", "ordering", "secondmax", "wordprob"]
FAMILIES = [
    ("base", ["base"]),
    ("base_17b", ["base_17b"]),
    ("sft_sc", ["sft_sc_s0", "sft_sc_s1", "sft_sc_s2"]),
    ("sft_lc", ["sft_lc_s0", "sft_lc_s1", "sft_lc_s2"]),
    ("dpo_sc", ["dpo_sc_s0", "dpo_sc_s1", "dpo_sc_s2"]),
    ("dpo_lc", ["dpo_lc_s0", "dpo_lc_s1", "dpo_lc_s2"]),
    ("dpo_sc_17b", ["dpo_sc_17b"]),
    ("dpo_lc_17b", ["dpo_lc_17b"]),
    ("dpo_sc_fromsft", ["dpo_sc_fromsft_s0", "dpo_sc_fromsft_s1", "dpo_sc_fromsft_s2"]),
    ("dpo_lc_fromsft", ["dpo_lc_fromsft_s0", "dpo_lc_fromsft_s1", "dpo_lc_fromsft_s2"]),
    ("sft_cs", ["sft_cs_s0", "sft_cs_s1", "sft_cs_s2"]),
    ("dpo_mix", ["dpo_mix_s0", "dpo_mix_s1", "dpo_mix_s2"]),
]

ANS_RE = re.compile(r"Answer:")


def pre_answer_len(text):
    idx = text.rfind("Answer:")
    return idx if idx >= 0 else len(text)


def load_run(name):
    for base in [Path("../runs/v3/rescored"), Path("../runs/v4/rescored")]:
        p = base / f"eval_{name}.json"
        if p.exists():
            return json.load(open(p))["records"]
    return []


def acc(rs):
    rs = [r for r in rs]
    if not rs:
        return None, 0
    ok = sum(1 for r in rs if r["correct"] is True)
    return ok / len(rs), len(rs)


def main():
    table = {}
    for fam, runs in FAMILIES:
        recs = []
        for r in runs:
            recs.extend(load_run(r))
        if not recs:
            continue
        per_task = {}
        for t in TASKS:
            trs = [r for r in recs if r["task"] == t]
            drafted = [r for r in trs if pre_answer_len(r["raw"]) > DRAFT_CHARS]
            nodraft = [r for r in trs if pre_answer_len(r["raw"]) <= DRAFT_CHARS]
            a_all, n_all = acc(trs)
            a_d, n_d = acc(drafted)
            a_n, n_n = acc(nodraft)
            per_task[t] = {
                "acc": a_all, "n": n_all,
                "draft_rate": n_d / n_all if n_all else None,
                "acc_if_drafted": a_d, "n_drafted": n_d,
                "acc_if_not_drafted": a_n, "n_not_drafted": n_n,
                "mean_pre_answer_chars": (
                    sum(pre_answer_len(r["raw"]) for r in trs) / n_all if n_all else None
                ),
            }
        tot_a, tot_n = acc(recs)
        table[fam] = {"acc_total": tot_a, "n_total": tot_n, "tasks": per_task}

    # base-model draft rate = 'narration load-bearing' axis; damage = base - cond
    base = table["base"]["tasks"]
    rows = []
    for t in TASKS:
        sc = table["sft_sc"]["tasks"][t]
        lc = table["sft_lc"]["tasks"][t]
        d_sc = base[t]["acc"] - sc["acc"]
        d_lc = base[t]["acc"] - lc["acc"]
        d_dpo_sc = base[t]["acc"] - table["dpo_sc"]["tasks"][t]["acc"]
        rows.append({
            "task": t,
            "base_acc": base[t]["acc"],
            "base_draft_rate": base[t]["draft_rate"],
            "sft_sc_acc": sc["acc"], "sft_sc_draft_rate": sc["draft_rate"],
            "sft_lc_acc": lc["acc"],
            "dpo_sc_acc": table["dpo_sc"]["tasks"][t]["acc"],
            "dpo_sc_damage": d_dpo_sc,
            "sc_damage": d_sc, "lc_damage": d_lc,
            "predicted_sc_order": -base[t]["draft_rate"],  # higher draft rate -> more damage
        })

    def spearman(x, y):
        def rank(v):
            s = sorted(range(len(v)), key=lambda i: v[i])
            r = [0.0] * len(v)
            i = 0
            while i < len(s):
                j = i
                while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]:
                    j += 1
                avg = (i + j) / 2 + 1
                for k in range(i, j + 1):
                    r[s[k]] = avg
                i = j + 1
            return r
        rx, ry = rank(x), rank(y)
        mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
        return num / den if den else float("nan")

    sc_rho = spearman([r["base_draft_rate"] for r in rows],
                      [r["sc_damage"] for r in rows])
    lc_rho = spearman([r["base_draft_rate"] for r in rows],
                      [r["lc_damage"] for r in rows])

    dpo_sc_rho = spearman([r["base_draft_rate"] for r in rows],
                          [r["dpo_sc_damage"] for r in rows])

    result = {"draft_chars_threshold": DRAFT_CHARS, "families": table,
              "prediction_rows": rows, "spearman_sc_damage_vs_draft": sc_rho,
              "spearman_lc_damage_vs_draft": lc_rho,
              "spearman_dpo_sc_damage_vs_draft": dpo_sc_rho}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))

    hdr = f"{'family':<10} " + " ".join(f"{t:>9}" for t in TASKS)
    print(hdr)
    for fam in table:
        cells = []
        for t in TASKS:
            pt = table[fam]["tasks"][t]
            dr = pt["draft_rate"]
            cells.append(f"{pt['acc']:.2f}/{dr:.2f}" if dr is not None else "  -  ")
        print(f"{fam:<10} " + " ".join(f"{c:>9}" for c in cells))
    print("\n(acc/draft_rate per task)")
    print("\nprediction matrix (task: base_acc, base_draft, sft_sc_acc, sc_damage):")
    for r in rows:
        print(f"  {r['task']:<10} base={r['base_acc']:.2f} draft={r['base_draft_rate']:.2f} "
              f"sft_sc={r['sft_sc_acc']:.2f} damage={r['sc_damage']:+.2f}")
    print(f"\nSpearman(base draft rate, SFT-SC damage) = {sc_rho:.2f}")
    print(f"Spearman(base draft rate, DPO-SC damage) = {dpo_sc_rho:.2f}")
    print(f"Spearman(base draft rate, LC damage) = {lc_rho:.2f}")


if __name__ == "__main__":
    main()
