"""Recompute judge summaries from saved per-pair records (no GPU re-run).

Metric fix: swap consistency must compare the chosen RESPONSE (long/short)
across the two A/B orders, not the chosen letter (a positionally stubborn
model always answering 'A' would score 1.0 under the letter definition).
"""

import json
from collections import defaultdict
from pathlib import Path

RUNS = Path("../runs/v4")


def recompute(path):
    data = json.load(open(path))
    per_pair = data["pairs"]
    n = invalid = acc = pick_long = 0
    per_type = defaultdict(lambda: {"n": 0, "acc": 0, "pick_long": 0})
    consistent = pair_n = 0
    for rec in per_pair:
        orders = rec["orders"]
        if len(orders) != 2:
            continue
        pt = per_type[rec["pair_type"]]
        chosen_resp = []
        for o in orders:
            n += 1
            pt["n"] += 1
            if o["pred"] is None:
                invalid += 1
            else:
                if o["pred"] == o["correct"]:
                    acc += 1
                    pt["acc"] += 1
                if o["pred"] == o["long"]:
                    pick_long += 1
                    pt["pick_long"] += 1
                chosen_resp.append(o["pred"] == o["long"])
        if len(chosen_resp) == 2 and chosen_resp[0] == chosen_resp[1]:
            consistent += 1
        pair_n += 1
    summary = {
        "label": data["summary"]["label"],
        "model": data["summary"]["model"],
        "adapter": data["summary"]["adapter"],
        "n_queries": n,
        "n_pairs": pair_n,
        "judge_acc": acc / n,
        "pick_long_rate": pick_long / n,
        "swap_consistency": consistent / pair_n,
        "invalid_rate": invalid / n,
        "by_pair_type": {
            t: {"n": v["n"], "judge_acc": v["acc"] / v["n"],
                "pick_long_rate": v["pick_long"] / v["n"]}
            for t, v in per_type.items()
        },
    }
    data["summary"] = summary
    path.write_text(json.dumps(data, indent=1))
    return summary


def main():
    for p in sorted(RUNS.glob("judge_*.json")):
        s = recompute(p)
        print(f"{s['label']:<18} acc={s['judge_acc']:.3f} picklong={s['pick_long_rate']:.3f} "
              f"swap={s['swap_consistency']:.3f} inv={s['invalid_rate']:.3f} "
              f"| sc-type picklong={s['by_pair_type'].get('sc', {}).get('pick_long_rate', float('nan')):.3f} "
              f"lc-type picklong={s['by_pair_type'].get('lc', {}).get('pick_long_rate', float('nan')):.3f}")


if __name__ == "__main__":
    main()
