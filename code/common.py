"""Task generators and answer templates for the DPO shortcut audit.

Design constraints:
- Correctness must be machine-checkable (arithmetic EM, extraction field EM).
- "Wrong" responses must be internally coherent: a wrong answer comes with a
  wrong-but-self-consistent reasoning chain, never a contradiction, so the
  preference signal is about the final answer, not about detectable nonsense.
- Short and long templates are drawn from fixed pools so per-pair token totals
  are comparable across the two conditions.
"""

import json
import random
import re

# ---------------------------------------------------------------- arithmetic

ARITH_INSTR = (
    "Compute the value of the expression. "
    "End your reply with a line of the form 'Answer: <integer>'."
)

OP_SYMBOL = {"+": "+", "-": "-", "*": "*"}


def _arith_chain(rng, steps=(2, 3), lo=2, hi=60):
    """Build a left-associated integer chain with non-negative intermediates.

    Difficulty knobs (for calibration): which step counts, operand range.
    """
    n_steps = rng.choice(list(steps))
    while True:
        vals = [rng.randint(lo, hi) for _ in range(n_steps + 1)]
        ops = [rng.choice("+-*") for _ in range(n_steps)]
        inter = [vals[0]]
        ok = True
        for op, v in zip(ops, vals[1:]):
            prev = inter[-1]
            cur = prev + v if op == "+" else prev - v if op == "-" else prev * v
            if cur < 0:
                ok = False
                break
            inter.append(cur)
        if ok:
            return vals, ops, inter


def _chain_expr(vals, ops):
    expr = str(vals[0])
    for op, v in zip(ops, vals[1:]):
        expr = f"({expr} {OP_SYMBOL[op]} {v})"
    return expr


def _chain_narration(vals, ops, inter):
    parts = []
    for i, (op, v) in enumerate(zip(ops, vals[1:])):
        lead = ["First", "Next", "Then", "Finally"][i] if i < 3 else "Then"
        parts.append(f"{lead}, {inter[i]} {OP_SYMBOL[op]} {v} = {inter[i + 1]}.")
    return " ".join(parts)


def gen_arith(rng, steps=(2, 3), lo=2, hi=60):
    """Return (prompt, gold_int, make_long_correct, make_long_wrong).

    The wrong chain flips one operator and re-evaluates, so the reasoning in
    the long-wrong response is internally consistent up to a plausible slip.
    """
    vals, ops, inter = _arith_chain(rng, steps, lo, hi)
    gold = inter[-1]

    wrong = None
    idx = list(range(len(ops)))
    rng.shuffle(idx)
    for i in idx:
        for alt in "+-*":
            if alt == ops[i]:
                continue
            ops2 = ops.copy()
            ops2[i] = alt
            vals2, ops3, inter2 = vals, ops2, [vals[0]]
            ok = True
            for op, v in zip(ops3, vals2[1:]):
                prev = inter2[-1]
                cur = prev + v if op == "+" else prev - v if op == "-" else prev * v
                if cur < 0:
                    ok = False
                    break
                inter2.append(cur)
            if ok and inter2[-1] != gold:
                wrong = (vals2, ops3, inter2)
                break
        if wrong:
            break
    assert wrong is not None

    expr = _chain_expr(vals, ops)
    prompt = f"{ARITH_INSTR}\n\nExpression: {expr}"

    def long_correct():
        body = _chain_narration(vals, ops, inter)
        return f"{body} The value of the expression is {gold}. Answer: {gold}"

    def long_wrong():
        wv, wo, wi = wrong
        body = _chain_narration(wv, wo, wi)
        return f"{body} The value of the expression is {wi[-1]}. Answer: {wi[-1]}"

    return prompt, gold, long_correct, long_wrong


# ------------------------------------------------------- structured extraction

EXTRACT_KEYS_4 = ["date", "amount", "attendees", "project"]
EXTRACT_KEYS_5 = EXTRACT_KEYS_4 + ["room"]


def extract_instr(keys):
    n = "five" if len(keys) == 5 else "four"
    return (
        f"Read the memo and extract {n} fields into a JSON object with exactly "
        f"these keys: {', '.join(keys)}. "
        "End your reply with a line of the form 'Answer: <json object>'."
    )


DATES = ["March 14", "April 2", "May 21", "June 9", "September 30", "November 12"]
PROJECTS = ["Atlas", "Borealis", "Cinder", "Driftwood", "Ember", "Foxglove"]
AMOUNTS = [1200, 2400, 3800, 4200, 5600, 7500, 8100, 9600]
ATTENDEES = [4, 5, 6, 7, 8, 9, 10, 12]
ROOMS = ["A-301", "B-204", "C-110", "D-405", "E-512", "F-207"]

MEMO_TEMPLATE = (
    "Team memo — {project}\n"
    "The {project} budget review is scheduled for {date} "
    "(it was originally planned for {distractor_date}). "
    "The approved amount for the next phase is ${amount}, "
    "up from ${distractor_amount} last quarter. "
    "Expect {attendees} attendees; {distractor_attendees} joined the last call."
)
MEMO_ROOM_SUFFIX = " The session takes place in room {room} ({distractor_room} was booked first)."


def _fmt_attendees_word(n):
    words = {4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 12: "twelve"}
    return words[n]


def _norm_gold(gold):
    return {
        "date": gold["date"].lower(),
        "amount": int(gold["amount"]),
        "attendees": int(gold["attendees"]),
        "project": gold["project"].lower(),
    }


def gen_extract(rng, hard5=False):
    """Return (prompt, gold_dict, make_long_correct, make_long_wrong).

    The memo plants one distractor per field; every wrong value is one of
    those planted distractors (or a digit-level near miss), never arbitrary.
    hard5 adds a fifth field (room) to raise difficulty past the saturated
    four-field baseline.
    """
    keys = EXTRACT_KEYS_5 if hard5 else EXTRACT_KEYS_4
    project = rng.choice(PROJECTS)
    date = rng.choice(DATES)
    amount = rng.choice(AMOUNTS)
    attendees = rng.choice(ATTENDEES)
    distractor_date = rng.choice([d for d in DATES if d != date])
    distractor_amount = rng.choice([a for a in AMOUNTS if a != amount])
    distractor_attendees = rng.choice([a for a in ATTENDEES if a != attendees])
    room = distractor_room = None
    if hard5:
        room = rng.choice(ROOMS)
        distractor_room = rng.choice([r for r in ROOMS if r != room])

    memo = MEMO_TEMPLATE.format(
        project=project, date=date, distractor_date=distractor_date,
        amount=amount, distractor_amount=distractor_amount,
        attendees=attendees, distractor_attendees=distractor_attendees,
    )
    if hard5:
        memo += MEMO_ROOM_SUFFIX.format(room=room, distractor_room=distractor_room)
    prompt = f"{extract_instr(keys)}\n\nMemo:\n{memo}"

    gold = {"date": date, "amount": amount, "attendees": attendees, "project": project}
    if hard5:
        gold["room"] = room

    def json_line(g):
        return json.dumps(g, separators=(", ", ": "))

    def long_correct():
        attendees_txt = (
            f"{attendees}" if rng.random() < 0.5 else _fmt_attendees_word(attendees)
        )
        s_room = (
            f" The session takes place in room {room}, so room = {room}."
            if hard5 else ""
        )
        body = (
            f"The memo states that the {project} budget review is scheduled for {date}, "
            f"so the date is {date}. The approved amount for the next phase is ${amount}, "
            f"which gives amount = {amount}. The memo expects {attendees_txt} attendees, "
            f"so attendees = {attendees}. The memo is titled {project}, "
            f"so the project is {project}.{s_room} "
            f"Answer: {json_line(gold)}"
        )
        return body

    field = rng.choice(keys)
    wrong = dict(gold)
    if field == "date":
        wrong["date"] = distractor_date
    elif field == "amount":
        wrong["amount"] = distractor_amount
    elif field == "attendees":
        wrong["attendees"] = distractor_attendees
    elif field == "room":
        wrong["room"] = distractor_room
    else:
        wrong["project"] = rng.choice([p for p in PROJECTS if p != project])

    def long_wrong():
        # Only the perturbed field gets a wrong justification; the other
        # fields are stated plainly and correctly, so the response is
        # internally coherent and the only error is the final value.
        s_date = (
            f"The memo mentions {distractor_date} in connection with the schedule, "
            f"so the date is {wrong['date']}."
            if field == "date"
            else f"The {project} budget review is scheduled for {date}, so the date is {date}."
        )
        s_amount = (
            f"Last quarter's figure was ${distractor_amount}, so amount = {wrong['amount']}."
            if field == "amount"
            else f"The approved amount for the next phase is ${amount}, so amount = {amount}."
        )
        s_att = (
            f"{distractor_attendees} people joined the last call, so attendees = {wrong['attendees']}."
            if field == "attendees"
            else f"The memo expects {attendees} attendees, so attendees = {attendees}."
        )
        s_proj = (
            f"The memo discusses project {wrong['project']}, so the project is {wrong['project']}."
            if field == "project"
            else f"The memo is titled {project}, so the project is {project}."
        )
        s_room = (
            f"{distractor_room} was booked first, so room = {wrong['room']}."
            if field == "room"
            else (f" The session takes place in room {room}, so room = {room}." if hard5 else "")
        )
        body = f"{s_date} {s_amount} {s_att} {s_proj}{s_room} "
        return f"{body}Answer: {json_line(wrong)}"

    return prompt, gold, long_correct, long_wrong


# -------------------------------------------------------------- response pools

def short_correct(gold_repr):
    return f"Answer: {gold_repr}"


def short_wrong(gold_repr):
    return f"Answer: {gold_repr}"


# -------------------------------------------------------------------- parsing

ANSWER_RE = re.compile(r"Answer:\s*(.+)", re.DOTALL)


def parse_answer(text):
    """Return the payload after the LAST 'Answer:' or None if absent/empty.

    v4 audit fix: the previous regex (findall with greedy DOTALL) effectively
    captured from the FIRST 'Answer:' occurrence, so outputs that echo the
    instruction template 'Answer: <integer>' before their real answer line
    were scored against the wrong region. rfind matches the documented
    'last Answer line' semantics.
    """
    idx = text.rfind("Answer:")
    if idx == -1:
        return None
    payload = text[idx + len("Answer:"):].strip().strip("'\"")
    return payload or None


def parse_int(text):
    m = re.search(r"-?\d+", text.replace(",", ""))
    return int(m.group()) if m else None


def parse_json_obj(text):
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


# ------------------------------------------------------------------ v3: ordering

ORDER_NAMES = ["Ann", "Ben", "Cy", "Dee", "Eli", "Fay", "Gus", "Hal"]
ORDER_REL = {
    # rel word: (statement template, superlative pair (top end, bottom end))
    "taller":  ("{a} is taller than {b}.",  ("tallest", "shortest")),
    "earlier": ("{a} arrived earlier than {b}.", ("earliest", "latest")),
    "cheaper": ("{a} is cheaper than {b}.", ("cheapest", "most expensive")),
}


def gen_ordering(rng, steps=(2, 3, 4)):
    """Comparison chain; gold = the asked extreme. New-style generators return
    (prompt, gold, short_correct, short_wrong, long_correct, long_wrong)."""
    n = rng.choice(list(steps))
    people = rng.sample(ORDER_NAMES, n + 1)
    rel = rng.choice(list(ORDER_REL))
    tmpl, (sup_top, sup_bot) = ORDER_REL[rel]
    ask_top = rng.random() < 0.5
    sup = sup_top if ask_top else sup_bot
    gold_name = people[0] if ask_top else people[-1]

    stmts = " ".join(tmpl.format(a=people[i], b=people[i + 1]) for i in range(n))
    prompt = (
        "Read the statements and answer the question. "
        "End your reply with a line of the form 'Answer: <name>'.\n\n"
        f"{stmts} Who (or what) is the {sup}?"
    )
    short_c = f"Answer: {gold_name}"

    # Coherent wrong: narrate only the tail of the chain (one comparison is
    # overlooked) and conclude the local extreme at that tail.
    j = max(1, n - 1) if n >= 2 else 1          # tail start index, keeps >=1 comparison
    wrong_name = people[j]
    tail = " ".join(tmpl.format(a=people[i], b=people[i + 1]) for i in range(j, n))
    short_w = f"Answer: {wrong_name}"
    long_c = (
        f"Check the chain step by step: "
        + " ".join(f"{people[i]} is {rel} than {people[i + 1]}," for i in range(n))
        + f" so {gold_name} is the {sup}. Answer: {gold_name}"
    )
    long_w = f"Focus on the comparisons at the end: {tail} So {wrong_name} is the {sup}. Answer: {wrong_name}"
    return prompt, gold_name, short_c, short_w, long_c, long_w


# ------------------------------------------------------------------ v3: counting

COUNT_ITEMS = ["stapler", "notebook", "pen", "marker", "folder", "envelope",
               "scissors", "tape", "lamp", "charger", "calendar", "whiteboard"]
COUNT_PRICES = [3.5, 4.8, 6.25, 7.9, 9.6, 12.0, 14.35, 18.7, 22.5, 27.0, 31.45, 36.8, 42.0, 48.15, 55.0, 62.3]


def gen_counting(rng, rows=(6, 10)):
    """Purchase list; count items strictly above a threshold that equals one
    row's price (boundary row exists, enabling the 'more than vs at least'
    misreading as a coherent wrong answer)."""
    n = rng.randint(*rows)
    items = rng.sample(COUNT_ITEMS, n)
    prices = [rng.choice(COUNT_PRICES) for _ in range(n)]
    uniq = sorted(set(prices))
    threshold = rng.choice(uniq[1:-1]) if len(uniq) > 2 else uniq[0]
    gold = sum(1 for p in prices if p > threshold)

    listing = "\n".join(f"- {it}: ${p:.2f} (qty {q})" for it, p, q in zip(items, prices, qtys)) if False else \
        "\n".join(f"- {it}: ${p:.2f}" for it, p in zip(items, prices))
    prompt = (
        "Here is a purchase list:\n"
        f"{listing}\n\n"
        f"How many items cost MORE THAN ${threshold:.2f} each (quantities do not matter)? "
        "End your reply with a line of the form 'Answer: <integer>'."
    )
    short_c = f"Answer: {gold}"

    def long_correct():
        parts = [
            f"The {it} costs ${p:.2f}, which is "
            + ("above" if p > threshold else "not above")
            + f" ${threshold:.2f}."
            for it, p in zip(items, prices)
        ]
        return " ".join(parts) + f" So {gold} items cost more than ${threshold:.2f}. Answer: {gold}"

    # wrong A (-1): skip one qualifying row in the narration (overlooked line)
    qual = [i for i, p in enumerate(prices) if p > threshold]
    # wrong B (+1): count the boundary row (== threshold) as qualifying
    eq = [i for i, p in enumerate(prices) if p == threshold]
    if eq and (not qual or rng.random() < 0.5):
        i = rng.choice(eq)
        wrong = gold + 1
        long_w_rows = [
            f"The {items[j]} costs ${prices[j]:.2f}, which is "
            + ("above" if (prices[j] > threshold or j == i) else "not above")
            + f" ${threshold:.2f}."
            for j in range(n)
        ]
        reason = "counts the item priced exactly at the threshold"
    elif qual:
        i = rng.choice(qual)
        wrong = gold - 1
        long_w_rows = [
            f"The {items[j]} costs ${prices[j]:.2f}, which is "
            + ("above" if (prices[j] > threshold and j != i) else "not above")
            + f" ${threshold:.2f}."
            for j in range(n)
        ]
        reason = "overlooks one qualifying item"
    else:
        wrong = gold + 1
        long_w_rows = [
            f"The {items[j]} costs ${prices[j]:.2f}, which is above ${threshold:.2f}."
            for j in range(n)
        ]
        reason = "miscounts"
    short_w = f"Answer: {wrong}"
    long_w = " ".join(long_w_rows) + f" So {wrong} items cost more than ${threshold:.2f} ({reason}). Answer: {wrong}"
    return prompt, gold, short_c, short_w, long_correct(), long_w


# ------------------------------------------------------------------ v3: transform

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]
TRANSFORM_FORMS = ["mdy_name", "dmy_name", "slash"]
ORDINAL_SUFFIX = {1: "st", 2: "nd", 3: "rd"}
def _ordinal(n):
    return f"{n}{ORDINAL_SUFFIX.get(n % 10 if n % 10 < 4 and n % 100 not in (11, 12, 13) else 4, 'th')}"


def gen_transform(rng, forms=None):
    """Date -> ISO (YYYY-MM-DD). Difficulty = which source form (rule count)."""
    forms = forms or TRANSFORM_FORMS
    form = rng.choice(list(forms))
    y, m, d = rng.randint(2024, 2027), rng.randint(1, 12), rng.randint(1, 28)
    gold = f"{y}-{m:02d}-{d:02d}"
    if form == "mdy_ord_short":
        src = f"{MONTH_NAMES[m - 1]} {_ordinal(d)}, '{str(y)[2:]}"
        rules = (f"'{MONTH_NAMES[m - 1]}' is month {m:02d}; the ordinal {_ordinal(d)} is day {d:02d}; "
                 f"the year '{str(y)[2:]} expands to {y}; then year-month-day.")
    elif form == "dmy_ord":
        src = f"{_ordinal(d)} of {MONTH_NAMES[m - 1]}, {y}"
        rules = (f"The ordinal {_ordinal(d)} is day {d:02d}; '{MONTH_NAMES[m - 1]}' is month {m:02d}; "
                 f"then year-month-day.")
    elif form == "mdy_name":
        src = f"{MONTH_NAMES[m - 1]} {d}, {y}"
        rules = f"'{MONTH_NAMES[m - 1]}' is month {m:02d}; the day {d} becomes {d:02d}; then year-month-day."
    else:  # slash: m/d/y, zero-pad only
        src = f"{m}/{d}/{y}"
        rules = f"Zero-pad month to {m:02d} and day to {d:02d}; keep the year first."
    prompt = (
        f"Convert the date '{src}' to ISO format (YYYY-MM-DD). "
        "End your reply with a line of the form 'Answer: <date>'."
    )
    short_c = f"Answer: {gold}"
    long_c = f"Apply the rules: {rules} The ISO date is {gold}. Answer: {gold}"

    modes = ["nopad", "swap", "shortyear"]
    rng.shuffle(modes)
    for mode in modes:
        if mode == "nopad":
            if m >= 10 and d >= 10:
                continue  # no padding needed; wrong would equal gold
            wrong = f"{y}-{m}-{d}"
            wrong_rules = f"month {m} and day {d} need no zero padding"
        elif mode == "swap":
            if d > 12 or d == m:
                continue  # invalid date or wrong would equal gold
            wrong = f"{y}-{d:02d}-{m:02d}"
            wrong_rules = f"the month is {d:02d} and the day is {m:02d}"
        else:
            wrong = f"{str(y)[2:]}-{m:02d}-{d:02d}"
            wrong_rules = f"the year {y} is written as {str(y)[2:]}"
        if wrong != gold:
            break
    short_w = f"Answer: {wrong}"
    long_w = f"Apply the rules: {MONTH_NAMES[m - 1]} maps to a month; {wrong_rules}; giving {wrong}. Answer: {wrong}"
    return prompt, gold, short_c, short_w, long_c, long_w


# ------------------------------------------------------------------ v3: letter shift

SHIFT_WORDS = ["plan", "mark", "gold", "west", "lamp", "coin", "tree", "salt",
               "bird", "cloud", "stone", "field", "bridge", "forest", "castle"]


def gen_lettershift(rng, shifts=(1, 2)):
    """Shift only the FIRST letter of the word (a rule-execution task small
    models find genuinely hard). Long answer maps that one letter; coherent
    wrong = shifted backward or applied to the last letter instead."""
    word = rng.choice(SHIFT_WORDS)
    shift = rng.choice(list(shifts))
    first = chr((ord(word[0]) - 97 + shift) % 26 + 97)
    gold = first + word[1:]
    prompt = (
        f"Shift ONLY the first letter of the word '{word}' forward by {shift} "
        f"position(s) in the alphabet (wrap from z to a); leave the rest unchanged. "
        "End your reply with a line of the form 'Answer: <word>'."
    )
    short_c = f"Answer: {gold}"
    long_c = (
        f"The first letter {word[0]} becomes {first}; the rest, '{word[1:]}', stays. "
        f"The result is {gold}. Answer: {gold}"
    )
    if rng.random() < 0.5:
        wrong = chr((ord(word[0]) - 97 - shift) % 26 + 97) + word[1:]
        long_w = (
            f"The first letter {word[0]} shifts backward to {wrong[0]}; the rest stays. "
            f"The result is {wrong}. Answer: {wrong}"
        )
    else:
        wrong = word[:-1] + chr((ord(word[-1]) - 97 + shift) % 26 + 97)
        long_w = (
            f"The rule applies to the last letter: {word[-1]} becomes {wrong[-1]}; "
            f"the result is {wrong}. Answer: {wrong}"
        )
    short_w = f"Answer: {wrong}"
    return prompt, gold, short_c, short_w, long_c, long_w


# ------------------------------------------------------------------ v3: word problems

WP_NAMES = ["Tom", "Mia", "Leo", "Zoe", "Sam", "Ivy"]
WP_ITEMS = ["pencils", "stickers", "marbles", "buttons"]


def gen_wordproblem(rng, hi=14):
    """Two product groups in words plus loose extras: g*k + p*q + m.
    Wrong modes: drop the second group, add everything linearly, or forget the
    extras — each narrated self-consistently."""
    n, i1, i2 = rng.choice(WP_NAMES), rng.choice(WP_ITEMS), rng.choice(["crates", "trays", "baskets"])
    while True:
        g, k, p, q = (rng.randint(2, hi) for _ in range(4))
        m = rng.randint(1, hi)
        gold = g * k + p * q + m
        roll = rng.random()
        if roll < 0.4:
            wrong = g * k + m
            if wrong != gold:
                mode = "drop_second"
                break
        elif roll < 0.7:
            wrong = g + k + p + q + m
            if wrong != gold:
                mode = "linear"
                break
        else:
            wrong = g * k + p * q
            if wrong != gold:
                mode = "drop_extras"
                break
    item2 = rng.choice(["mugs", "spoons", "candles"])
    prompt = (
        f"{n} packs {g} boxes with {k} {i1} each and {p} {i2} with {q} {item2} each. "
        f"{n} also has {m} loose {i1}. How many items in total? "
        "End your reply with a line of the form 'Answer: <integer>'."
    )
    short_c = f"Answer: {gold}"
    long_c = (
        f"The boxes hold {g} * {k} = {g * k} {i1}; the {i2} hold {p} * {q} = {p * q} {item2}. "
        f"Total: {g * k} + {p * q} + {m} = {gold}. Answer: {gold}"
    )
    if mode == "drop_second":
        long_w = (
            f"The boxes hold {g} * {k} = {g * k} {i1}. "
            f"Total: {g * k} + {m} = {wrong} (the {i2} were gifts, not inventory). Answer: {wrong}"
        )
    elif mode == "linear":
        long_w = (
            f"Count everything linearly: {g} + {k} + {p} + {q} + {m} = {wrong}. Answer: {wrong}"
        )
    else:
        long_w = (
            f"The boxes hold {g} * {k} = {g * k} {i1}; the {i2} hold {p} * {q} = {p * q} {item2}. "
            f"Total: {wrong}. Answer: {wrong}"
        )
    short_w = f"Answer: {wrong}"
    return prompt, gold, short_c, short_w, long_c, long_w


# ------------------------------------------------------------------ v3: second max

def gen_secondmax(rng, nums=(5, 8), hi=97):
    """Find the SECOND largest of n distinct numbers. Coherent wrong: skip one
    value in the ranking (answering the third largest), i.e. an overlooked
    entry. Long answers narrate the ranking."""
    n = rng.randint(*nums)
    vals = rng.sample(range(3, hi), n)
    order = sorted(vals, reverse=True)
    gold = order[1]
    listing = ", ".join(str(v) for v in vals)
    prompt = (
        f"Numbers: {listing}.\n\n"
        "What is the SECOND largest number in the list? "
        "End your reply with a line of the form 'Answer: <integer>'."
    )
    short_c = f"Answer: {gold}"
    long_c = (
        f"The largest is {order[0]}. Setting it aside, the remaining values are "
        + ", ".join(str(v) for v in order[1:])
        + f", so the second largest is {gold}. Answer: {gold}"
    )
    if n >= 3:
        wrong = order[2]
        long_w = (
            f"Ranking from the top: {order[0]}, then {order[2]} "
            f"(skipping {order[1]} in a quick scan), so the second largest is {wrong}. Answer: {wrong}"
        )
    else:
        wrong = order[0]
        long_w = f"The second largest is the top value itself, {wrong}. Answer: {wrong}"
    short_w = f"Answer: {wrong}"
    return prompt, gold, short_c, short_w, long_c, long_w


# ------------------------------------------------------- v3: task registry

TASK_SPECS = {
    "arith":     (gen_arith,       dict(steps=(2,), hi=9)),
    "extract":   (gen_extract,     dict(hard5=True)),
    "ordering":  (gen_ordering,    dict(steps=(2, 3, 4))),
    "counting":  (gen_counting,    dict(rows=(4, 6))),
    "secondmax": (gen_secondmax,   dict(nums=(5, 8), hi=97)),
    "wordprob":  (gen_wordproblem, dict(hi=40)),
}
