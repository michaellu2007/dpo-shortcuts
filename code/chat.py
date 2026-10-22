"""Shared chat-template handling and answer scoring for Qwen3 (thinking mode
disabled everywhere, so generated length reflects the policy, not hidden
reasoning tokens)."""

from common import parse_answer, parse_int, parse_json_obj


def render_prompt(tokenizer, user_text):
    msgs = [{"role": "user", "content": user_text}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )


ATTENDEE_WORDS = {
    "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "twelve": 12,
}


INT_KEYS = {"amount", "attendees"}


def _to_amount(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    s = str(v).strip().replace(",", "").replace("$", "")
    try:
        return int(s)
    except ValueError:
        return None


INT_TASKS = {"arith", "counting", "wordprob", "secondmax"}
STR_TASKS = {"ordering", "transform"}


def _norm_str(s):
    import re as _re

    return _re.sub(r"\s+", "", str(s)).lower().rstrip(".")


def score_prediction(task, gold, text):
    """Return (correct: bool|None, invalid: bool, pred_payload).

    Gold-key-driven. correct is None only when the output is unparseable
    (counted invalid). Dispatch: int tasks, JSON extraction, string tasks.
    """
    payload = parse_answer(text)
    if payload is None:
        return None, True, None
    if task == "extract":
        obj = parse_json_obj(payload)
        if obj is None:
            return None, True, None
        correct = True
        for k, g in gold.items():
            v = obj.get(k)
            if k in INT_KEYS:
                iv = _to_amount(v) if k == "amount" else _to_int(v)
                if iv is None:
                    return None, True, None
                if iv != int(g):
                    correct = False
            else:
                if v is None or str(v).strip().lower() != str(g).lower():
                    correct = False
        return correct, False, obj
    if task in STR_TASKS:
        ok = _norm_str(payload) == _norm_str(gold)
        return ok, False, payload
    if task in INT_TASKS:
        val = parse_int(payload)
        return (val == int(gold)), val is None, val
    raise ValueError(f"unknown task {task}")


def _to_int(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    s = str(v).strip().lower().replace(",", "")
    if s in ATTENDEE_WORDS:
        return ATTENDEE_WORDS[s]
    try:
        return int(s)
    except ValueError:
        return None
