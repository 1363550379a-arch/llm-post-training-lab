"""Numeric final answers for GRPO v2. Legacy evaluation stays in src.metrics."""
import re
from fractions import Fraction

PROMPT_SUFFIX = "\nSolve and end with Final answer: <number>."
NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d{1,2}|/\d+)?"
MARK = re.compile(r"(?:\b(?:final\s+answer|answer\s+is)\b|最终答案|####)\s*(?:is\b)?\s*[:：=]?\s*", re.I)
BOX = re.compile(r"\\boxed\{([^{}]+)\}")


def math_prompt(question):
    return [{"role": "user", "content": question + PROMPT_SUFFIX}]


def answer(text):
    """Read the last explicit answer, or an entirely numeric standalone response."""
    s = str(text).strip().replace("−", "-").replace("**", "")
    s = re.sub(r"\\(?:d?frac)\{(-?\d+)\}\{(\d+)\}", r"\1/\2", s)
    s = BOX.sub(r"Final answer: \1", s)
    marks = list(MARK.finditer(s))
    segment = s[marks[-1].end():].strip() if marks else s
    segment = segment.split("\n", 1)[0].strip().strip("$").strip()
    segment = re.sub(r"^[$£€]\s*", "", segment)
    match = re.fullmatch(r"(" + NUMBER + r")(?:\s+[a-zA-Z]+)?[.!]?", segment) if marks else re.fullmatch(r"(" + NUMBER + r")[.]?", segment)
    if not match:
        return None
    try:
        return str(Fraction(match[1].replace(",", "")))
    except (ValueError, ZeroDivisionError):
        return None


def correct(pred, gold):
    try:
        return pred is not None and Fraction(pred) == Fraction(str(gold).replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return False


def content(completion):
    return completion[0]["content"] if isinstance(completion, list) else completion


def answer_reward(completions, gold, **kwargs):
    return [float(correct(answer(content(c)), g)) for c, g in zip(completions, gold, strict=True)]


def format_reward(completions, **kwargs):
    return [0.1 * (answer(content(c)) is not None) for c in completions]
