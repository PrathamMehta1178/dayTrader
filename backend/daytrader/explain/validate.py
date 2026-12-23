"""Grounding check for LLM output: every number must be one of the facts' numbers
(or a rounding of one), and the text must not make predictions."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

# a number not glued to a word (so "ema20" or "rsi_2" are names, not numbers);
# "1,234.50" is one number, "5, 6" are two
_NUM = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_LIST_MARK = re.compile(r"^\s*\d+[.)]\s+", re.M)
BANNED = (
    "guarantee", "certain to", "sure to", "will reach", "will hit", "will rise", "will fall", "will go",
    "you should buy", "you should sell", "i recommend", "we recommend", "probability of success",
    "likely to succeed", "likely to work",
)
MIN_LEN, MAX_LEN = 40, 1500


def numbers(text: str) -> list[str]:
    return [m.group(0) for m in _NUM.finditer(text)]


def _dec(s: str) -> Decimal | None:
    try:
        return Decimal(s.replace(",", ""))
    except InvalidOperation:
        return None


def _rounds_to(allowed: Decimal, used: Decimal) -> bool:
    """`used` equals `allowed` written with fewer (or as many) decimals."""
    exp = used.as_tuple().exponent
    places = -exp if isinstance(exp, int) and exp < 0 else 0
    tol = Decimal(1).scaleb(-places) / 2
    return abs(abs(allowed) - used) <= tol


@dataclass
class Verdict:
    ok: bool
    unsupported: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


SHADOW_WORDS = ("shadow", "research only", "for research", "not tradable")


def check(text: str, facts_text: str, *, shadow: bool | None = None) -> Verdict:
    """`shadow=False` also rejects text that calls a tradable proposal a shadow/research signal."""
    problems: list[str] = []
    body = text.strip()
    if len(body) < MIN_LEN:
        problems.append("too short")
    if len(body) > MAX_LEN:
        problems.append("too long")
    low = body.lower()
    for b in BANNED:
        if b in low:
            problems.append(f"prediction/advice wording: {b!r}")
    if shadow is False and any(w in low for w in SHADOW_WORDS):
        problems.append("calls a tradable proposal a shadow/research-only signal")
    allowed = [d for d in (_dec(n) for n in numbers(facts_text)) if d is not None]
    unsupported = []
    for n in numbers(_LIST_MARK.sub("", body)):
        d = _dec(n)
        if d is None or not any(_rounds_to(a, d) for a in allowed):
            unsupported.append(n)
    if unsupported:
        problems.append("numbers not in the trail: " + ", ".join(dict.fromkeys(unsupported)))
    return Verdict(not problems, list(dict.fromkeys(unsupported)), problems)
