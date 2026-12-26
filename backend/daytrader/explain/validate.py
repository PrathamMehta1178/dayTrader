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
# predictions and advice in other words
BANNED_RE = re.compile(
    r"\b(?:(?:is |are )?(?:going|expected|likely|set|poised|bound) to|should|will|could easily)\s+(?:(?!be\b)\w+\s+)?"
    r"(?:rise|climb|rally|jump|gain|fall|drop|sink|reach|hit|win|succeed|pay off|move higher|move lower)\b"
    r"|\beasy (?:win|winner|money|trade)\b|\b(?:great|good|excellent|strong) opportunity\b"
    r"|\b(?:take|make|worth taking) (?:this|the) trade\b|\bnothing to worry about\b|\b(?:no|zero|low|little) risk\b"
)
_WRONG_SIDE = {
    "long": re.compile(r"\bshort (?:position|trade|setup|entry|proposal|signal|sale)\b|\b(?:going|sell|selling|sold) short\b"),
    "short": re.compile(r"\blong (?:position|trade|setup|entry|proposal|signal)\b|\bgoing long\b"),
}
_ALL_PASSED = re.compile(r"\ball (?:of )?(?:the |its )?checks (?:have |were |are )?pass|\bpass(?:ed|es)? (?:all|every) (?:of )?(?:the |its )?checks?\b")
_LEVEL = re.compile(
    r"\b(entry|stop|target)(?: price| loss| level)?(?: is| was)?(?: set)?(?: at| of| near| around|:| =)?\s*"
    r"\$?(\d[\d,]*(?:\.\d+)?)(?![\d.,]*\s*(?:r\b|%|shares))"
)
_LOSS = re.compile(
    r"\b(?:loss(?:es)?|limit(?:s|ing)? (?:the |your )?(?:max(?:imum)? )?(?:risk|loss)|risking|risks)(?: if the stop is hit)?"
    r"(?: is| of| to| at|:)*\s*\$(\d[\d,]*(?:\.\d+)?)"
)
# "pushed down by A and B" / "A and B pushed the score up"
_DRIVER_BY = re.compile(r"\b(?:pushed|pulled|dragged|driven|held|brought) (?:the score )?(up|down|back) by ([^.\n;]*?)(?=\.\s|\.$|\n|;|,? but |,? while |$)")
_DRIVER_DID = re.compile(r"([^\n;]*?)\b(?:pushed|pulled|dragged|brought) (?:the |its |it )?(?:model )?(?:score )?(up|down)\b(?! by)")
_CLAUSE = re.compile(r"\.\s| but | while |, and ")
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


def _wrong_drivers(low: str, drivers: dict[str, float]) -> list[str]:
    """Model drivers the text says pushed the score the opposite way."""
    claims = [(m.group(2), m.group(1) == "up") for m in _DRIVER_BY.finditer(low)]
    claims += [(_CLAUSE.split(m.group(1))[-1], m.group(2) == "up") for m in _DRIVER_DID.finditer(low)]
    out = []
    for label, contribution in drivers.items():
        name = r"\s*".join(re.escape(w) for w in label.lower().split(" (")[0].split())
        if any(re.search(rf"(?<!\w){name}(?!\w)", part) and up != (contribution > 0) for part, up in claims):
            out.append(label)
    return out


def check(
    text: str,
    facts_text: str,
    *,
    shadow: bool | None = None,
    side: str | None = None,
    levels: dict[str, float] | None = None,
    any_failed: bool = False,
    drivers: dict[str, float] | None = None,
    max_loss: float | None = None,
) -> Verdict:
    """`shadow=False` also rejects text that calls a tradable proposal a shadow/research signal.
    `side`, `levels` (entry/stop/target), `any_failed`, `drivers` (model driver label -> SHAP
    contribution) and `max_loss` (dollars) reject text that contradicts them.

    A filter of rules, not a judge of meaning: it catches the listed mistakes, and a wrong statement
    in other words can still pass."""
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
    if m := BANNED_RE.search(low):
        problems.append(f"prediction/advice wording: {m.group(0)!r}")
    if side in _WRONG_SIDE and (m := _WRONG_SIDE[side].search(low)):
        problems.append(f"wrong direction: {m.group(0)!r} for a {side} trade")
    if any_failed and (m := _ALL_PASSED.search(low)):
        problems.append(f"says {m.group(0)!r} but a check failed")
    if drivers and (wrong := _wrong_drivers(low, drivers)):
        problems.append("wrong direction for model driver: " + ", ".join(wrong))
    for num in _LOSS.findall(low) if max_loss is not None else ():
        d = _dec(num)
        if d is not None and not _rounds_to(Decimal(str(max_loss)), d):
            problems.append(f"wrong max loss: ${num}")
    for name, num in _LEVEL.findall(low) if levels else ():
        d = _dec(num)
        if d is not None and not _rounds_to(Decimal(str(levels[name])), d):
            problems.append(f"wrong {name}: {num}")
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
