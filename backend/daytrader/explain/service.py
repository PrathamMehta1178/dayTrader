"""Explain a proposal: ask Ollama to restate its trail in plain English, check the answer
is grounded, fall back to the deterministic template, and store the result.

The LLM explains, it never decides: the proposal's status and numbers are already fixed
when this runs. Explanations are written off the engine's hot path (see worker.py).

Stored as `Proposal.rationale` (text) plus `trail["explanation"]` (metadata):
    {"source": "llm" | "template", "model", "generated_at", "latency_ms",
     "fallback_reason", "unsupported_numbers"}
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from . import template
from .facts import Facts, from_proposal
from .ollama import OllamaClient, OllamaError
from .validate import check

log = logging.getLogger("daytrader.explain")

SYSTEM = """You explain trade proposals from a paper-trading day-trade recommender to the trader.
You only restate the facts you are given. The decision is already made; you never decide,
advise, predict prices or outcomes, or add facts that are not given.

Rules:
- Use ONLY information from FACTS.
- Every number you write must appear in FACTS exactly as written there (you may drop
  decimals). Do not calculate, add up or count anything. If unsure, leave the number out.
- No predictions: never say what price will do or how likely success is. No advice.
- Do not interpret why the model scored as it did beyond naming its drivers.
- Plain English for a trader, no markdown headings or bold, under 80 words in total."""

def instructions(f: Facts) -> str:
    """Only ask about what exists: a tradable proposal is never described as research-only,
    and a setup without a model score is not asked what the model said."""
    model = " and what the model said" if f.ml else ""
    if f.is_shadow:
        what = (f"what the setup is and why it fired, the plan (entry, stop, target, size){model}. "
                "Say it was recorded as a shadow signal for research only, and why")
        risks = "failed checks, the reason it is a shadow signal, or model drivers that pushed the score down"
    else:
        what = f"what the setup is and why it fired, the plan (entry, stop, target, size, max loss){model}"
        risks = "failed checks, model drivers that pushed the score down, or the max loss if the stop is hit"
    return (
        "Write two parts:\n"
        f"1. A short paragraph (2-3 sentences): {what}.\n"
        f'2. The line "Risks to watch:" followed by 1-3 lines starting with "- ", taken only from {risks}.'
    )


_RISKS = re.compile(r"\s*\**risks to watch:?\**\s*", re.I)


def tidy(text: str) -> str:
    """Normalize layout: paragraph, blank line, 'Risks to watch:' and one '- ' bullet per line."""
    text = text.strip().replace("**", "")
    m = _RISKS.search(text)
    if not m:
        return text
    head, tail = text[: m.start()].strip(), text[m.end():].strip()
    items = [x.strip(" -*\u2022\t") for x in re.split(r"(?:^|\n|\s)[-*\u2022]\s+", tail) if x.strip(" -*\u2022\t")]
    return head + ("\n\nRisks to watch:\n" + "\n".join(f"- {x}" for x in items) if items else "")


def build_prompt(f: Facts, retry_note: str | None = None) -> tuple[str, str]:
    user = f"FACTS:\n{f.text()}\n\n{instructions(f)}"
    if retry_note:
        user += f"\n\nYour previous answer was rejected: {retry_note}. Rewrite it using only numbers from FACTS."
    return SYSTEM, user


@dataclass
class Explanation:
    text: str
    source: str  # "llm" | "template"
    model: str | None = None
    latency_ms: int | None = None
    fallback_reason: str | None = None
    unsupported_numbers: list[str] = field(default_factory=list)
    attempts: int = 0
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def meta(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("text")
        return d


def explain(p: dict[str, Any], client: OllamaClient | None, *, attempts: int = 2) -> Explanation:
    """Explanation for `Proposal.to_dict()`. Never raises for Ollama problems: returns the
    template with `fallback_reason` instead."""
    f = from_proposal(p)
    if client is None:
        return Explanation(template.explain(f), "template", fallback_reason="llm disabled")
    note: str | None = None
    reason = ""
    unsupported: list[str] = []
    total_ms = 0
    n = 0
    for n in range(1, attempts + 1):
        system, user = build_prompt(f, note)
        try:
            reply = client.chat(system, user)
        except OllamaError as e:
            reason = str(e)
            if "Timeout" in reason:  # already waited the full timeout once: don't double it
                break
            if n < attempts:
                time.sleep(1.0)
            continue
        total_ms += reply.latency_ms
        text = tidy(reply.text)
        v = check(
            text, f.text(), shadow=f.is_shadow, side=f.side,
            levels={"entry": f.entry, "stop": f.stop, "target": f.target},
            any_failed=bool(f.failed), max_loss=round(f.max_loss, 2) if f.shares else None,
            drivers={c["label"]: float(c["contribution"]) for c in f.contributions},
        )
        if v.ok:
            return Explanation(text, "llm", reply.model, total_ms, attempts=n)
        unsupported = v.unsupported
        reason = "; ".join(v.problems)
        note = reason
        log.info("event=explain_rejected proposal_id=%s attempt=%s why=%r", p.get("id"), n, reason)
    log.warning("event=explain_fallback proposal_id=%s why=%r", p.get("id"), reason)
    return Explanation(
        template.explain(f), "template", client.model, total_ms or None, reason or "unknown", unsupported, n
    )


def store(proposal_id: int, e: Explanation, *, session: Session) -> Any:
    """Write rationale + trail["explanation"] in the caller's session. Returns the Proposal."""
    from .. import proposals as P

    p = P.set_rationale(proposal_id, e.text, session=session)
    trail = dict(p.trail or {})
    trail["explanation"] = e.meta()
    p.trail = trail  # reassign so the JSON column is marked dirty
    session.flush()
    return p


def explain_and_store(
    proposal_id: int,
    client: OllamaClient | None,
    *,
    session_factory: Callable[[], Session] | None = None,
    force: bool = False,
    publish: bool = True,
) -> Explanation | None:
    """Load, explain, store and push the update to dashboard clients. Returns None if the
    proposal already has a rationale (unless force)."""
    from .. import proposals as P
    from ..dbutil import session_for

    with session_for(session_factory) as s:
        p = P.get(proposal_id, session=s)
        if p.rationale and not force:
            return None
        d = p.to_dict()
    e = explain(d, client)  # slow part: no session held open
    with session_for(session_factory) as s:
        p = store(proposal_id, e, session=s)
        s.commit()
        if publish:
            try:
                from ..api.events import publish_proposal

                publish_proposal(p, reason=f"rationale@{time.time_ns()}")
            except Exception:
                log.debug("publish failed", exc_info=True)
    log.info(
        "event=explained proposal_id=%s source=%s latency_ms=%s attempts=%s",
        proposal_id, e.source, e.latency_ms, e.attempts,
    )
    return e
