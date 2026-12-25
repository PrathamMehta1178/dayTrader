"""Deterministic explanation built only from the facts. Used when Ollama is down, slow,
or writes something the validator rejects."""

from __future__ import annotations

from .facts import Facts, fmt, money, price


def _names(cs) -> str:
    return ", ".join(c.name for c in cs)


def rationale(f: Facts) -> str:
    side = "long" if f.side == "long" else "short"
    when = f" at {f.time} ET" if f.time else ""
    head = f"{f.symbol} {side} ({f.strategy}){when}: entry {price(f.entry)}, stop {price(f.stop)}, target {price(f.target)}"
    if f.reward_risk is not None:
        head += f" ({fmt(f.reward_risk, 2)}R reward to risk)"
    sents = [head + "."]
    if f.shares:
        sents.append(f"Size {f.shares} shares, {fmt(f.risk_per_share)} risk per share, max loss {money(f.max_loss)} if stopped.")
    setup = f.group("setup")
    if setup:
        ok = [c for c in setup if c.passed]
        sents.append(f"Strategy checks passed ({len(ok)} of {len(setup)}): {_names(ok)}." if ok else "No strategy checks passed.")
    if f.ml:
        m = f.ml
        bits = []
        if m.get("expected_r") is not None:
            bits.append(f"{m.get('score_label') or 'expected R'} {fmt(m['expected_r'], 3)}")
        if m.get("threshold") is not None:
            bits.append(f"vs threshold {fmt(m['threshold'], 3)}")
        verdict = "" if m.get("passed") is None else (" (passed)" if m["passed"] else " (below threshold)")
        if bits:
            sents.append("Model: " + " ".join(bits) + verdict + ".")
        if f.contributions:
            up = [c["label"] for c in f.contributions if c["contribution"] > 0]
            down = [c["label"] for c in f.contributions if c["contribution"] <= 0]
            drivers = []
            if up:
                drivers.append("helped by " + ", ".join(up))
            if down:
                drivers.append("held back by " + ", ".join(down))
            sents.append("Model drivers: " + "; ".join(drivers) + ".")
    else:
        sents.append("No model score for this setup.")
    if f.is_shadow and f.shadow_reason:
        sents.append(f"Recorded as a shadow signal, not a trade: {f.shadow_reason}.")
    return " ".join(sents)


def risks(f: Facts) -> list[str]:
    out = []
    for c in f.failed:
        out.append(f"{c.name} failed" + (f": {c.detail}" if c.detail else f" (needs {c.threshold})"))
    for c in f.contributions:
        if c["contribution"] < 0:
            out.append(f"the model counts {c['label']} against this setup")
    if not f.is_shadow:
        out.append(f"a move through the stop at {price(f.stop)} costs up to {money(f.max_loss)} before slippage")
    return out[:4]


def explain(f: Facts) -> str:
    rs = risks(f)
    text = rationale(f)
    if rs:
        text += "\n\nRisks to watch:\n" + "\n".join(f"- {r}" for r in rs)
    return text
