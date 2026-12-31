"""Turn a proposal's decision trail into a flat list of facts.

The same facts feed the LLM prompt, the deterministic template and the number check:
every number an explanation may use is one that appears in `Facts.text()`.

Input is `Proposal.to_dict()` (a plain dict), so this module needs no database.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
TOP_CONTRIBUTIONS = 3


def fmt(v: Any, nd: int = 4) -> str:
    """Numbers as a person would write them: ints as-is, floats to at most `nd` decimals."""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        s = f"{v:.{nd}f}".rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s
    return str(v)


def price(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.2f}"


def money(v: float | None) -> str:
    if v is None:
        return "n/a"
    return f"-${abs(v):,.2f}" if v < 0 else f"${v:,.2f}"


def et_time(iso: str | None) -> tuple[str, str]:
    """(YYYY-MM-DD, HH:MM) in New York time, or ('', '')."""
    if not iso:
        return "", ""
    try:
        t = datetime.fromisoformat(iso)
    except ValueError:
        return "", ""
    if t.tzinfo is not None:
        t = t.astimezone(NY)
    return t.strftime("%Y-%m-%d"), t.strftime("%H:%M")


@dataclass
class CheckFact:
    group: str  # setup / gate / risk
    name: str
    passed: bool
    value: Any
    threshold: str
    detail: str = ""

    def line(self) -> str:
        v = "" if self.value is None or isinstance(self.value, bool) else f"{fmt(self.value)}, "
        txt = f"{self.name} {'passed' if self.passed else 'FAILED'} ({v}needs {self.threshold})"
        show = self.detail and (not self.passed or self.group == "setup")
        return txt + (f": {self.detail}" if show else "")


@dataclass
class Facts:
    proposal_id: int | None
    symbol: str
    side: str
    strategy: str
    status: str
    date: str
    time: str
    entry: float
    stop: float
    target: float
    shares: int
    risk_per_share: float
    reward_risk: float | None
    max_loss: float
    checks: list[CheckFact] = field(default_factory=list)
    ml: dict[str, Any] | None = None
    contributions: list[dict[str, Any]] = field(default_factory=list)
    shadow_reason: str | None = None
    sizing: dict[str, Any] = field(default_factory=dict)

    @property
    def is_shadow(self) -> bool:
        return self.status == "SHADOW"

    def group(self, g: str) -> list[CheckFact]:
        return [c for c in self.checks if c.group == g]

    @property
    def failed(self) -> list[CheckFact]:
        return [c for c in self.checks if not c.passed]

    def lines(self) -> list[str]:
        side = "long (buy)" if self.side == "long" else "short (sell short)"
        out = [
            f"Symbol: {self.symbol}",
            f"Direction: {side}",
            f"Strategy: {self.strategy}",
            f"Signal bar: {self.date} {self.time} ET".rstrip(),
            f"Status: {self.status}" + (" (shadow signal: recorded for research, not tradable)" if self.is_shadow else ""),
            f"Entry: {price(self.entry)}",
            f"Stop: {price(self.stop)}",
            f"Target: {price(self.target)}",
            f"Risk per share: {fmt(self.risk_per_share)}",
        ]
        if self.reward_risk is not None:
            out.append(f"Reward to risk: {fmt(self.reward_risk, 2)}R")
        out.append(f"Shares: {self.shares}")
        if self.shares:
            out.append(f"Max loss if the stop is hit: {money(self.max_loss)}")
        sz = self.sizing
        if sz.get("risk_dollars") is not None and sz.get("risk_pct") is not None:
            out.append(f"Risk budget: {money(sz['risk_dollars'])} ({fmt(sz['risk_pct'])}% of {money(sz.get('equity'))} equity)")
        if sz.get("binding_constraint"):
            out.append(f"Share count limited by: {sz['binding_constraint']}")
        # strategy checks are the setup itself: list each with its value. Gates and risk
        # checks matter when they fail; passed ones are named only (keeps the prompt short,
        # which is most of the latency on a CPU-only machine)
        for g, title in (("setup", "Strategy checks"), ("gate", "Engine gates"), ("risk", "Risk checks")):
            cs = self.group(g)
            if not cs:
                continue
            n_ok = sum(c.passed for c in cs)
            out.append(f"{title}: {n_ok} of {len(cs)} passed")
            if g == "setup":
                out.extend(f"  - {c.line()}" for c in cs)
            else:
                out.extend(f"  - {c.line()}" for c in cs if not c.passed)
                ok = [c.name for c in cs if c.passed]
                if ok:
                    out.append(f"  - passed: {', '.join(ok)}")
        if self.ml:
            m = self.ml
            parts = []
            if m.get("expected_r") is not None:
                parts.append(f"{m.get('score_label') or 'expected R'} {fmt(m['expected_r'], 3)}")
            if m.get("threshold") is not None:
                parts.append(f"threshold {fmt(m['threshold'], 3)}")
            if m.get("probability") is not None:
                parts.append(f"{m.get('probability_label') or 'probability target first'} {fmt(100 * m['probability'], 1)}%")
            if m.get("passed") is not None:
                parts.append("PASSED" if m["passed"] else "FAILED")
            out.append("Model score: " + ", ".join(parts))
            for c in self.contributions:
                direction = "pushed the score up" if c["contribution"] > 0 else "pushed the score down"
                val = "" if c.get("value") is None else f" (value {fmt(c['value'])})"
                out.append(f"  - model driver {c['label']}{val} {direction}")
        else:
            out.append("Model score: none (no model scored this setup)")
        if self.shadow_reason:
            out.append(f"Why shadow: {self.shadow_reason}")
        return out

    def text(self) -> str:
        return "\n".join(self.lines())


def _checks(group: str, items: Any) -> list[CheckFact]:
    out = []
    for c in items or []:
        if not isinstance(c, dict) or "name" not in c:
            continue
        out.append(
            CheckFact(group, str(c["name"]), bool(c.get("passed")), c.get("value"), str(c.get("threshold", "")),
                      str(c.get("detail") or ""))
        )
    return out


def from_proposal(p: dict[str, Any]) -> Facts:
    """Facts from `Proposal.to_dict()`."""
    trail = p.get("trail") or {}
    setup = trail.get("setup") or {}
    entry, stop, target = float(p["entry"]), float(p["stop"]), float(p["target"])
    rps = abs(entry - stop)
    rr = setup.get("reward_risk")
    if rr is None and rps > 0:
        rr = round(abs(target - entry) / rps, 2)
    shares = int(p.get("shares") or 0)
    day, hhmm = et_time(setup.get("timestamp") or p.get("created_at"))

    checks = _checks("setup", trail.get("checks"))
    # the engine's model gate repeats the ML block; the risk gate repeats the risk checks
    checks += [c for c in _checks("gate", trail.get("gates")) if c.name not in ("model",) or not trail.get("ml")]
    risk = trail.get("risk") or {}
    checks += _checks("risk", risk.get("checks"))

    ml = trail.get("ml") or None
    contribs = []
    if ml:
        cs = [c for c in ml.get("contributions") or [] if isinstance(c, dict) and c.get("contribution") is not None]
        cs.sort(key=lambda c: abs(float(c["contribution"])), reverse=True)
        for c in cs[:TOP_CONTRIBUTIONS]:
            contribs.append({
                "label": str(c.get("label") or c.get("feature")),
                "value": c.get("value"),
                "contribution": float(c["contribution"]),
            })
    sizing = risk.get("sizing") or {}
    return Facts(
        proposal_id=p.get("id"),
        symbol=str(p["symbol"]),
        side=str(p["side"]),
        strategy=str(p["strategy"]),
        status=str(p["status"]),
        date=day,
        time=hhmm,
        entry=entry,
        stop=stop,
        target=target,
        shares=shares,
        risk_per_share=round(rps, 4),
        reward_risk=None if rr is None else float(rr),
        max_loss=round(shares * rps, 2),
        checks=checks,
        ml=ml,
        contributions=contribs,
        shadow_reason=p.get("shadow_reason") or trail.get("shadow_reason"),
        sizing={k: sizing.get(k) for k in ("equity", "risk_pct", "risk_dollars", "binding_constraint")},
    )
