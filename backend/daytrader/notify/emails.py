"""Email contents: plain text + simple inline-styled HTML. Pure functions of plain dicts
(`Proposal.to_dict()`, the EOD summary), so they are easy to test and preview."""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..explain.facts import NY, from_proposal, money, price
from ..explain.template import explain as template_explain

PREFIX = "[dayTrader]"
FOOTER = "Paper trading only: fake money. Approvals happen on the dashboard, never by email."


@dataclass
class Email:
    subject: str
    text: str
    html: str
    kind: str  # proposal / event / eod / digest / test
    key: str  # de-duplication key: the same key is never sent twice
    proposal_id: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def _e(s: Any) -> str:
    return html.escape("" if s is None else str(s))


def _et(iso: str | None, with_date: bool = False) -> str:
    if not iso:
        return "n/a"
    t = datetime.fromisoformat(iso)
    if t.tzinfo is not None:
        t = t.astimezone(NY)
    return t.strftime("%Y-%m-%d %H:%M ET" if with_date else "%H:%M ET")


def link(dashboard_url: str, proposal_id: int) -> str:
    return f"{dashboard_url.rstrip('/')}/proposals/{proposal_id}"


def _action(p: dict) -> str:
    return "BUY" if p["side"] == "long" else "SELL SHORT"


def _page(title: str, rows: list[tuple[str, str]], blocks: list[str], button: tuple[str, str] | None = None) -> str:
    trs = "".join(
        f'<tr><td style="padding:2px 12px 2px 0;color:#666">{_e(k)}</td><td style="padding:2px 0"><b>{_e(v)}</b></td></tr>'
        for k, v in rows
    )
    btn = (
        f'<p><a href="{_e(button[1])}" style="display:inline-block;padding:8px 14px;background:#1f6feb;color:#fff;'
        f'text-decoration:none;border-radius:6px">{_e(button[0])}</a></p>'
        if button
        else ""
    )
    return (
        '<!doctype html><html><body style="font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;'
        'font-size:14px;color:#111;max-width:640px">'
        f'<h2 style="margin:0 0 8px">{_e(title)}</h2>'
        f'<table style="border-collapse:collapse">{trs}</table>'
        + "".join(blocks)
        + btn
        + f'<p style="color:#888;font-size:12px;margin-top:16px">{_e(FOOTER)}</p></body></html>'
    )


def _pre(text: str, title: str | None = None) -> str:
    head = f'<h3 style="margin:16px 0 4px">{_e(title)}</h3>' if title else ""
    return head + f'<p style="white-space:pre-wrap;margin:0">{_e(text)}</p>'


def _text(title: str, rows: list[tuple[str, str]], blocks: list[str], url: str | None = None) -> str:
    out = [title, ""] + [f"{k}: {v}" for k, v in rows]
    for b in blocks:
        out += ["", b]
    if url:
        out += ["", f"Open in the dashboard: {url}"]
    out += ["", "--", FOOTER]
    return "\n".join(out)


def explanation_of(p: dict) -> tuple[str, str]:
    """(text, source) with source 'LLM' / 'template'. Falls back to the template if the
    explainer has not written one yet."""
    meta = (p.get("trail") or {}).get("explanation") or {}
    if p.get("rationale"):
        return p["rationale"], "LLM" if meta.get("source") == "llm" else "template"
    return template_explain(from_proposal(p)), "template"


def plan_rows(p: dict) -> list[tuple[str, str]]:
    f = from_proposal(p)
    rows = [
        ("Plan", f"{_action(p)} {p['shares']} {p['symbol']}"),
        ("Strategy", p["strategy"]),
        ("Entry / stop / target", f"{price(f.entry)} / {price(f.stop)} / {price(f.target)}"),
        ("Reward:risk", "n/a" if f.reward_risk is None else f"{f.reward_risk:.2f}R"),
        ("Max loss if stopped", money(f.max_loss)),
    ]
    if p.get("ml_score") is not None:
        label = ((p.get("trail") or {}).get("ml") or {}).get("score_label") or "expected R"
        rows.append((f"Model score ({label})", f"{p['ml_score']:.3f}"))
    return rows


def proposal_key(p: dict) -> str:
    """created_at makes it survive a database reset (replay reuses ids)."""
    created_as = (p.get("audit") or [{}])[0].get("to_status") or p["status"]
    return f"proposal:{p['id']}:{created_as}:{p.get('created_at')}"


def proposal_email(p: dict, dashboard_url: str) -> Email:
    shadow = p["status"] == "SHADOW"
    expl, source = explanation_of(p)
    url = link(dashboard_url, p["id"])
    what = "SHADOW signal" if shadow else "NEW proposal"
    subject = f"{PREFIX} {what}: {_action(p)} {p['shares']} {p['symbol']} @ {price(p['entry'])} ({p['strategy']})"
    if not shadow:
        subject += f", expires {_et(p.get('expires_at'))}"
    rows = plan_rows(p)
    rows.append(("Signal", _et(p.get("created_at"), with_date=True)))
    if shadow:
        rows.append(("Why shadow", p.get("shadow_reason") or "n/a"))
    else:
        rows.append(("Expires", _et(p.get("expires_at"), with_date=True)))
    title = f"{what} #{p['id']}: {_action(p)} {p['shares']} {p['symbol']}"
    blocks_t = [f"Explanation ({source}):\n{expl}"]
    blocks_h = [_pre(expl, f"Explanation ({source})")]
    return Email(
        subject,
        _text(title, rows, blocks_t, url),
        _page(title, rows, blocks_h, ("Review on the dashboard", url)),
        "proposal",
        proposal_key(p),
        p["id"],
        {"explanation_source": source},
    )


EVENT_TITLES = {
    "FILLED": "Filled",
    "CLOSED": "Closed",
    "CANCELLED": "Cancelled",
    "EXPIRED": "Expired",
    "APPROVED": "Approved",
    "REJECTED": "Rejected",
    "SUBMITTED": "Order submitted",
}


def event_email(p: dict, event: dict, dashboard_url: str) -> Email:
    """A trade event: `event` is an AuditEvent.to_dict() (to_status, note, actor, at)."""
    to = event["to_status"]
    order = (p.get("orders") or [{}])[-1] if p.get("orders") else {}
    url = link(dashboard_url, p["id"])
    head = EVENT_TITLES.get(to, to.title())
    rows: list[tuple[str, str]] = []
    if to == "FILLED":
        qty = order.get("filled_qty") or p["shares"]
        fill = order.get("filled_avg_price")
        subject = f"{PREFIX} Filled: {_action(p)} {qty} {p['symbol']} @ {price(fill)}"
        rows = [("Filled", f"{qty} @ {price(fill)}"), ("Stop / target", f"{price(p['stop'])} / {price(p['target'])}")]
        if fill is not None:
            rows.append(("Max loss if stopped", money(round(qty * abs(float(fill) - p["stop"]), 2))))
    elif to == "CLOSED":
        pnl = order.get("realized_pnl")
        reason = order.get("exit_reason") or "closed"
        sign = "+" if pnl is not None and pnl >= 0 else ""
        pnl_s = "n/a" if pnl is None else sign + money(pnl)
        subject = f"{PREFIX} Closed ({reason}): {p['symbol']} {pnl_s}"
        rows = [
            ("Exit", f"{reason} @ {price(order.get('exit_price'))}"),
            ("Entry fill", price(order.get("filled_avg_price"))),
            ("Shares", str(order.get("filled_qty") or p["shares"])),
            ("Realized P&L", pnl_s),
        ]
    else:
        subject = f"{PREFIX} {head}: {p['symbol']} #{p['id']}" + (f" ({event['note']})" if event.get("note") else "")
        rows = [("Plan", f"{_action(p)} {p['shares']} {p['symbol']} @ {price(p['entry'])}")]
        if event.get("note"):
            rows.append(("Reason", event["note"]))
    rows += [("Strategy", p["strategy"]), ("When", _et(event.get("at"), with_date=True)), ("By", event.get("actor") or "")]
    title = f"{head}: {p['symbol']} (proposal #{p['id']})"
    return Email(
        subject, _text(title, rows, [], url), _page(title, rows, [], ("Open on the dashboard", url)),
        "event", f"event:{p['id']}:{to}:{event.get('at')}",
        p["id"], {"to_status": to},
    )


def eod_email(s: dict, dashboard_url: str) -> Email:
    """`s` from summary.eod_summary()."""
    pnl = s["realized_pnl"]
    pnl_s = ("+" if pnl >= 0 else "") + money(pnl)
    subject = (
        f"{PREFIX} End of day {s['date']}: {s['proposed']} proposed, {s['approved']} approved, "
        f"{s['filled']} filled, P&L {pnl_s}"
    )
    rows = [
        ("Proposals shown", str(s["proposed"])),
        ("Approved / rejected / expired", f"{s['approved']} / {s['rejected']} / {s['expired']}"),
        ("Filled / closed / cancelled", f"{s['filled']} / {s['closed']} / {s['cancelled']}"),
        ("Realized P&L", pnl_s),
        ("Shadow signals", str(s["shadow"])),
    ]
    trade_lines = [
        f"#{t['id']} {t['symbol']} {t['side']} {t['strategy']}: {t['status']}"
        + (f", {t['exit_reason']} {('+' if t['pnl'] >= 0 else '') + money(t['pnl'])}" if t.get("pnl") is not None else "")
        for t in s["trades"]
    ]
    shadow_lines = [f"{code}: {n}" for code, n in s["shadow_reasons"].items()]
    blocks_t, blocks_h = [], []
    if trade_lines:
        blocks_t.append("Proposals:\n" + "\n".join(trade_lines))
        blocks_h.append(_pre("\n".join(trade_lines), "Proposals"))
    if shadow_lines:
        blocks_t.append("Shadow signals by reason:\n" + "\n".join(shadow_lines))
        blocks_h.append(_pre("\n".join(shadow_lines), "Shadow signals by reason"))
    title = f"End of day {s['date']}"
    url = dashboard_url.rstrip("/") + "/"
    return Email(
        subject, _text(title, rows, blocks_t, url), _page(title, rows, blocks_h, ("Open the dashboard", url)),
        "eod", f"eod:{s['date']}", None, {"summary": s},
    )


def digest_email(items: list[Email]) -> Email:
    """Rate limit overflow: several emails folded into one."""
    subject = f"{PREFIX} {len(items)} more alerts: " + "; ".join(i.subject.removeprefix(PREFIX).strip() for i in items[:3])
    if len(items) > 3:
        subject += "; ..."
    text = "\n\n==========\n\n".join(i.text for i in items)
    inner = "".join(
        f'<div style="border-top:1px solid #ddd;margin-top:12px;padding-top:8px">'
        f'<p style="white-space:pre-wrap">{_e(i.text)}</p></div>'
        for i in items
    )
    body = f"<!doctype html><html><body style=\"font-family:Arial,sans-serif;max-width:640px\"><h2>{len(items)} alerts</h2>{inner}</body></html>"
    return Email(subject[:200], text, body, "digest", "digest:" + ",".join(i.key for i in items))


def alert_email(key: str, subject: str, lines: list[str], dashboard_url: str) -> Email:
    """Operations alert (end-of-day flatten, broker reconciliation). `key` de-duplicates."""
    url = dashboard_url.rstrip("/") + "/broker"
    title = f"Action needed: {subject}"
    body = "\n".join(f"- {x}" for x in lines)
    return Email(
        f"{PREFIX} ALERT: {subject}"[:200], _text(title, [], [body], url),
        _page(title, [], [_pre(body)], ("Open positions & orders", url)), "alert", f"alert:{key}",
    )  # fmt: skip


def test_email(transport: str) -> Email:
    now = datetime.now(NY).strftime("%Y-%m-%d %H:%M:%S ET")
    rows = [("Sent", now), ("Transport", transport)]
    title = "dayTrader test email"
    msg = "If you can read this, alerts work."
    return Email(f"{PREFIX} Test email ({now})", _text(title, rows, [msg]), _page(title, rows, [_pre(msg)]), "test",
                 f"test:{now}")
