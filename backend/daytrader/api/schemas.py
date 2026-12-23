"""Pydantic response/request schemas.

Proposal models allow extra fields so columns added to `Proposal.to_dict()` later
(e.g. by the engine) flow through to the dashboard without an API change.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")


class Health(BaseModel):
    status: str
    time: str
    paper_only: bool
    db: str
    broker_configured: bool
    ws_clients: int
    auth: bool = False  # a dashboard password is set (#23)


class AuditOut(_Open):
    id: int
    at: str | None
    from_status: str | None
    to_status: str
    actor: str
    note: str | None = None


class ProposalSummary(_Open):
    id: int
    symbol: str
    strategy: str
    side: str
    status: str
    created_at: str | None
    expires_at: str | None
    decided_at: str | None = None
    entry: float
    stop: float
    target: float
    shares: int
    ml_score: float | None = None
    model_version: str | None = None
    reject_reason: str | None = None
    risk_per_share: float | None = None
    reward_risk: float | None = None
    has_rationale: bool = False
    last_audit_id: int | None = None


class ProposalList(BaseModel):
    items: list[ProposalSummary]
    count: int


class ProposalDetail(ProposalSummary):
    rationale: str | None = None
    trail: dict[str, Any] = Field(default_factory=dict)
    orders: list[dict[str, Any]] = Field(default_factory=list)
    audit: list[AuditOut] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list, description="actions the dashboard may offer now")


class Decision(BaseModel):
    note: str | None = Field(default=None, max_length=2000)
    shares: int | None = Field(
        default=None, ge=1, le=1_000_000,
        description="approve only: size override, at most what the risk re-check allows",
    )  # fmt: skip


class Bar(BaseModel):
    time: int = Field(description="bar open, unix seconds (UTC)")
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float | None = None


class Level(BaseModel):
    name: str
    price: float
    source: str = Field(description="proposal | features | computed")


class BarsOut(BaseModel):
    proposal_id: int
    symbol: str
    session_date: str
    feed: str
    proposal_time: int | None = Field(description="created_at, unix seconds, for a chart marker")
    bars: list[Bar]
    levels: list[Level]
