"""SQLAlchemy models: Proposal, Order, AuditEvent.

Datetimes are stored as naive UTC (SQLite has no time zones) and come back tz-aware UTC.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, TypeDecorator
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class ProposalStatus(StrEnum):
    PROPOSED = "PROPOSED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    SUBMITTED = "SUBMITTED"
    FILLED = "FILLED"
    CLOSED = "CLOSED"
    CANCELLED = "CANCELLED"
    # A signal the engine recorded for research but did not show to the trader: the
    # strategy is not enabled for live use, or another gate (model, risk, daily budget)
    # failed. Terminal from birth: never alerted, never approvable. The reason is in
    # trail["shadow_reason"] (also exposed as to_dict()["shadow_reason"]).
    SHADOW = "SHADOW"


class UTCDateTime(TypeDecorator):
    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("naive datetime; pass a timezone-aware datetime")
        return value.astimezone(timezone.utc).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect):
        if value is None:
            return None
        return value.replace(tzinfo=timezone.utc)


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


class Base(DeclarativeBase):
    pass


class Proposal(Base):
    __tablename__ = "proposals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(16), index=True)
    strategy: Mapped[str] = mapped_column(String(64))
    side: Mapped[str] = mapped_column(String(8))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, index=True)
    entry: Mapped[float] = mapped_column(Float)
    stop: Mapped[float] = mapped_column(Float)
    target: Mapped[float] = mapped_column(Float)
    shares: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16), index=True, default=ProposalStatus.PROPOSED.value)
    ml_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # {"setup": ..., "checks": [...], "features": {...}, "risk": {...}, "ml": {...} | None}
    trail: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)  # filled later by the LLM
    expires_at: Mapped[datetime] = mapped_column(UTCDateTime, index=True)
    decided_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    reject_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    orders: Mapped[list[Order]] = relationship(
        back_populates="proposal", lazy="selectin", order_by="Order.id", cascade="all, delete-orphan"
    )
    events: Mapped[list[AuditEvent]] = relationship(
        back_populates="proposal", lazy="selectin", order_by="AuditEvent.id", cascade="all, delete-orphan"
    )

    @property
    def order(self) -> Order | None:
        return self.orders[-1] if self.orders else None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict with the full trail, orders and audit log (dashboard API shape)."""
        trail = dict(self.trail or {})
        trail["rationale"] = self.rationale
        return {
            "id": self.id,
            "symbol": self.symbol,
            "strategy": self.strategy,
            "side": self.side,
            "status": self.status,
            "created_at": _iso(self.created_at),
            "expires_at": _iso(self.expires_at),
            "decided_at": _iso(self.decided_at),
            "entry": self.entry,
            "stop": self.stop,
            "target": self.target,
            "shares": self.shares,
            "ml_score": self.ml_score,
            "model_version": self.model_version,
            "rationale": self.rationale,
            "reject_reason": self.reject_reason,
            "shadow_reason": (self.trail or {}).get("shadow_reason"),
            "trail": trail,
            "orders": [o.to_dict() for o in self.orders],
            "audit": [e.to_dict() for e in self.events],
        }


class Order(Base):
    __tablename__ = "orders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    proposal_id: Mapped[int] = mapped_column(ForeignKey("proposals.id"), index=True)
    broker_order_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(16))
    submitted_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    filled_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    filled_qty: Mapped[int | None] = mapped_column(Integer, nullable=True)
    filled_avg_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    exit_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    exit_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    exit_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    realized_pnl: Mapped[float | None] = mapped_column(Float, nullable=True)

    proposal: Mapped[Proposal] = relationship(back_populates="orders")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "proposal_id": self.proposal_id,
            "broker_order_id": self.broker_order_id,
            "status": self.status,
            "submitted_at": _iso(self.submitted_at),
            "filled_at": _iso(self.filled_at),
            "filled_qty": self.filled_qty,
            "filled_avg_price": self.filled_avg_price,
            "exit_price": self.exit_price,
            "exit_at": _iso(self.exit_at),
            "exit_reason": self.exit_reason,
            "realized_pnl": self.realized_pnl,
        }


class AuditEvent(Base):
    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    proposal_id: Mapped[int] = mapped_column(ForeignKey("proposals.id"), index=True)
    at: Mapped[datetime] = mapped_column(UTCDateTime)
    from_status: Mapped[str | None] = mapped_column(String(16), nullable=True)  # None = created
    to_status: Mapped[str] = mapped_column(String(16))
    actor: Mapped[str] = mapped_column(String(64))
    note: Mapped[str | None] = mapped_column(Text, nullable=True)

    proposal: Mapped[Proposal] = relationship(back_populates="events")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "at": _iso(self.at),
            "from_status": self.from_status,
            "to_status": self.to_status,
            "actor": self.actor,
            "note": self.note,
        }


# ---------------------------------------------------------------------------
# Journal (#34). Separate tables (no columns added to existing ones), so `create_all`
# adds them to an existing database without a migration. Rows are deleted with their
# proposal (ON DELETE CASCADE; foreign keys are on for SQLite).
# ---------------------------------------------------------------------------


class JournalEntry(Base):
    """The trader's notes and tags for one proposal (trade, rejected idea or shadow signal)."""

    __tablename__ = "journal_entries"

    proposal_id: Mapped[int] = mapped_column(ForeignKey("proposals.id", ondelete="CASCADE"), primary_key=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime)

    def to_dict(self) -> dict[str, Any]:
        return {"notes": self.notes, "tags": list(self.tags or []), "updated_at": _iso(self.updated_at)}


class HypotheticalOutcome(Base):
    """Cached "what would have happened" for a proposal that never traded (SHADOW, REJECTED,
    EXPIRED, CANCELLED), from the backtest fill simulation on stored bars. Computed lazily,
    once per proposal, after its session is over (see daytrader.journal.outcomes)."""

    __tablename__ = "hypothetical_outcomes"

    proposal_id: Mapped[int] = mapped_column(ForeignKey("proposals.id", ondelete="CASCADE"), primary_key=True)
    computed_at: Mapped[datetime] = mapped_column(UTCDateTime)
    method: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16))  # ok | skipped
    skip_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    outcome: Mapped[str | None] = mapped_column(String(16), nullable=True)  # target | stop | time
    entry_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    entry_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    exit_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    exit_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    net_r: Mapped[float | None] = mapped_column(Float, nullable=True)
    pnl: Mapped[float | None] = mapped_column(Float, nullable=True)  # net $ at the proposal's size; None if unsized
    slippage_bps: Mapped[float | None] = mapped_column(Float, nullable=True)
