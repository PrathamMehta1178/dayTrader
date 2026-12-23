"""Notification log: one row per email (sent, written to the outbox, batched or failed).
The unique `key` is what makes alerts idempotent across poll overlaps and restarts.

Its own declarative base, so it needs no change to the proposal models; the table lives
in the same database and is created on first use."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Engine, Integer, String, Text, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from ..proposals.models import UTCDateTime


class NotifyBase(DeclarativeBase):
    pass


class NotificationLog(NotifyBase):
    __tablename__ = "notifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    key: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    kind: Mapped[str] = mapped_column(String(16))
    proposal_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    subject: Mapped[str] = mapped_column(Text)
    transport: Mapped[str] = mapped_column(String(16))  # smtp / outbox / batched / failed
    detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    at: Mapped[datetime] = mapped_column(UTCDateTime, index=True)


def ensure_table(bind: Engine) -> None:
    NotifyBase.metadata.create_all(bind)


def already(s: Session, key: str) -> bool:
    return s.scalar(select(NotificationLog.id).where(NotificationLog.key == key)) is not None
