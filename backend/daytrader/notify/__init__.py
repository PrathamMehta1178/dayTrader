"""Email alerts (#30, #31): new proposals, trade events and an end-of-day summary, via
Gmail SMTP, or written to backend/outbox/ when no SMTP credentials are configured."""

from .emails import Email
from .mailer import Mailer
from .service import Notifier
from .summary import eod_summary

__all__ = ["Email", "Mailer", "Notifier", "eod_summary"]
