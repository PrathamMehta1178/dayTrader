"""Send an Email through Gmail SMTP (STARTTLS + app password), or, with no credentials,
write it to the outbox directory as .eml (full MIME message) + .html (for a browser).

The password is only ever handed to smtplib.login; it is never logged or written out."""

from __future__ import annotations

import logging
import re
import smtplib
import ssl
from collections.abc import Callable
from datetime import datetime
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path
from typing import Any

from .emails import Email

log = logging.getLogger("daytrader.notify")


class Mailer:
    def __init__(
        self,
        *,
        user: str = "",
        password: str = "",
        to: str = "",
        host: str = "smtp.gmail.com",
        port: int = 587,
        outbox: Path | str = "outbox",
        smtp_factory: Callable[..., Any] = smtplib.SMTP,
        timeout: float = 20.0,
    ) -> None:
        self.user = user.strip()
        self._password = password.replace(" ", "")  # Google shows app passwords in groups of 4
        self.to = (to or user).strip()
        self.host = host
        self.port = port
        self.outbox = Path(outbox)
        self.smtp_factory = smtp_factory
        self.timeout = timeout

    @classmethod
    def from_settings(cls, settings: Any = None, **kw: Any) -> Mailer:
        if settings is None:
            from ..config import get_settings

            settings = get_settings()
        return cls(
            user=settings.smtp_user, password=settings.smtp_app_password, to=settings.alert_to,
            host=settings.smtp_host, port=settings.smtp_port, outbox=settings.outbox_dir, **kw,
        )

    @property
    def enabled(self) -> bool:
        """True when SMTP credentials are configured; otherwise emails go to the outbox."""
        return bool(self.user and self._password and self.to)

    @property
    def transport(self) -> str:
        return f"smtp ({self.host}:{self.port})" if self.enabled else f"outbox ({self.outbox})"

    def message(self, email: Email) -> EmailMessage:
        m = EmailMessage()
        m["Subject"] = email.subject
        m["From"] = f"dayTrader <{self.user or 'daytrader@localhost'}>"
        m["To"] = self.to or "trader@localhost"
        m["Date"] = formatdate(localtime=True)
        m["Message-ID"] = make_msgid(domain="daytrader.local")
        m.set_content(email.text)
        m.add_alternative(email.html, subtype="html")
        return m

    def send(self, email: Email) -> str:
        """Returns where it went: 'smtp' or the outbox .eml path. Raises on SMTP failure."""
        msg = self.message(email)
        if not self.enabled:
            return str(self.write_outbox(email, msg))
        ctx = ssl.create_default_context()
        with self.smtp_factory(self.host, self.port, timeout=self.timeout) as s:
            s.ehlo()
            s.starttls(context=ctx)
            s.ehlo()
            s.login(self.user, self._password)
            s.send_message(msg)
        log.info("event=email_sent kind=%s key=%s subject=%r", email.kind, email.key, email.subject)
        return "smtp"

    def write_outbox(self, email: Email, msg: EmailMessage | None = None, tag: str = "") -> Path:
        msg = msg or self.message(email)
        self.outbox.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^A-Za-z0-9]+", "-", email.subject.removeprefix("[dayTrader]")).strip("-")[:60]
        stem = f"{datetime.now():%Y%m%d-%H%M%S-%f}-{email.kind}{tag}-{slug}"
        eml = self.outbox / f"{stem}.eml"
        eml.write_bytes(bytes(msg))
        (self.outbox / f"{stem}.html").write_text(email.html, encoding="utf-8")
        log.info("event=email_outbox kind=%s key=%s path=%s subject=%r", email.kind, email.key, eml, email.subject)
        return eml
