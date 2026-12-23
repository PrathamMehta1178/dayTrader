"""A session from an injected sessionmaker (API, tests) or the process-wide proposal store."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

from sqlalchemy.orm import Session


@contextmanager
def session_for(factory: Callable[[], Session] | None = None) -> Iterator[Session]:
    """Commit on success, roll back on error. Without a factory, uses proposals.session_scope."""
    if factory is None:
        from .proposals.db import session_scope

        with session_scope() as s:
            yield s
        return
    s = factory()
    try:
        yield s
        s.commit()
    except BaseException:
        s.rollback()
        raise
    finally:
        s.close()
