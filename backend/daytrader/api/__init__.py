"""Dashboard API (FastAPI): REST + websocket. See app.create_app and events.publish."""

from .events import publish, publish_proposal

__all__ = ["create_app", "publish", "publish_proposal"]


def create_app(*args, **kwargs):
    from .app import create_app as _create_app

    return _create_app(*args, **kwargs)
