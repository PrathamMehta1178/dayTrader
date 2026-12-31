"""Where a result came from: code revision, file hashes and library versions."""

from __future__ import annotations

import hashlib
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .config import BACKEND, ROOT

PACKAGES = ("lightgbm", "numpy", "pandas", "scikit-learn")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except OSError:
        return ""


def git_revision() -> str:
    """Short commit id, with "-dirty" when the package differs from that commit; "" without git."""
    sha = _git("rev-parse", "--short", "HEAD")
    dirty = sha and _git("status", "--porcelain", "--", str(BACKEND / "daytrader"))
    return f"{sha}-dirty" if dirty else sha


def file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def library_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out
