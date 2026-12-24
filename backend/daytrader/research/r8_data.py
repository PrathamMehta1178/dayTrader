"""R8 data: bulk minute-bar downloads for the point-in-time S&P 500 and the coverage report.

- archive: every ticker that is a member at some point in year Y, or in Y+1 (warm-up history for
  joiners), for Y = 2016..2023, into the symbol-year archive (data/historical.py).
- dev: every ticker that is a member at some point in 2024-01-02..2026-09-30, into the shared
  per-day dev cache, sessions 2023-11-15..2026-09-30 (the holdout is never requested).
Each ticker is requested with Alpaca's `asof` set to a day inside its membership, so renamed
tickers resolve to the right company (FB in 2020 = today's META).
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

import pandas as pd

from ..data.historical import ARCHIVE_END, ArchiveDownloader, _cache_path, archive_path, archive_session_closes
from .universe_sp500 import asof_for, load_history, members_on, tickers_between

MARKET = ["SPY"]
ARCHIVE_YEARS = list(range(2016, 2024))
DEV_FIRST, DEV_LAST = date(2023, 11, 15), date(2026, 9, 30)  # warm-up before 2024-01-02 .. last dev day


def archive_units(years: list[int] = ARCHIVE_YEARS, chunk: int = 25) -> list[tuple[int, date | None, list[str]]]:
    """(year, asof, symbols) work units still to download."""
    units = []
    for y in years:
        lo, hi = date(y, 1, 1), date(y, 12, 31)
        names = set(tickers_between(lo, hi)) | set(tickers_between(date(y + 1, 1, 1), date(y + 1, 12, 31)))
        groups: dict[date | None, list[str]] = defaultdict(list)
        for t in sorted(names):
            if not archive_path(t, y).exists():
                groups[asof_for(t, lo, hi)].append(t)
        for m in MARKET:
            if not archive_path(m, y).exists():
                groups[None].append(m)
        for asof, syms in sorted(groups.items(), key=lambda kv: (kv[0] is None, kv[0] or date.min)):
            for k in range(0, len(syms), chunk):
                units.append((y, asof, syms[k:k + chunk]))
    return units


def dev_units(chunk: int = 25) -> tuple[list[date], list[tuple[date | None, list[str]]]]:
    from ..data.calendar import sessions

    days = [s.day for s in sessions(DEV_FIRST, DEV_LAST)]
    groups: dict[date | None, list[str]] = defaultdict(list)
    for t in tickers_between(date(2024, 1, 2), DEV_LAST):
        if not all(_cache_path(t, d).exists() for d in (days[0], days[len(days) // 2], days[-1])):
            groups[asof_for(t, date(2024, 1, 2), DEV_LAST)].append(t)
    units = []
    for asof, syms in sorted(groups.items(), key=lambda kv: kv[0] or date.min):
        for k in range(0, len(syms), chunk):
            units.append((asof, syms[k:k + chunk]))
    return days, units


def download(kind: str = "archive", per_minute: float = 150, threads: int = 3, years: list[int] | None = None,
             log=print) -> None:
    dl = ArchiveDownloader(per_minute=per_minute, log=log)
    t0 = time.time()
    lock = threading.Lock()
    done = {"units": 0, "syms": 0, "bars": 0}
    if kind == "archive":
        units = archive_units(years or ARCHIVE_YEARS)
        sessions = sorted(archive_session_closes(date(2016, 1, 1), ARCHIVE_END))
        work = [(lambda u=u: sum(dl.archive_year(u[2], u[0], u[1], sessions).values())) for u in units]
        labels = [f"{u[0]} asof={u[1]} {u[2][0]}..{u[2][-1]} ({len(u[2])})" for u in units]
        nsyms = [len(u[2]) for u in units]
    else:
        days, units = dev_units()
        work = [(lambda u=u: dl.dev_days(u[1], days, u[0])) for u in units]
        labels = [f"dev asof={u[0]} {u[1][0]}..{u[1][-1]} ({len(u[1])})" for u in units]
        nsyms = [len(u[1]) for u in units]
    total_syms = sum(nsyms)
    log(f"[{kind}] {len(units)} units, {total_syms} symbol-units to download, {per_minute}/min, {threads} threads")
    with ThreadPoolExecutor(max_workers=threads) as ex:
        futs = {ex.submit(w): k for k, w in enumerate(work)}
        for f in as_completed(futs):
            k = futs[f]
            try:
                bars = f.result()
                err = ""
            except Exception as exc:  # keep going; the unit is retried on the next run
                bars, err = 0, f" FAILED {exc!r}"
            with lock:
                done["units"] += 1
                done["syms"] += nsyms[k]
                done["bars"] += bars
                el = time.time() - t0
                eta = el / done["syms"] * (total_syms - done["syms"]) if done["syms"] else float("nan")
                log(f"[{kind}] {done['units']}/{len(units)} units, {done['syms']}/{total_syms} symbols, "
                    f"{done['bars']:,} bars, {dl.requests:,} requests ({dl.requests / max(el, 1) * 60:.0f}/min), "
                    f"{el / 60:.0f} min elapsed, ETA {eta / 60:.0f} min | {labels[k]}{err}")
    log(f"[{kind}] finished in {(time.time() - t0) / 60:.0f} min")


def coverage() -> pd.DataFrame:
    """Per year: members (point in time, any day of the year), members with archive/dev bars, and
    the share of member-days with bars. Missing names are the remaining survivorship gap."""
    from ..config import get_settings

    h = load_history()
    rows = []
    for y in range(2016, 2027):
        lo, hi = date(y, 1, 1), min(date(y, 12, 31), DEV_LAST)
        names = tickers_between(lo, hi)
        have, missing = [], []
        for t in names:
            if y <= ARCHIVE_END.year:
                p = archive_path(t, y)
                ok = p.exists() and pd.read_parquet(p, columns=["close"]).shape[0] > 0
            else:
                d = get_settings().cache_dir / "sip_split" / t
                ok = d.exists() and any(f.name.startswith(str(y)) and f.stat().st_size > 2000 for f in d.iterdir())
            (have if ok else missing).append(t)
        mid = members_on(date(y, 6, 30), h)
        rows.append({"year": y, "members_any_day": len(names), "with_bars": len(have),
                     "missing": len(missing), "coverage": len(have) / len(names),
                     "members_jun30": len(mid), "missing_names": " ".join(missing)})
    return pd.DataFrame(rows)
