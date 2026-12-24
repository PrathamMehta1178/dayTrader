"""Point-in-time S&P 500 membership and GICS sector (R8, issue #72).

Source data (fetched once, normalised by `build_history`, committed as
`backend/research_sp500_history.csv`; the file header names the exact URLs):
- membership intervals: github.com/fja05680/sp500, "S&P 500 Ticker Intervals.csv"
  (ticker, company, start_date, end_date), built from the Wikipedia changes table and
  cross-checked against index snapshots by its author. `end_date` is the first day the name is
  no longer a member (exclusive), so FB ends 2022-06-09 and META starts 2022-06-09.
- sectors: github.com/datasets/s-and-p-500-companies, `data/constituents.csv`, one git snapshot
  per month from 2015-07 to 2026-12. A ticker's sector is the one in the LATEST snapshot that
  lists it. Removed names keep the sector they had when they left.

Decisions (noted in the PR):
- One taxonomy for all days: today's 11 GICS sectors. Older labels are mapped
  ("Telecommunication Services" -> "Communication Services", etc.). A name's sector does not
  change over time here, so per-sector models see stable groups; the 2018 Communication Services
  reshuffle (GOOGL, META, NFLX, DIS ...) and 2023 (V, MA to Financials) use the newer label for
  the whole sample. Sector is descriptive context, not a return-bearing signal, so this is a
  mild look-ahead we accept and state.
- Tickers are the ones used at the time (FB before 2022-06-09, META after). Alpaca resolves a
  ticker to its company with the `asof` request parameter, so the downloader asks for each
  ticker as of a day inside its membership interval (see data/historical.py).
"""

from __future__ import annotations

import csv
import glob
from datetime import date
from functools import lru_cache
from pathlib import Path

import pandas as pd

from ..config import BACKEND

HISTORY_FILE = BACKEND / "research_sp500_history.csv"
FIRST_DAY = date(2015, 1, 1)  # intervals ending before this are dropped

SECTORS = [
    "Communication Services", "Consumer Discretionary", "Consumer Staples", "Energy", "Financials",
    "Health Care", "Industrials", "Information Technology", "Materials", "Real Estate", "Utilities",
]
SECTOR_ALIASES = {
    "Telecommunication Services": "Communication Services",
    "Telecommunications Services": "Communication Services",
    "Alternative Carriers": "Communication Services",
    "Regional Banks": "Financials",
}
# Tickers no snapshot lists (short-lived share classes and spin-offs). Filled by hand.
MANUAL_SECTORS = {
    "CMCSK": "Communication Services", "CPRI": "Consumer Discretionary", "FBIN": "Industrials",
    "FCPT": "Real Estate", "JEF": "Financials", "MBC": "Industrials", "SOLS": "Materials",
    "TFCF": "Communication Services", "TFCFA": "Communication Services",
    "UA.C": "Consumer Discretionary", "WCG": "Health Care",
}
SOURCES = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Ticker%20Intervals.csv",
    "https://github.com/datasets/s-and-p-500-companies/commits/main/data/constituents.csv (one snapshot per month)",
)


def normalise_sector(s: str) -> str:
    s = s.strip()
    return SECTOR_ALIASES.get(s, s)


def build_history(intervals_csv: str | Path, snapshot_dir: str | Path, out: Path = HISTORY_FILE) -> pd.DataFrame:
    """Normalise the downloaded sources into `out` (one row per membership interval)."""
    sector: dict[str, tuple[str, str]] = {}
    for f in sorted(glob.glob(str(Path(snapshot_dir) / "*.csv"))):  # files are named YYYY-MM.csv
        month = Path(f).stem
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                sym, sec = (r.get("Symbol") or "").strip(), (r.get("GICS Sector") or r.get("Sector") or "").strip()
                if sym and sec:
                    sector[sym] = (normalise_sector(sec), f"snapshot {month}")
    rows = []
    with open(intervals_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            end = r["end_date"].strip()
            if end and date.fromisoformat(end) < FIRST_DAY:
                continue
            t = r["ticker"].strip()
            sec, src = sector.get(t, (MANUAL_SECTORS.get(t, ""), "manual" if t in MANUAL_SECTORS else "missing"))
            rows.append({"ticker": t, "company": r["company"].strip(), "start_date": r["start_date"].strip(),
                         "end_date": end, "sector": sec, "sector_source": src})
    df = pd.DataFrame(rows).sort_values(["ticker", "start_date"]).reset_index(drop=True)
    bad = sorted(set(df.loc[~df["sector"].isin(SECTORS), "ticker"]))
    if bad:
        raise ValueError(f"tickers without a GICS sector: {bad}")
    header = [
        "# Point-in-time S&P 500 membership intervals with GICS sector (R8, issue #72).",
        f"# Membership: {SOURCES[0]}",
        f"# Sectors: {SOURCES[1]}; latest snapshot listing the ticker, mapped to today's 11 sectors.",
        "# A ticker is a member on day d when start_date <= d < end_date (end_date empty = still a member).",
        f"# Intervals ending before {FIRST_DAY} are dropped. Built by research/universe_sp500.py::build_history.",
    ]
    with open(out, "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(header) + "\n")
        df.to_csv(fh, index=False)
    load_history.cache_clear()
    return df


@lru_cache(maxsize=1)
def load_history(path: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path or HISTORY_FILE, comment="#", dtype=str, keep_default_na=False)
    df["start"] = pd.to_datetime(df["start_date"]).dt.date
    df["end"] = [date.fromisoformat(e) if e else date.max for e in df["end_date"]]
    return df


def members_on(day: date, history: pd.DataFrame | None = None) -> list[str]:
    """Tickers in the index on `day` (as they were named that day). Uses only intervals that
    started on or before `day`, so no future member is ever returned."""
    h = load_history() if history is None else history
    m = (h["start"] <= day) & (day < h["end"])
    return sorted(set(h.loc[m, "ticker"]))


def sector_of(sym: str, day: date | None = None, history: pd.DataFrame | None = None) -> str | None:
    """GICS sector of `sym` (today's taxonomy, see module doc). With `day`, None unless `sym` was a
    member on that day."""
    h = load_history() if history is None else history
    rows = h[h["ticker"] == sym]
    if day is not None:
        rows = rows[(rows["start"] <= day) & (day < rows["end"])]
    if rows.empty:
        return None
    return str(rows.iloc[-1]["sector"])


def membership_intervals(sym: str, history: pd.DataFrame | None = None) -> list[tuple[date, date]]:
    h = load_history() if history is None else history
    rows = h[h["ticker"] == sym]
    return list(zip(rows["start"], rows["end"]))


def member_mask(symbols: pd.Series, days: pd.Series, history: pd.DataFrame | None = None) -> pd.Series:
    """Vectorised: True where symbols[i] was a member on days[i]."""
    h = load_history() if history is None else history
    out = pd.Series(False, index=symbols.index)
    for sym, idx in symbols.groupby(symbols).groups.items():
        d = days.loc[idx]
        ok = pd.Series(False, index=idx)
        for s, e in membership_intervals(sym, h):
            ok |= (d >= s) & (d < e)
        out.loc[idx] = ok
    return out


def tickers_between(start: date, end: date, history: pd.DataFrame | None = None) -> list[str]:
    """Every ticker that was a member on at least one day in [start, end]."""
    h = load_history() if history is None else history
    m = (h["start"] <= end) & (h["end"] > start)
    return sorted(set(h.loc[m, "ticker"]))


def asof_for(sym: str, start: date, end: date, history: pd.DataFrame | None = None) -> date | None:
    """A day inside `sym`'s membership that is closest to the window [start, end]: Alpaca's
    `asof` parameter resolves the ticker to the company that used it on that day."""
    best = None
    for s, e in membership_intervals(sym, history):
        last = date.fromordinal(min(e.toordinal() - 1, end.toordinal()))
        cand = max(s, min(last, end))
        if cand < start:
            gap = (start - cand).days
        elif cand > end:
            gap = (cand - end).days
        else:
            gap = 0
        if best is None or gap < best[0]:
            best = (gap, cand)
    return None if best is None else best[1]
