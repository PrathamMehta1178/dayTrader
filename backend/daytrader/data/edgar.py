"""SEC EDGAR 8-K filings per symbol: the historical catalyst and earnings source for R9.

Why: Alpaca's free news API only returns headlines from 2026-04-29 on (see data/news.py), so it
cannot mark catalysts in 2016-2025. Every US-listed company must file a Form 8-K within four business
days of a material event, and earnings releases are furnished under 8-K Item 2.02 ("Results of
Operations and Financial Condition"), usually within minutes of the press release. EDGAR records
the exact acceptance time (UTC), so a filing can be dated causally: it counts for a decision at
time t only if `accepted_at < t`.

- `is_earnings`: Item 2.02 is among the filing's items.
- Any 8-K (all items) is the "news" proxy: sparser than a headline feed (no analyst notes, no
  rumours), but timestamped and consistent from 2016 to today.
- ETFs (SPY, QQQ, IWM) have no 8-Ks.

Source: the free submissions API (data.sec.gov/submissions/CIK##########.json, plus its older
pages). SEC asks for <= 10 requests/s and a descriptive User-Agent; we send a generic client name.
Rows accepted on or after the research holdout start (2026-10-01) are dropped as soon as each
response is parsed and are never written to disk. Amendments (8-K/A) are ignored.
Caveats: tickers map to CIKs with today's SEC ticker list, plus PREDECESSORS for names whose
filer changed in a reorganisation (checked by hand: the 2016+ Item 2.02 count per year was < 3).
Foreign private issuers (ARM; SHOP before 2025) file 6-K, not 8-K, so they get no catalysts from
EDGAR. A point-in-time S&P 500 with delisted names would need a historical ticker map.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

USER_AGENT = "dayTrader-research/0.1 (academic research script)"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
HOLDOUT_START = pd.Timestamp("2026-10-01", tz="America/New_York")
KEEP_FROM = pd.Timestamp("2015-06-01", tz="America/New_York")
MIN_INTERVAL_S = 0.25  # 4 requests/s, well under SEC's 10/s
FORMS = ("8-K",)
# Earlier filer CIKs of the same listed company (holding-company reorganisations).
PREDECESSORS = {
    "AVGO": [1649338],  # Broadcom Ltd / Broadcom Pte. Ltd. (until 2018)
    "DIS": [1001039],  # TWDC Enterprises 18 (The Walt Disney Company until 2019)
    "MRVL": [1058057],  # Marvell Technology Group Ltd (until 2021)
    "XOM": [34088],  # Exxon Mobil Corp (until the 2026 holding company)
}
COLUMNS = ["accession", "form", "filing_date", "accepted_at", "items", "is_earnings"]


def _dir() -> Path:
    from ..config import get_settings

    return get_settings().cache_dir / "edgar"


def _path(symbol: str) -> Path:
    return _dir() / "8k" / f"{symbol}.parquet"


class _Http:
    def __init__(self, min_interval: float = MIN_INTERVAL_S) -> None:
        import requests

        self.s = requests.Session()
        self.s.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
        self.min_interval = min_interval
        self._last = 0.0
        self.requests = 0

    def get_json(self, url: str):
        delay = 2.0
        for _ in range(8):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.requests += 1
            try:
                r = self.s.get(url, timeout=30)
            except Exception:
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            if r.status_code == 404:
                return None
            if r.status_code in (403, 429) or r.status_code >= 500:
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"EDGAR request failed: {url}")


def ticker_map(http: _Http | None = None) -> dict[str, int]:
    """Current ticker -> CIK (cached once). Class shares use '-' at the SEC (BRK-B); '.' is mapped."""
    p = _dir() / "company_tickers.json"
    if not p.exists():
        j = (http or _Http()).get_json(TICKERS_URL)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(j))
    j = json.loads(p.read_text())
    out: dict[str, int] = {}
    for v in j.values():
        out.setdefault(v["ticker"].upper(), int(v["cik_str"]))
    return out


def parse_filings(cols: dict) -> pd.DataFrame:
    """Columnar EDGAR 'filings' block -> 8-K rows (accepted before the holdout)."""
    if not cols or not cols.get("form"):
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(
        {
            "accession": cols["accessionNumber"],
            "form": cols["form"],
            "filing_date": cols["filingDate"],
            "accepted_at": cols["acceptanceDateTime"],
            "items": cols.get("items", [""] * len(cols["form"])),
        }
    )
    df = df[df["form"].isin(FORMS)].copy()
    df["accepted_at"] = pd.to_datetime(df["accepted_at"], utc=True, errors="coerce")
    df = df[df["accepted_at"].notna()]
    df = df[(df["accepted_at"] < HOLDOUT_START) & (df["accepted_at"] >= KEEP_FROM)]  # never keep holdout rows
    df["items"] = df["items"].fillna("").astype(str)
    df["is_earnings"] = df["items"].map(is_earnings_items)
    return df[COLUMNS].reset_index(drop=True)


def is_earnings_items(items: str) -> bool:
    return "2.02" in [x.strip() for x in str(items).split(",")]


def fetch_8k(cik: int, http: _Http) -> pd.DataFrame:
    j = http.get_json(SUBMISSIONS_URL.format(name=f"CIK{cik:010d}.json"))
    if j is None:
        return pd.DataFrame(columns=COLUMNS)
    parts = [parse_filings(j["filings"]["recent"])]
    for f in j["filings"].get("files", []):
        if f.get("filingTo", "9999") < KEEP_FROM.strftime("%Y-%m-%d"):
            continue  # an older page entirely before the window
        jj = http.get_json(SUBMISSIONS_URL.format(name=f["name"]))
        if jj:
            parts.append(parse_filings(jj))
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(parts, ignore_index=True).drop_duplicates("accession")
    return df.sort_values("accepted_at").reset_index(drop=True)


def download_8k(symbols: list[str], progress: Callable[[str], None] | None = print, refresh: bool = False) -> dict[str, int]:
    http = _Http()
    tmap = ticker_map(http)
    out = {}
    for k, sym in enumerate(symbols, 1):
        p = _path(sym)
        if p.exists() and not refresh:
            continue
        cik = tmap.get(sym.upper().replace(".", "-"))
        ciks = ([cik] if cik else []) + PREDECESSORS.get(sym.upper(), [])
        parts = [d for c in ciks if len(d := fetch_8k(c, http))]
        df = (
            pd.concat(parts, ignore_index=True).drop_duplicates("accession").sort_values("accepted_at").reset_index(drop=True)
            if parts else pd.DataFrame(columns=COLUMNS)
        )
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p)
        out[sym] = len(df)
        if progress:
            progress(f"[{k}/{len(symbols)}] {sym}: cik={cik} {len(df)} 8-Ks, {int(df['is_earnings'].sum()) if len(df) else 0} with Item 2.02")
    return out


def load_8k(symbol: str) -> pd.DataFrame:
    p = _path(symbol)
    if not p.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_parquet(p)
    df["accepted_at"] = pd.to_datetime(df["accepted_at"], utc=True)
    return df


def coverage(symbols: list[str]) -> pd.DataFrame:
    rows = []
    for s in symbols:
        df = load_8k(s)
        if len(df):
            y = df["accepted_at"].dt.tz_convert("America/New_York").dt.year
            rows.append(pd.DataFrame({"year": y, "symbol": s, "earn": df["is_earnings"].to_numpy(dtype=bool)}))
    if not rows:
        return pd.DataFrame(columns=["filings", "earnings", "symbols"])
    a = pd.concat(rows)
    g = a.groupby("year")
    return pd.DataFrame({"filings": g.size(), "earnings": g["earn"].sum(), "symbols": g["symbol"].nunique()})


def events_array(df: pd.DataFrame, earnings_only: bool = False) -> np.ndarray:
    d = df[df["is_earnings"]] if earnings_only else df
    return np.sort(pd.to_datetime(d["accepted_at"], utc=True).to_numpy(dtype="datetime64[ns]"))
