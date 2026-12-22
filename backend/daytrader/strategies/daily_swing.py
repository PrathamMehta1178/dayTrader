"""Daily-bar swing strategies (research track R6, longer horizon).

A daily strategy looks at the bar of day i (signal at that day's close, using rows <= i only)
and may fire a side. The trade is entered at the NEXT session's open; the research simulator
(`research/daily.py`) handles fills, the disaster stop, overnight gaps and costs.

Each strategy defines:
- `signal(df, i)`: "long" / "short" / None, from rows <= i.
- `stop_distance(df, i)`: planned risk per share (price units) from rows <= i. The stop level is
  fixed at signal time (close_i -/+ distance); R is measured in this planned risk.
- `exit_at_close(df, j, entry_i, side)`: decided at the close of day j (rows <= j), executed at
  the next open.
- `max_hold_days`: time exit after this many closes held (executed at the next open).

Not part of `default_strategies()`: these are research-only and are never traded live.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import Side


def _wilder(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(alpha=1 / period, adjust=False).mean()


def prepare_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Causal daily indicators (every value at row i uses rows <= i only)."""
    df = df.copy()
    c = df["close"]
    df["sma5"] = c.rolling(5).mean()
    df["sma200"] = c.rolling(200).mean()
    delta = c.diff()
    gain, loss = _wilder(delta.clip(lower=0), 2), _wilder(-delta.clip(upper=0), 2)
    df["rsi2_ag"], df["rsi2_al"] = gain, loss  # Wilder state, for intraday (proxy-close) updates
    rs = gain / loss.replace(0, np.nan)
    df["rsi2"] = (100 - 100 / (1 + rs)).where(loss > 0, 100.0)
    df.loc[df.index[0], "rsi2"] = np.nan
    prev_c = c.shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    df["atr14"] = _wilder(tr, 14)
    df.loc[df.index[:14], "atr14"] = np.nan  # warm-up
    df["hh20"] = c.rolling(20).max()  # highest close of the last 20 sessions, incl. today
    df["ll20"] = c.rolling(20).min()
    return df


def _rsi_from(ag: pd.Series, al: pd.Series) -> pd.Series:
    rs = ag / al.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).where(al > 0, 100.0)


def add_close_proxy(df: pd.DataFrame, proxy: pd.Series) -> pd.DataFrame:
    """Indicators as they would read at ~15:50 on each day, with `proxy` (the last price before the
    close auction) standing in for that day's close. Row t uses real closes through t-1 and the
    proxy at t, so a market-on-close order can be decided before the close. Needs prepare_daily()."""
    df = df.copy()
    p = proxy.reindex(df.index).astype(float)
    c = df["close"]
    df["close_p"] = p
    for n in (5, 200):
        df[f"sma{n}_p"] = (c.shift(1).rolling(n - 1).sum() + p) / n
    d = p - c.shift(1)
    ag = df["rsi2_ag"].shift(1) * 0.5 + d.clip(lower=0) * 0.5
    al = df["rsi2_al"].shift(1) * 0.5 + (-d).clip(lower=0) * 0.5
    df["rsi2_p"] = _rsi_from(ag, al).where(p.notna())
    df["atr14_prev"] = df["atr14"].shift(1)
    return df


class DailyStrategy(ABC):
    name: str = "daily"
    max_hold_days: int = 10

    @abstractmethod
    def signal(self, df: pd.DataFrame, i: int) -> Side | None: ...

    @abstractmethod
    def stop_distance(self, df: pd.DataFrame, i: int) -> float: ...

    def exit_at_close(self, df: pd.DataFrame, j: int, entry_i: int, side: Side) -> bool:
        return False


@dataclass
class RSI2Params:
    side: Side = "long"
    rsi_entry: float = 10.0  # long: rsi2 < 10; short: rsi2 > 100 - 10
    stop_atr: float = 2.5
    max_hold_days: int = 10


class RSI2MeanReversion(DailyStrategy):
    """Short-term pullback in a long-term trend (Connors-style).

    Long: close > SMA200 and RSI(2) < 10. Exit at the next open after a close > SMA5, or after
    `max_hold_days` closes. Short is the mirror (close < SMA200, RSI(2) > 90, exit on close < SMA5)."""

    def __init__(self, p: RSI2Params | None = None) -> None:
        self.p = p or RSI2Params()
        self.name = f"rsi2_{self.p.side}"
        self.max_hold_days = self.p.max_hold_days

    def signal(self, df: pd.DataFrame, i: int) -> Side | None:
        c, sma200, rsi = df["close"].iat[i], df["sma200"].iat[i], df["rsi2"].iat[i]
        if not (np.isfinite(sma200) and np.isfinite(rsi) and np.isfinite(df["atr14"].iat[i])):
            return None
        if self.p.side == "long" and c > sma200 and rsi < self.p.rsi_entry:
            return "long"
        if self.p.side == "short" and c < sma200 and rsi > 100 - self.p.rsi_entry:
            return "short"
        return None

    def stop_distance(self, df: pd.DataFrame, i: int) -> float:
        return float(self.p.stop_atr * df["atr14"].iat[i])

    def exit_at_close(self, df: pd.DataFrame, j: int, entry_i: int, side: Side) -> bool:
        c, sma5 = df["close"].iat[j], df["sma5"].iat[j]
        return bool(c > sma5) if side == "long" else bool(c < sma5)


@dataclass
class BreakoutParams:
    side: Side = "long"
    lookback: int = 20  # new N-day closing high (long) / low (short)
    stop_atr: float = 2.0  # initial disaster stop
    trail_atr: float = 3.0  # chandelier: exit after a close more than this many ATRs off the best close
    max_hold_days: int = 40


class NDayBreakout(DailyStrategy):
    """N-day closing-high breakout (long) / closing-low breakdown (short) with an ATR stop and a
    close-based chandelier trailing exit."""

    def __init__(self, p: BreakoutParams | None = None) -> None:
        self.p = p or BreakoutParams()
        if self.p.lookback != 20:
            raise ValueError("prepare_daily only provides 20-day highs/lows")
        self.name = f"breakout{self.p.lookback}_{self.p.side}"
        self.max_hold_days = self.p.max_hold_days

    def signal(self, df: pd.DataFrame, i: int) -> Side | None:
        if i < 1 or not np.isfinite(df["atr14"].iat[i]):
            return None
        c = df["close"].iat[i]
        hh_prev, ll_prev = df["hh20"].iat[i - 1], df["ll20"].iat[i - 1]
        if not (np.isfinite(hh_prev) and np.isfinite(ll_prev)):
            return None
        if self.p.side == "long" and c > hh_prev:  # close above the prior 20 sessions' closes
            return "long"
        if self.p.side == "short" and c < ll_prev:
            return "short"
        return None

    def stop_distance(self, df: pd.DataFrame, i: int) -> float:
        return float(self.p.stop_atr * df["atr14"].iat[i])

    def exit_at_close(self, df: pd.DataFrame, j: int, entry_i: int, side: Side) -> bool:
        closes = df["close"].to_numpy()[entry_i : j + 1]
        atr = df["atr14"].iat[j]
        if side == "long":
            return bool(closes[-1] < closes.max() - self.p.trail_atr * atr)
        return bool(closes[-1] > closes.min() + self.p.trail_atr * atr)


class RSI2MeanReversionMOC(RSI2MeanReversion):
    """RSI(2) pullback decided at ~15:50 from the proxy close and entered market-on-close the same day
    (instead of the next open). The stop distance uses the previous day's ATR (known at 15:50).
    With `moc_exit`, the SMA5 exit is also decided at 15:50 and filled at that day's close."""

    def __init__(self, p: RSI2Params | None = None, moc_exit: bool = False) -> None:
        super().__init__(p)
        self.moc_exit = moc_exit
        self.name = f"rsi2moc{'2' if moc_exit else ''}_{self.p.side}"

    def signal(self, df: pd.DataFrame, i: int) -> Side | None:
        c, sma200, rsi = df["close_p"].iat[i], df["sma200_p"].iat[i], df["rsi2_p"].iat[i]
        if not (np.isfinite(c) and np.isfinite(sma200) and np.isfinite(rsi) and np.isfinite(df["atr14_prev"].iat[i])):
            return None
        if self.p.side == "long" and c > sma200 and rsi < self.p.rsi_entry:
            return "long"
        if self.p.side == "short" and c < sma200 and rsi > 100 - self.p.rsi_entry:
            return "short"
        return None

    def stop_distance(self, df: pd.DataFrame, i: int) -> float:
        return float(self.p.stop_atr * df["atr14_prev"].iat[i])

    def exit_at_proxy(self, df: pd.DataFrame, j: int, side: Side) -> bool:
        c, sma5 = df["close_p"].iat[j], df["sma5_p"].iat[j]
        if not (np.isfinite(c) and np.isfinite(sma5)):
            return False
        return bool(c > sma5) if side == "long" else bool(c < sma5)
