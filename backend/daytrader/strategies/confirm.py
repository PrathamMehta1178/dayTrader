"""Confirmation entry for VWAP reversion: wait for the price to turn before entering.

R0 found VWAP-reversion entries do *worse* than random entries taken at or after the signal
("catching a falling knife"). Instead of entering on the reversal bar, this arms on the base
signal and enters only when a later bar closes beyond the signal bar's extreme (above its high for
a long, below its low for a short) within `max_wait` bars. If the base stop is touched first, the
signal is void. The stop is re-anchored beyond the lowest low (highest high) since the swing
window, and the target is VWAP at the confirmation bar; the base min reward:risk still applies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import CheckList, Setup, Strategy
from .vwap_reversion import VWAPParams, VWAPReversion


@dataclass
class ConfirmParams:
    max_wait: int = 10  # bars after the signal to wait for confirmation


class ConfirmedVWAPReversion(Strategy):
    name = "vwap_reversion"  # same family, so reports group with the base strategy

    def __init__(self, params: VWAPParams | None = None, confirm: ConfirmParams | None = None, name: str | None = None):
        self.base = VWAPReversion(params)
        self.p = self.base.p
        self.c = confirm or ConfirmParams()
        if name:
            self.name = name

    # Bars where a base signal fired in the previous max_wait bars (necessary condition).
    def prefilter(self, df: pd.DataFrame) -> np.ndarray:
        base = self.base.prefilter(df)
        out = np.zeros(len(df), dtype=bool)
        for k in range(1, self.c.max_wait + 1):
            out[k:] |= base[:-k]
        return out

    def _armed(self, df: pd.DataFrame, j: int, symbol: str, lookup) -> tuple[int, Setup] | None:
        day = df.index[j].date()
        for k in range(j - 1, max(-1, j - self.c.max_wait - 1), -1):
            if df.index[k].date() != day:
                break
            s = lookup(k)
            if s is not None:
                return k, s
        return None

    def _confirm(self, df: pd.DataFrame, j: int, symbol: str, lookup) -> Setup | None:
        row = df.iloc[j]
        if row["minutes_to_close"] < self.p.min_minutes_to_close or pd.isna(row["atr"]) or row["atr"] <= 0:
            return None
        armed = self._armed(df, j, symbol, lookup)
        if armed is None:
            return None
        k, s = armed
        long = s.side == "long"
        hi, lo, cl = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        trigger = hi[k] if long else lo[k]
        # must be the FIRST close beyond the trigger, and the base stop must not have been touched
        between = slice(k + 1, j)
        if long:
            if cl[j] <= trigger or (cl[between] > trigger).any() or (lo[k + 1 : j + 1] <= s.stop).any():
                return None
        elif cl[j] >= trigger or (cl[between] < trigger).any() or (hi[k + 1 : j + 1] >= s.stop).any():
            return None

        atr = float(row["atr"])
        entry = float(cl[j])
        w0 = max(0, k - self.p.swing_bars + 1)
        while df.index[w0].date() != df.index[j].date():
            w0 += 1
        buf = self.p.stop_buffer_atr * atr
        swing = float(lo[w0 : j + 1].min()) - buf if long else float(hi[w0 : j + 1].max()) + buf
        min_risk = max(self.p.min_risk_atr * atr, self.p.min_risk_pct / 100 * entry)
        risk = max(abs(entry - swing), min_risk)
        stop = entry - risk if long else entry + risk
        target = float(row["vwap"])
        rr = (target - entry) / risk if long else (entry - target) / risk

        c = CheckList()
        c.items.extend(s.checks)
        c.add(
            "confirmation",
            True,
            entry,
            f"close {'above' if long else 'below'} signal bar {'high' if long else 'low'} {trigger:.2f}",
            f"Signal at {df.index[k]:%H:%M}, confirmed {j - k} bar(s) later without touching the stop",
        )
        c.add("time_window_confirm", True, int(row["minutes_to_close"]), f">= {self.p.min_minutes_to_close} min to close")
        c.add("reward_risk_confirm", rr >= self.p.min_rr, float(rr), f">= {self.p.min_rr}", "Re-measured at the confirmation bar")
        if not c.all_passed:
            return None
        feats = dict(s.features) | {
            "risk_pct": risk / entry * 100,
            "minutes_since_open": float(row["minutes_since_open"]),
            "confirm_bars": float(j - k),
        }
        for key in ("rel_volume", "vwap_dev_pct", "rsi", "atr_pct"):
            if key in row and pd.notna(row[key]):
                feats[key] = float(row[key])
        return Setup(symbol, self.name, s.side, df.index[j], entry, stop, target, c.items, feats)

    def evaluate(self, df: pd.DataFrame, i: int, symbol: str) -> Setup | None:
        return self._confirm(df, i, symbol, lambda k: self.base.evaluate(df, k, symbol))

    def scan(self, df, symbol, start=None, use_prefilter=True):
        # Evaluate the base signal once per bar instead of up to max_wait times.
        base_mask = self.base.prefilter(df) if use_prefilter else np.ones(len(df), dtype=bool)
        cache: dict[int, Setup | None] = {}

        def lookup(k: int) -> Setup | None:
            if k not in cache:
                cache[k] = self.base.evaluate(df, k, symbol) if base_mask[k] and k >= 1 else None
            return cache[k]

        setups: list[Setup] = []
        seen: set[tuple] = set()
        first = max(1, 0 if start is None else int(df.index.searchsorted(start)))
        mask = np.array(self.prefilter(df), dtype=bool, copy=True) if use_prefilter else np.ones(len(df), dtype=bool)
        mask[:first] = False
        for j in np.flatnonzero(mask):
            s = self._confirm(df, int(j), symbol, lookup)
            if s is None:
                continue
            key = (s.timestamp.date(), s.side)
            if key in seen:
                continue
            seen.add(key)
            setups.append(s)
        return setups
