#!/usr/bin/env python3
"""
Higher-timeframe trend from EMA crossover on OHLC (Close).

Used to filter lower-timeframe entries: longs only when HTF trend is bullish
(EMA fast > EMA slow), shorts only when bearish. Works with any HTF interval
supported by `INTERVAL_MS` (e.g. 1h, 4h). Bars before the slow EMA is meaningful
yield trend 0 (no alignment / skip).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest_futures import INTERVAL_MS


def ema_trend_directions(
    ohlc_htf: pd.DataFrame,
    *,
    ema_fast: int,
    ema_slow: int,
) -> np.ndarray:
    """
    Per HTF bar trend after that bar's close: 1 = bull, -1 = bear, 0 = warmup or flat.

    Trend is evaluated at each bar using EMAs of Close up to and including that bar.
    First index with non-zero trend is typically >= ema_slow - 1.
    """
    n = len(ohlc_htf)
    if n == 0:
        return np.array([], dtype=np.int8)
    close = ohlc_htf["Close"].astype(float)
    ema_f = close.ewm(span=ema_fast, adjust=False).mean()
    ema_s = close.ewm(span=ema_slow, adjust=False).mean()
    out = np.zeros(n, dtype=np.int8)
    start = max(ema_slow - 1, 0)
    for i in range(start, n):
        ef, es = ema_f.iloc[i], ema_s.iloc[i]
        if pd.isna(ef) or pd.isna(es):
            continue
        if ef > es:
            out[i] = 1
        elif ef < es:
            out[i] = -1
    return out


def trend_htf_for_each_base_bar(
    ohlc_base: pd.DataFrame,
    interval_base: str,
    ohlc_htf: pd.DataFrame,
    interval_htf: str,
    trend_by_htf_pos: np.ndarray,
) -> np.ndarray:
    """
    For each base bar, HTF trend from the last fully closed HTF candle at base entry close.

    Entry time = base open + base interval (bar close UTC). Uses merge_asof backward on
    HTF candle close times vs that entry close.
    """
    n_base = len(ohlc_base)
    n_htf = len(ohlc_htf)
    if n_base == 0 or n_htf == 0:
        return np.zeros(n_base, dtype=np.int8)
    if len(trend_by_htf_pos) != n_htf:
        raise ValueError("trend_by_htf_pos length must match ohlc_htf")

    htf_ms = INTERVAL_MS[interval_htf]
    base_ms = INTERVAL_MS[interval_base]

    htf_index = pd.DatetimeIndex(ohlc_htf.index)
    if htf_index.tz is None:
        htf_index = htf_index.tz_localize("UTC")
    else:
        htf_index = htf_index.tz_convert("UTC")
    close_times_htf = htf_index + pd.Timedelta(milliseconds=htf_ms)

    right = pd.DataFrame(
        {
            "close_time": close_times_htf,
            "trend": trend_by_htf_pos.astype(np.int8),
        }
    ).sort_values("close_time")

    base_idx = pd.DatetimeIndex(ohlc_base.index)
    if base_idx.tz is None:
        base_idx = base_idx.tz_localize("UTC")
    else:
        base_idx = base_idx.tz_convert("UTC")
    entry_closes = base_idx + pd.Timedelta(milliseconds=base_ms)

    left = pd.DataFrame(
        {
            "entry_close": entry_closes,
            "pos": np.arange(n_base, dtype=np.int64),
        }
    ).sort_values("entry_close")

    merged = pd.merge_asof(
        left,
        right,
        left_on="entry_close",
        right_on="close_time",
        direction="backward",
    )
    merged = merged.sort_values("pos")
    return merged["trend"].fillna(0).astype(np.int8).values


def trend_label(t: int) -> str:
    if t == 1:
        return "up"
    if t == -1:
        return "down"
    return "neutral"
