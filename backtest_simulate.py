#!/usr/bin/env python3
"""
Simulated order backtest: Binance USD-M futures, YOLO pattern entries (H&S top/bottom
by default; optional M_Head + W_Bottom with --extended-patterns),
confidence > min_conf. SL = lowest Low (long / bottom patterns) or highest High
(short / top patterns) over candles whose **exact** horizontal pixel spans
(from mplfinance ordinal axes) overlap the YOLO box x-range.
TP = 1R. Entry time = bar *close*
UTC (matches acting on the last closed candle at the chart edge). Entries require
the last close to lie in the bbox vertical price band expanded by a fraction of that
band (default 20% of band per side). One position at a time; no new detections while
in a trade. Writes trades CSV, summary CSV, entry JPEGs.

Optional `--htf-trend-filter 1h` or `4h`: fetch that timeframe and keep only entries
where the side matches EMA(fast) vs EMA(slow) on the last fully closed HTF bar at
entry time (longs: fast>slow, shorts: fast<slow). See `trend_detect.py`.

Optional `--avoid-late-entry`: require longs in the lower part of the YOLO box and
shorts in the upper part (reduces chasing the close); optional `--min-risk-pct` skips
tiny-risk setups.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from backtest_futures import (
    INTERVAL_MS,
    _ensure_utc,
    default_run_dir,
    fetch_futures_klines_range,
    last_calendar_week_bounds_utc,
)
from binance_yolo import (
    CLASSES,
    DEFAULT_CHART_DPI,
    DEFAULT_MODEL,
    YPriceCalibration,
    bbox_xyxy_vertical_price_range,
    render_candles_bgr_exact,
)
from trend_detect import ema_trend_directions, trend_htf_for_each_base_bar, trend_label

from cuda_device import require_cuda_device

# Class ids from binance_yolo.CLASSES
HS_BOTTOM = 0  # "Head and shoulders bottom" -> long
HS_TOP = 1  # "Head and shoulders top" -> short
M_HEAD = 2  # "M_Head" -> short (double top)
W_BOTTOM = 5  # "W_Bottom" -> long (double bottom)

# SL: min Low in bbox x-range for longs; max High for shorts
PATTERN_LONG_IDS = frozenset((HS_BOTTOM, W_BOTTOM))
PATTERN_SHORT_IDS = frozenset((HS_TOP, M_HEAD))

HS_ONLY_IDS = frozenset((HS_BOTTOM, HS_TOP))
EXTENDED_PATTERN_IDS = frozenset((HS_BOTTOM, HS_TOP, M_HEAD, W_BOTTOM))


@dataclass
class Trade:
    trade_id: int
    pattern: str
    side: str  # long / short
    confidence: float
    entry_time_utc: datetime
    entry_price: float
    sl_price: float
    tp_price: float
    risk_usdt: float
    exit_time_utc: datetime | None
    exit_price: float | None
    exit_reason: str  # tp | sl | eod
    pnl_usdt: float
    trend_htf: str = ""  # up | down | neutral | "" when not using HTF filter


def bar_indices_from_bbox_x_pixels(
    x1: float,
    x2: float,
    bar_spans_px: list[tuple[float, float]],
) -> tuple[int, int] | None:
    """
    Inclusive bar indices whose [x_left, x_right] pixel spans overlap the bbox
    horizontal range [x1, x2] (YOLO xyxy in pixels, same as saved figure).
    """
    if not bar_spans_px:
        return None
    lo, hi = sorted([float(x1), float(x2)])
    idxs = [
        j
        for j, (a, b) in enumerate(bar_spans_px)
        if not (b < lo or a > hi)
    ]
    if not idxs:
        return None
    return min(idxs), max(idxs)


def sl_from_pattern_ohlc(
    chunk: pd.DataFrame,
    cls_id: int,
    i0: int,
    i1: int,
) -> float | None:
    """Long patterns: min Low in [i0,i1]; short patterns: max High in [i0,i1]."""
    sub = chunk.iloc[i0 : i1 + 1]
    if sub.empty:
        return None
    if cls_id in PATTERN_LONG_IDS:
        return float(sub["Low"].min())
    if cls_id in PATTERN_SHORT_IDS:
        return float(sub["High"].max())
    return None


def bar_close_utc(open_ts: pd.Timestamp, interval: str) -> datetime:
    """UTC datetime when the kline closes (= open + interval)."""
    delta = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    t = open_ts + delta
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t.to_pydatetime()


def current_price_in_expanded_bbox(
    y1: float,
    y2: float,
    cal: YPriceCalibration,
    price: float,
    padding_frac: float,
) -> bool:
    """
    True if `price` lies in [lo, hi] expanded by padding_frac * (hi - lo) on each
    side (bbox vertical span in price + 20% of that span per side when padding=0.2).
    """
    lo, hi = bbox_xyxy_vertical_price_range(y1, y2, cal)
    span = hi - lo
    pad = padding_frac * span
    return (lo - pad) <= price <= (hi + pad)


def price_vertical_fraction_in_bbox(
    y1: float,
    y2: float,
    cal: YPriceCalibration,
    price: float,
) -> float | None:
    """
    Where `price` sits in the **unpadded** bbox vertical price band: 0 = bottom (low),
    1 = top (high). Used to avoid late longs (buying top of box) and late shorts.
    """
    lo, hi = bbox_xyxy_vertical_price_range(y1, y2, cal)
    span = hi - lo
    if span <= 0 or not np.isfinite(span):
        return None
    return float((price - lo) / span)


def pick_entry_box(
    r,
    min_conf: float,
    *,
    allowed_class_ids: frozenset[int],
    max_conf: float | None = None,
    current_price: float | None = None,
    y_cal: YPriceCalibration | None = None,
    bbox_price_padding: float = 0.2,
    require_expanded_bbox_price: bool = True,
) -> tuple[int, float, np.ndarray] | None:
    """
    Best box by confidence among allowed_class_ids, optionally requiring last close
    inside bbox vertical band expanded by bbox_price_padding * band_width (price).
    If max_conf is set, only boxes with min_conf <= conf <= max_conf are considered.
    """
    if r.boxes is None or len(r.boxes) == 0:
        return None
    best: tuple[float, int, np.ndarray] | None = None
    for box in r.boxes:
        cls_id = int(box.cls[0])
        if cls_id not in allowed_class_ids:
            continue
        c = float(box.conf[0])
        if c < min_conf:
            continue
        if max_conf is not None and c > max_conf:
            continue
        xy = box.xyxy[0].detach().cpu().numpy()
        _, y1, _, y2 = [float(v) for v in xy]
        if require_expanded_bbox_price and y_cal is not None and current_price is not None:
            if not current_price_in_expanded_bbox(
                y1, y2, y_cal, current_price, bbox_price_padding
            ):
                continue
        if best is None or c > best[0]:
            best = (c, cls_id, xy)
    if best is None:
        return None
    c, cls_id, xy = best
    return cls_id, c, xy


def pick_hs_box(
    r,
    min_conf: float,
    *,
    max_conf: float | None = None,
    current_price: float | None = None,
    y_cal: YPriceCalibration | None = None,
    bbox_price_padding: float = 0.2,
    require_expanded_bbox_price: bool = True,
) -> tuple[int, float, np.ndarray] | None:
    """Backward-compatible: H&S top/bottom only (classes 0 and 1)."""
    return pick_entry_box(
        r,
        min_conf,
        allowed_class_ids=HS_ONLY_IDS,
        max_conf=max_conf,
        current_price=current_price,
        y_cal=y_cal,
        bbox_price_padding=bbox_price_padding,
        require_expanded_bbox_price=require_expanded_bbox_price,
    )


def resolve_exit_long(sl: float, tp: float, row: pd.Series) -> tuple[str, float]:
    low, high = float(row["Low"]), float(row["High"])
    hit_sl = low <= sl
    hit_tp = high >= tp
    if hit_sl and hit_tp:
        return "sl", sl
    if hit_sl:
        return "sl", sl
    if hit_tp:
        return "tp", tp
    return "", 0.0


def resolve_exit_short(sl: float, tp: float, row: pd.Series) -> tuple[str, float]:
    low, high = float(row["Low"]), float(row["High"])
    hit_sl = high >= sl
    hit_tp = low <= tp
    if hit_sl and hit_tp:
        return "sl", sl
    if hit_sl:
        return "sl", sl
    if hit_tp:
        return "tp", tp
    return "", 0.0


def simulate(
    ohlc: pd.DataFrame,
    week_start: datetime,
    week_end_excl: datetime,
    interval: str,
    window: int,
    width: int,
    height: int,
    dark: bool,
    model: YOLO,
    device: str,
    min_conf: float,
    qty: float,
    annotated_dir: Path,
    image_format: str,
    chart_dpi: float,
    bbox_price_padding: float = 0.2,
    require_expanded_bbox_price: bool = True,
    max_conf: float | None = None,
    allowed_entry_classes: frozenset[int] = HS_ONLY_IDS,
    trend_at_bar: np.ndarray | None = None,
    save_entry_images: bool = True,
    long_max_bbox_frac: float | None = None,
    short_min_bbox_frac: float | None = None,
    min_risk_pct_of_entry: float | None = None,
) -> list[Trade]:
    trades: list[Trade] = []
    trade_id = 0
    in_trade = False
    entry_bar_idx: int = -1

    ws = _ensure_utc(week_start)
    we = _ensure_utc(week_end_excl)

    for i in range(window - 1, len(ohlc)):
        ts = ohlc.index[i]
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")

        if in_trade:
            if i <= entry_bar_idx:
                continue
            row = ohlc.iloc[i]
            t = ohlc.index[i]
            if t.tzinfo is None:
                t = t.tz_localize("UTC")
            else:
                t = t.tz_convert("UTC")
            tr = trades[-1]
            sl, tp = tr.sl_price, tr.tp_price
            if tr.side == "long":
                reason, px = resolve_exit_long(sl, tp, row)
            else:
                reason, px = resolve_exit_short(sl, tp, row)
            if reason:
                pnl = (px - tr.entry_price) * qty if tr.side == "long" else (tr.entry_price - px) * qty
                tr.exit_time_utc = t.to_pydatetime()
                tr.exit_price = px
                tr.exit_reason = reason
                tr.pnl_usdt = pnl
                in_trade = False
            continue  # never run entry logic while position is open

        # flat: entries only inside week
        if ts < ws or ts >= we:
            continue

        chunk = ohlc.iloc[i - window + 1 : i + 1]
        img_bgr, bar_spans_px, y_cal = render_candles_bgr_exact(
            chunk, width, height, dark=dark, dpi=chart_dpi
        )
        current_price = float(chunk["Close"].iloc[-1])
        results = model(img_bgr, device=device, verbose=False, conf=min_conf)
        r0 = results[0]
        picked = pick_entry_box(
            r0,
            min_conf,
            allowed_class_ids=allowed_entry_classes,
            max_conf=max_conf,
            current_price=current_price,
            y_cal=y_cal,
            bbox_price_padding=bbox_price_padding,
            require_expanded_bbox_price=require_expanded_bbox_price,
        )
        if picked is None:
            continue

        cls_id, conf, xy = picked
        x1, y1, x2, y2 = [float(v) for v in xy]
        n = len(chunk)
        idx_rng = bar_indices_from_bbox_x_pixels(x1, x2, bar_spans_px)
        if idx_rng is None:
            continue
        i0, i1 = idx_rng
        sl_raw = sl_from_pattern_ohlc(chunk, cls_id, i0, i1)
        if sl_raw is None:
            continue

        entry = float(chunk["Close"].iloc[-1])
        entry_close_ts = bar_close_utc(ts, interval)
        if cls_id in PATTERN_LONG_IDS:
            side = "long"
            if sl_raw >= entry:
                continue
            risk = entry - sl_raw
            if risk <= 0:
                continue
            tp_price = entry + risk
            sl_price = sl_raw
        elif cls_id in PATTERN_SHORT_IDS:
            side = "short"
            if sl_raw <= entry:
                continue
            risk = sl_raw - entry
            if risk <= 0:
                continue
            tp_price = entry - risk
            sl_price = sl_raw
        else:
            continue

        if long_max_bbox_frac is not None or short_min_bbox_frac is not None:
            frac = price_vertical_fraction_in_bbox(y1, y2, y_cal, entry)
            if frac is not None:
                if side == "long" and long_max_bbox_frac is not None and frac > long_max_bbox_frac:
                    continue
                if side == "short" and short_min_bbox_frac is not None and frac < short_min_bbox_frac:
                    continue

        if min_risk_pct_of_entry is not None and entry > 0:
            if (risk / entry) < min_risk_pct_of_entry:
                continue

        if trend_at_bar is not None:
            tdir = int(trend_at_bar[i])
            if side == "long" and tdir != 1:
                continue
            if side == "short" and tdir != -1:
                continue

        trade_id += 1
        pattern = CLASSES[cls_id]
        t_htf = trend_label(int(trend_at_bar[i])) if trend_at_bar is not None else ""
        tr = Trade(
            trade_id=trade_id,
            pattern=pattern,
            side=side,
            confidence=conf,
            entry_time_utc=entry_close_ts,
            entry_price=entry,
            sl_price=sl_price,
            tp_price=tp_price,
            risk_usdt=risk * qty,
            exit_time_utc=None,
            exit_price=None,
            exit_reason="",
            pnl_usdt=0.0,
            trend_htf=t_htf,
        )
        trades.append(tr)
        in_trade = True
        entry_bar_idx = i

        if save_entry_images:
            annotated_dir.mkdir(parents=True, exist_ok=True)
            plot_bgr = r0.plot()
            tss = pd.Timestamp(entry_close_ts).strftime("%Y-%m-%d_%H-%M-%S")
            ext = ".jpg" if image_format.lower() in ("jpg", "jpeg") else ".png"
            fn = annotated_dir / f"entry_{trade_id:03d}_UTC_{tss}{ext}"
            if ext == ".jpg":
                cv2.imwrite(str(fn), plot_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            else:
                cv2.imwrite(str(fn), plot_bgr)

    # Close any open trade at last bar (mark eod)
    if in_trade and trades:
        tr = trades[-1]
        last_i = len(ohlc) - 1
        row = ohlc.iloc[last_i]
        t = ohlc.index[last_i]
        if t.tzinfo is None:
            t = t.tz_localize("UTC")
        else:
            t = t.tz_convert("UTC")
        exit_px = float(row["Close"])
        if tr.side == "long":
            pnl = (exit_px - tr.entry_price) * qty
        else:
            pnl = (tr.entry_price - exit_px) * qty
        tr.exit_time_utc = t.to_pydatetime()
        tr.exit_price = exit_px
        tr.exit_reason = "eod"
        tr.pnl_usdt = pnl

    return trades


def append_summary_to_results_csv(path: Path, trades: list[Trade]) -> None:
    """Append a second CSV section (metric,value) after trade rows."""
    m = summary_metrics(trades)
    with path.open("a", encoding="utf-8") as f:
        f.write("\n")
        f.write("SUMMARY\n")
        f.write("metric,value\n")
        for k in m:
            f.write(f"{k},{m[k]}\n")


def write_trades_csv(path: Path, trades: list[Trade], qty: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "trade_id",
        "pattern",
        "side",
        "confidence",
        "entry_time_utc",
        "entry_price",
        "sl_price",
        "tp_price",
        "risk_R",
        "exit_time_utc",
        "exit_price",
        "exit_reason",
        "pnl_usdt",
        "qty_base",
        "trend_htf",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for tr in trades:
            w.writerow(
                {
                    "trade_id": tr.trade_id,
                    "pattern": tr.pattern,
                    "side": tr.side,
                    "confidence": f"{tr.confidence:.6f}",
                    "entry_time_utc": tr.entry_time_utc.isoformat() if tr.entry_time_utc else "",
                    "entry_price": f"{tr.entry_price:.8f}",
                    "sl_price": f"{tr.sl_price:.8f}",
                    "tp_price": f"{tr.tp_price:.8f}",
                    "risk_R": "1.0",
                    "exit_time_utc": tr.exit_time_utc.isoformat() if tr.exit_time_utc else "",
                    "exit_price": f"{tr.exit_price:.8f}" if tr.exit_price is not None else "",
                    "exit_reason": tr.exit_reason,
                    "pnl_usdt": f"{tr.pnl_usdt:.4f}",
                    "qty_base": f"{qty:.8f}",
                    "trend_htf": tr.trend_htf,
                }
            )


def summary_metrics(trades: list[Trade]) -> dict[str, str]:
    closed = [t for t in trades if t.exit_reason]
    wins = [t for t in closed if t.pnl_usdt > 0]
    losses = [t for t in closed if t.pnl_usdt < 0]
    flats = [t for t in closed if t.pnl_usdt == 0]
    total_pnl = sum(t.pnl_usdt for t in closed)
    n = len(closed)
    win_rate = len(wins) / n if n else 0.0
    avg_win = sum(t.pnl_usdt for t in wins) / len(wins) if wins else 0.0
    avg_loss = sum(t.pnl_usdt for t in losses) / len(losses) if losses else 0.0
    tp_n = sum(1 for t in closed if t.exit_reason == "tp")
    sl_n = sum(1 for t in closed if t.exit_reason == "sl")
    eod_n = sum(1 for t in closed if t.exit_reason == "eod")
    return {
        "total_trades": str(n),
        "wins": str(len(wins)),
        "losses": str(len(losses)),
        "breakeven": str(len(flats)),
        "win_rate": f"{win_rate:.6f}",
        "total_pnl_usdt": f"{total_pnl:.6f}",
        "avg_win_usdt": f"{avg_win:.6f}",
        "avg_loss_usdt": f"{avg_loss:.6f}",
        "exits_tp": str(tp_n),
        "exits_sl": str(sl_n),
        "exits_eod": str(eod_n),
    }


def write_summary_csv(path: Path, trades: list[Trade]) -> None:
    m = summary_metrics(trades)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(m.keys()))
        w.writeheader()
        w.writerow(m)


def default_sim_dir(
    symbol: str,
    interval: str,
    week_start: datetime,
    week_end_excl: datetime,
    *,
    pattern_tag: str = "HS",
) -> Path:
    base = Path(__file__).resolve().parent / "simulation_outputs"
    d1 = week_start.strftime("%Y-%m-%d")
    last_day = (week_end_excl - timedelta(days=1)).strftime("%Y-%m-%d")
    return base / f"{symbol}_{interval}_{pattern_tag}_sim_{d1}_to_{last_day}_UTC"


def main() -> int:
    p = argparse.ArgumentParser(
        description="YOLO pattern simulated trades (SL=min Low / max High in bbox x-range, 1R TP, entry at bar close UTC)"
    )
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--interval", default="15m")
    p.add_argument("--window", type=int, default=200)
    p.add_argument("--width", type=int, default=1366)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--dark", action="store_true")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument(
        "--device",
        default="0",
        help=(
            "Physical CUDA index when this process sees all GPUs (e.g. 0). "
            "If CUDA_VISIBLE_DEVICES is set (grid workers), use 0 — the launcher picks the GPU."
        ),
    )
    p.add_argument(
        "--min-conf",
        type=float,
        default=0.5,
        help="Minimum confidence for pattern boxes (default 0.5)",
    )
    p.add_argument(
        "--max-conf",
        type=float,
        default=None,
        help="Optional maximum confidence for pattern boxes (inclusive upper bound)",
    )
    p.add_argument(
        "--extended-patterns",
        action="store_true",
        help="Include M_Head (short) and W_Bottom (long) with H&S top/bottom",
    )
    p.add_argument(
        "--htf-trend-filter",
        choices=("none", "1h", "4h"),
        default="none",
        help="Require entry side to align with higher-TF EMA trend (1h/4h: fast>slow => longs only, else shorts)",
    )
    p.add_argument(
        "--htf-ema-fast",
        type=int,
        default=50,
        help="Fast EMA period on HTF for trend (default 50)",
    )
    p.add_argument(
        "--htf-ema-slow",
        type=int,
        default=200,
        help="Slow EMA period on HTF for trend (default 200)",
    )
    p.add_argument("--qty", type=float, default=1.0, help="Position size in base (e.g. BTC)")
    p.add_argument(
        "--extra-days-after-week",
        type=int,
        default=14,
        help="Fetch this many days after week end so TP/SL can resolve",
    )
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument(
        "--chart-dpi",
        type=float,
        default=DEFAULT_CHART_DPI,
        help="Figure DPI for exact width×height chart (must match bar pixel mapping)",
    )
    p.add_argument("--image-format", choices=("jpg", "png"), default="jpg")
    p.add_argument(
        "--bbox-price-padding",
        type=float,
        default=0.2,
        help="Expand bbox vertical price band by this fraction of band width on each side (default 0.2 = 20%%)",
    )
    p.add_argument(
        "--no-bbox-price-check",
        action="store_true",
        help="Do not require last close inside expanded bbox (legacy)",
    )
    p.add_argument("--week-start", default=None)
    p.add_argument("--week-end-excl", default=None)
    p.add_argument(
        "--no-entry-images",
        action="store_true",
        help="Skip writing annotated entry JPEGs (faster grid/batch runs)",
    )
    p.add_argument(
        "--avoid-late-entry",
        action="store_true",
        help="Longs only if close is in lower part of pattern bbox; shorts only in upper part (anti-chase)",
    )
    p.add_argument(
        "--long-max-bbox-frac",
        type=float,
        default=None,
        help="Max vertical fraction in box for longs (0=bottom, 1=top); default 0.55 with --avoid-late-entry",
    )
    p.add_argument(
        "--short-min-bbox-frac",
        type=float,
        default=None,
        help="Min vertical fraction in box for shorts; default 0.45 with --avoid-late-entry",
    )
    p.add_argument(
        "--min-risk-pct",
        type=float,
        default=None,
        help="Skip entry if risk/entry is below this (e.g. 0.001 = 0.1%% of price)",
    )
    args = p.parse_args()

    if args.interval not in INTERVAL_MS:
        print(f"Unsupported interval: {args.interval}", file=sys.stderr)
        return 1
    if args.max_conf is not None and args.min_conf > args.max_conf:
        print("--min-conf must be <= --max-conf", file=sys.stderr)
        return 1
    if not args.model.is_file():
        print(f"Not found: {args.model}", file=sys.stderr)
        return 1

    args.device = require_cuda_device(args.device)

    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    if args.week_start and args.week_end_excl:
        week_start = datetime.fromisoformat(args.week_start.replace("Z", "+00:00"))
        week_end_excl = datetime.fromisoformat(args.week_end_excl.replace("Z", "+00:00"))
        if week_start.tzinfo is None:
            week_start = week_start.replace(tzinfo=timezone.utc)
        if week_end_excl.tzinfo is None:
            week_end_excl = week_end_excl.replace(tzinfo=timezone.utc)
    else:
        week_start, week_end_excl = last_calendar_week_bounds_utc()

    week_start = _ensure_utc(week_start)
    week_end_excl = _ensure_utc(week_end_excl)

    allowed_entry = EXTENDED_PATTERN_IDS if args.extended_patterns else HS_ONLY_IDS
    pattern_tag = "HSMW" if args.extended_patterns else "HS"
    if args.htf_trend_filter != "none":
        pattern_tag = f"{pattern_tag}_t{args.htf_trend_filter}"
    run_dir = args.run_dir or default_sim_dir(
        args.symbol, args.interval, week_start, week_end_excl, pattern_tag=pattern_tag
    )
    annotated_dir = run_dir / "annotated"
    results_csv = run_dir / "results.csv"
    summary_csv = run_dir / "summary.csv"

    iv_ms = INTERVAL_MS[args.interval]
    warmup_ms = (args.window - 1) * iv_ms
    start_ms = int(week_start.timestamp() * 1000) - warmup_ms
    fetch_end = week_end_excl + timedelta(days=args.extra_days_after_week)
    end_ms = int(fetch_end.timestamp() * 1000)

    print(
        f"UTC entry window: {week_start.isoformat()} .. {week_end_excl.isoformat()} (exclusive)",
        flush=True,
    )
    print(f"Fetch klines until {fetch_end.isoformat()} for exits", flush=True)
    print(f"Run directory: {run_dir}", flush=True)

    ohlc = fetch_futures_klines_range(args.symbol, args.interval, start_ms, end_ms)
    if ohlc.empty or len(ohlc) < args.window:
        print("Not enough klines.", file=sys.stderr)
        return 1

    trend_at_bar: np.ndarray | None = None
    if args.htf_trend_filter in ("1h", "4h"):
        htf = args.htf_trend_filter
        htf_ms = INTERVAL_MS[htf]
        # Pull enough HTF history before base warmup so EMA(slow) trend is defined at first entries
        # (e.g. 4h × 200 ≈ 33 days; 15m-only warmup is far too short for 4h EMA200).
        htf_extra_ms = (args.htf_ema_slow + 50) * htf_ms
        htf_start_ms = start_ms - htf_extra_ms
        ohlc_htf = fetch_futures_klines_range(args.symbol, htf, htf_start_ms, end_ms)
        if ohlc_htf.empty:
            print(f"Not enough {htf} klines for trend filter.", file=sys.stderr)
            return 1
        tdir = ema_trend_directions(
            ohlc_htf,
            ema_fast=args.htf_ema_fast,
            ema_slow=args.htf_ema_slow,
        )
        trend_at_bar = trend_htf_for_each_base_bar(
            ohlc,
            args.interval,
            ohlc_htf,
            htf,
            tdir,
        )
        print(
            f"{htf} EMA trend filter: fast={args.htf_ema_fast} slow={args.htf_ema_slow} "
            f"(longs if fast>slow on last closed {htf} bar at entry); "
            f"HTF fetch from {htf_extra_ms // htf_ms} bars before base warmup",
            flush=True,
        )

    long_max_bbox_frac: float | None = args.long_max_bbox_frac
    short_min_bbox_frac: float | None = args.short_min_bbox_frac
    if args.avoid_late_entry:
        if long_max_bbox_frac is None:
            long_max_bbox_frac = 0.55
        if short_min_bbox_frac is None:
            short_min_bbox_frac = 0.45
    if long_max_bbox_frac is not None or short_min_bbox_frac is not None:
        print(
            f"Entry band filter: long max frac={long_max_bbox_frac} short min frac={short_min_bbox_frac}",
            flush=True,
        )
    if args.min_risk_pct is not None:
        print(f"Min risk pct of entry: {args.min_risk_pct}", flush=True)

    model = YOLO(str(args.model))
    trades = simulate(
        ohlc=ohlc,
        week_start=week_start,
        week_end_excl=week_end_excl,
        interval=args.interval,
        window=args.window,
        width=args.width,
        height=args.height,
        dark=args.dark,
        model=model,
        device=args.device,
        min_conf=args.min_conf,
        qty=args.qty,
        annotated_dir=annotated_dir,
        image_format=args.image_format,
        chart_dpi=args.chart_dpi,
        bbox_price_padding=args.bbox_price_padding,
        require_expanded_bbox_price=not args.no_bbox_price_check,
        max_conf=args.max_conf,
        allowed_entry_classes=allowed_entry,
        trend_at_bar=trend_at_bar,
        save_entry_images=not args.no_entry_images,
        long_max_bbox_frac=long_max_bbox_frac,
        short_min_bbox_frac=short_min_bbox_frac,
        min_risk_pct_of_entry=args.min_risk_pct,
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    write_trades_csv(results_csv, trades, args.qty)
    append_summary_to_results_csv(results_csv, trades)
    write_summary_csv(summary_csv, trades)
    print(f"Trades: {len(trades)} → {results_csv}", flush=True)
    print(f"Summary → {summary_csv}", flush=True)
    if not args.no_entry_images:
        print(f"Entry JPEGs → {annotated_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
