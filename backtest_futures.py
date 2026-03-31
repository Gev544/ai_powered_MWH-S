#!/usr/bin/env python3
"""
Backtest: Binance USD-M futures klines (15m), sliding window chart render,
YOLO pattern detection. Outputs one line per detection:

  <pattern_slug> - <HH:MM>-<DD>-<MM>-<YYYY>   (UTC, time = open of last candle in window)

Uses a single GPU (default cuda:0).
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests
from ultralytics import YOLO

from binance_yolo import CLASSES, DEFAULT_MODEL, render_candles_bgr
from cuda_device import require_cuda_device

FAPI_KLINES = "https://fapi.binance.com/fapi/v1/klines"

INTERVAL_MS = {
    "1m": 60_000,
    "3m": 3 * 60_000,
    "5m": 5 * 60_000,
    "15m": 15 * 60_000,
    "30m": 30 * 60_000,
    "1h": 60 * 60_000,
    "4h": 4 * 60 * 60_000,
    "1d": 24 * 60 * 60_000,
}


def last_calendar_week_bounds_utc(now: datetime | None = None) -> tuple[datetime, datetime]:
    """Previous Mon 00:00 UTC (inclusive) .. this Mon 00:00 UTC (exclusive)."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    start_this = (now - timedelta(days=now.weekday())).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    start_last = start_this - timedelta(days=7)
    end_last_excl = start_this
    return start_last, end_last_excl


def fetch_futures_klines_range(
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame:
    """Paginate Binance futures klines (max 1500 per call)."""
    if interval not in INTERVAL_MS:
        raise ValueError(f"Unsupported interval: {interval}")
    all_rows: list = []
    cur = start_ms
    while cur < end_ms:
        last_err: Exception | None = None
        r = None
        for attempt in range(6):
            try:
                r = requests.get(
                    FAPI_KLINES,
                    params={
                        "symbol": symbol.upper(),
                        "interval": interval,
                        "startTime": cur,
                        "endTime": end_ms - 1,
                        "limit": 1500,
                    },
                    timeout=120,
                )
                r.raise_for_status()
                break
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        if r is None:
            assert last_err is not None
            raise last_err
        batch = r.json()
        if not batch:
            break
        all_rows.extend(batch)
        last_open = batch[-1][0]
        if len(batch) < 1500:
            break
        nxt = last_open + 1
        if nxt <= cur:
            break
        cur = nxt
    if not all_rows:
        return pd.DataFrame()

    cols = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_volume",
        "trades",
        "taker_buy_base",
        "taker_buy_quote",
        "ignore",
    ]
    df = pd.DataFrame(all_rows, columns=cols)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df.set_index("open_time", inplace=True)
    ohlc = df[["open", "high", "low", "close"]].copy()
    ohlc.columns = ["Open", "High", "Low", "Close"]
    ohlc = ohlc[~ohlc.index.duplicated(keep="first")]
    ohlc.sort_index(inplace=True)
    return ohlc


def class_slug(name: str) -> str:
    return name.replace(" ", "_")


def format_detection_line(name: str, ts_utc: datetime) -> str:
    """Pattern - HH:MM-DD-MM-YYYY (UTC)."""
    slug = class_slug(name)
    s = ts_utc.astimezone(timezone.utc).strftime("%H:%M-%d-%m-%Y")
    return f"{slug} - {s}"


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def default_run_dir(
    symbol: str,
    interval: str,
    week_start: datetime,
    week_end_excl: datetime,
) -> Path:
    """Human-readable folder: symbol_interval_<first>_<last>_UTC (last = day before end-excl)."""
    base = Path(__file__).resolve().parent / "backtest_outputs"
    d1 = week_start.strftime("%Y-%m-%d")
    last_day = (week_end_excl - timedelta(days=1)).strftime("%Y-%m-%d")
    return base / f"{symbol}_{interval}_{d1}_to_{last_day}_UTC"


def run_backtest(
    symbol: str,
    interval: str,
    week_start: datetime,
    week_end_excl: datetime,
    window: int,
    width: int,
    height: int,
    dark: bool,
    model_path: Path,
    device: str,
    conf: float,
    out_path: Path | None,
    annotated_dir: Path | None,
    image_format: str = "jpg",
) -> list[str]:
    week_start = _ensure_utc(week_start)
    week_end_excl = _ensure_utc(week_end_excl)

    iv_ms = INTERVAL_MS[interval]
    warmup_ms = (window - 1) * iv_ms
    start_ms = int(week_start.timestamp() * 1000) - warmup_ms
    end_ms = int(week_end_excl.timestamp() * 1000)

    print(
        f"Fetching {symbol} futures {interval} from Binance "
        f"(warmup+week range) …",
        flush=True,
    )
    ohlc = fetch_futures_klines_range(symbol, interval, start_ms, end_ms)
    if ohlc.empty or len(ohlc) < window:
        raise RuntimeError("Not enough klines; check symbol or network.")

    model = YOLO(str(model_path))
    lines: list[str] = []

    ws = week_start
    we = week_end_excl
    mask = np.asarray((ohlc.index >= ws) & (ohlc.index < we), dtype=bool)
    idx_positions = [i for i in range(len(ohlc)) if mask[i]]
    if not idx_positions:
        print("No bars in last-week window.", flush=True)
        return lines

    print(
        f"Bars total={len(ohlc)}, backtest steps={len(idx_positions)}, "
        f"window={window}, device={device}, conf={conf}",
        flush=True,
    )
    if annotated_dir is not None:
        annotated_dir.mkdir(parents=True, exist_ok=True)
        print(f"Annotated images → {annotated_dir}", flush=True)

    saved_images = 0
    for pos in idx_positions:
        i = pos
        if i < window - 1:
            continue
        chunk = ohlc.iloc[i - window + 1 : i + 1]
        last_open = chunk.index[-1]
        if last_open.tzinfo is None:
            last_open = last_open.tz_localize("UTC")
        else:
            last_open = last_open.tz_convert("UTC")

        img_bgr = render_candles_bgr(chunk, width, height, dark=dark)
        results = model(
            img_bgr,
            device=device,
            verbose=False,
            conf=conf,
        )
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue

        for box in r.boxes:
            cls_id = int(box.cls[0])
            c = float(box.conf[0])
            if c < conf:
                continue
            name = CLASSES[cls_id] if cls_id < len(CLASSES) else str(cls_id)
            line = format_detection_line(name, last_open.to_pydatetime())
            lines.append(line)
            print(line, flush=True)

        if annotated_dir is not None:
            plot_bgr = r.plot()
            ts = last_open.strftime("%Y-%m-%d_%H-%M-%S")
            ext = ".jpg" if image_format.lower() in ("jpg", "jpeg") else ".png"
            out_img = annotated_dir / f"UTC_{ts}{ext}"
            if ext == ".jpg":
                cv2.imwrite(
                    str(out_img),
                    plot_bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, 92],
                )
            else:
                cv2.imwrite(str(out_img), plot_bgr)
            saved_images += 1

    if annotated_dir is not None:
        print(f"Saved {saved_images} YOLO-highlighted images.", flush=True)

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        print(f"Wrote {len(lines)} detection lines → {out_path}", flush=True)

    return lines


def main() -> int:
    p = argparse.ArgumentParser(
        description="Backtest YOLO on Binance USD-M futures (sliding 15m windows, last calendar week UTC)"
    )
    p.add_argument("--symbol", default="BTCUSDT", help="Perp symbol, e.g. BTCUSDT")
    p.add_argument("--interval", default="15m")
    p.add_argument("--window", type=int, default=200, help="Candles per chart")
    p.add_argument("--width", type=int, default=1366)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--dark", action="store_true")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument(
        "--device",
        default="0",
        help="CUDA device index only (e.g. 0); CPU inference is disabled",
    )
    p.add_argument("--conf", type=float, default=0.25, help="Min confidence")
    p.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Output folder for this run (default: backtest_outputs/<symbol>_<interval>_..._UTC)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write detection lines to this file (default: <run-dir>/detections.txt)",
    )
    p.add_argument(
        "--no-save-images",
        action="store_true",
        help="Do not write YOLO-annotated chart images",
    )
    p.add_argument(
        "--image-format",
        choices=("jpg", "png"),
        default="jpg",
        help="File format for annotated charts (default: jpg)",
    )
    p.add_argument(
        "--week-start",
        default=None,
        help="Override start (ISO UTC), else previous calendar week Mon 00:00 UTC",
    )
    p.add_argument(
        "--week-end-excl",
        default=None,
        help="Override end exclusive (ISO UTC), else this Mon 00:00 UTC",
    )
    args = p.parse_args()

    if args.interval not in INTERVAL_MS:
        print(f"Unsupported interval: {args.interval}", file=sys.stderr)
        return 1
    if not args.model.is_file():
        print(f"Not found: {args.model}", file=sys.stderr)
        return 1

    args.device = require_cuda_device(args.device)

    if args.week_start and args.week_end_excl:
        week_start = datetime.fromisoformat(args.week_start.replace("Z", "+00:00"))
        week_end_excl = datetime.fromisoformat(args.week_end_excl.replace("Z", "+00:00"))
        if week_start.tzinfo is None:
            week_start = week_start.replace(tzinfo=timezone.utc)
        if week_end_excl.tzinfo is None:
            week_end_excl = week_end_excl.replace(tzinfo=timezone.utc)
    else:
        week_start, week_end_excl = last_calendar_week_bounds_utc()

    run_dir = args.run_dir
    if run_dir is None:
        run_dir = default_run_dir(args.symbol, args.interval, week_start, week_end_excl)

    out = args.out
    if out is None:
        out = run_dir / "detections.txt"

    annotated_dir: Path | None = None
    if not args.no_save_images:
        annotated_dir = run_dir / "annotated"

    print(
        f"UTC window: {week_start.isoformat()} .. {week_end_excl.isoformat()} (end exclusive)",
        flush=True,
    )
    print(f"Run directory: {run_dir}", flush=True)

    run_dir.mkdir(parents=True, exist_ok=True)

    run_backtest(
        symbol=args.symbol,
        interval=args.interval,
        week_start=week_start,
        week_end_excl=week_end_excl,
        window=args.window,
        width=args.width,
        height=args.height,
        dark=args.dark,
        model_path=args.model,
        device=args.device,
        conf=args.conf,
        out_path=out,
        annotated_dir=annotated_dir,
        image_format=args.image_format,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
