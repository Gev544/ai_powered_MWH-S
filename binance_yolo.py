#!/usr/bin/env python3
"""
Fetch Binance OHLC (klines), render a candlestick image with fixed resolution,
then run the stock-pattern YOLO model on that image.

Public klines endpoint — no API key required. For accuracy, tune colors and
dimensions to match how you validated the model (screenshots vs synthetic).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mplfinance as mpf  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from cuda_device import require_cuda_device

CLASSES = [
    "Head and shoulders bottom",
    "Head and shoulders top",
    "M_Head",
    "StockLine",
    "Triangle",
    "W_Bottom",
]

DEFAULT_MODEL = Path(__file__).resolve().parent / "model.pt"


def fetch_klines(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    url = "https://api.binance.com/api/v3/klines"
    r = requests.get(
        url,
        params={"symbol": symbol.upper(), "interval": interval, "limit": limit},
        timeout=60,
    )
    r.raise_for_status()
    raw = r.json()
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
    df = pd.DataFrame(raw, columns=cols)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df.set_index("open_time", inplace=True)
    ohlc = df[["open", "high", "low", "close"]].copy()
    ohlc.columns = ["Open", "High", "Low", "Close"]
    return ohlc


def make_chart_style(dark: bool) -> str:
    """Build mplfinance style: tweak marketcolors to chase training-domain match."""
    if dark:
        mc = mpf.make_marketcolors(
            up="#0ecb81",
            down="#f6465d",
            edge="inherit",
            wick="inherit",
            volume="in",
        )
        return mpf.make_mpf_style(
            marketcolors=mc,
            facecolor="#161a1e",
            edgecolor="#2a2e39",
            figcolor="#161a1e",
            gridcolor="#2a2e39",
            gridstyle="--",
            y_on_right=True,
        )
    mc = mpf.make_marketcolors(
        up="#26a69a",
        down="#ef5350",
        edge="inherit",
        wick="inherit",
        volume="in",
    )
    return mpf.make_mpf_style(
        marketcolors=mc,
        facecolor="#ffffff",
        edgecolor="#e0e0e0",
        figcolor="#ffffff",
        gridcolor="#cccccc",
        gridstyle="--",
        y_on_right=False,
    )


DEFAULT_CHART_DPI = 100.0


@dataclass(frozen=True)
class YPriceCalibration:
    """
    Linear map from OpenCV image row y (0 = top) to price along the chart's vertical
    axis, calibrated from the main price axes before the figure is closed.
    """

    py_ocv_top: float
    py_ocv_bot: float
    price_top: float
    price_bot: float


def opencv_y_to_price(py: float, cal: YPriceCalibration) -> float:
    """Map image y (row from top) to price using the chart axes calibration."""
    dy = cal.py_ocv_bot - cal.py_ocv_top
    if abs(dy) < 1e-12:
        return cal.price_top
    t = (py - cal.py_ocv_top) / dy
    return cal.price_top + t * (cal.price_bot - cal.price_top)


def bbox_xyxy_vertical_price_range(
    y1: float, y2: float, cal: YPriceCalibration
) -> tuple[float, float]:
    """Min/max price corresponding to the bbox top and bottom edges (horizontal band)."""
    p1 = opencv_y_to_price(float(y1), cal)
    p2 = opencv_y_to_price(float(y2), cal)
    return min(p1, p2), max(p1, p2)


def _ordinal_bar_x_edges(n: int) -> tuple[np.ndarray, np.ndarray]:
    """mplfinance candle x is ordinal 0..n-1; bar i spans [i-0.5, i+0.5] in data x."""
    if n <= 0:
        return np.array([]), np.array([])
    if n == 1:
        return np.array([-0.5]), np.array([0.5])
    lefts = np.arange(n, dtype=float) - 0.5
    rights = np.arange(n, dtype=float) + 0.5
    return lefts, rights


def render_candles_bgr_exact(
    ohlc: pd.DataFrame,
    width: int,
    height: int,
    dark: bool,
    dpi: float = DEFAULT_CHART_DPI,
) -> tuple[np.ndarray, list[tuple[float, float]], YPriceCalibration]:
    """
    Render chart at exactly width×height pixels (no resize). Returns BGR image,
    per-bar horizontal pixel spans (ordinal x-axis), and Y calibration so bbox
    y-pixels map to price (same coordinates as the saved figure).
    """
    style = make_chart_style(dark=dark)
    w_in = width / dpi
    h_in = height / dpi
    fig, axlist = mpf.plot(
        ohlc,
        type="candle",
        style=style,
        returnfig=True,
        figsize=(w_in, h_in),
        volume=False,
        tight_layout=False,
    )
    ax = axlist[0] if isinstance(axlist, (list, tuple)) else axlist
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = ax.get_window_extent(renderer)
    xlim = ax.get_xlim()
    x_span = float(xlim[1] - xlim[0])
    if x_span <= 0:
        x_span = 1e-12

    def data_x_to_px(xd: float) -> float:
        return float(bbox.x0 + (float(xd) - float(xlim[0])) / x_span * bbox.width)

    n = len(ohlc)
    lefts, rights = _ordinal_bar_x_edges(n)
    spans: list[tuple[float, float]] = []
    for i in range(n):
        xl = data_x_to_px(lefts[i])
        xr = data_x_to_px(rights[i])
        spans.append((min(xl, xr), max(xl, xr)))

    bb_fig = fig.bbox
    inv = ax.transData.inverted()
    px_c = float(bbox.x0 + bbox.width / 2)
    pt_top = np.asarray(inv.transform((px_c, float(bbox.y1))), dtype=float).ravel()
    pt_bot = np.asarray(inv.transform((px_c, float(bbox.y0))), dtype=float).ravel()
    y_cal = YPriceCalibration(
        py_ocv_top=float(bb_fig.y1 - bbox.y1),
        py_ocv_bot=float(bb_fig.y1 - bbox.y0),
        price_top=float(pt_top[1]),
        price_bot=float(pt_bot[1]),
    )

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        fig.savefig(tmp_path, dpi=dpi, format="png", pad_inches=0)
        plt.close(fig)
        img = cv2.imread(str(tmp_path))
        if img is None:
            raise RuntimeError("Failed to read rendered chart image.")
        if img.shape[1] != width or img.shape[0] != height:
            raise RuntimeError(
                f"Expected {width}x{height}, got {img.shape[1]}x{img.shape[0]}"
            )
        return img, spans, y_cal
    finally:
        tmp_path.unlink(missing_ok=True)


def render_candles(
    ohlc: pd.DataFrame,
    out_path: Path,
    width: int,
    height: int,
    dark: bool,
    dpi: float = DEFAULT_CHART_DPI,
) -> None:
    """Rasterize OHLC to PNG; final size is exactly width x height pixels."""
    img, _, _ = render_candles_bgr_exact(ohlc, width, height, dark, dpi=dpi)
    cv2.imwrite(str(out_path), img)


def render_candles_bgr(
    ohlc: pd.DataFrame,
    width: int,
    height: int,
    dark: bool,
    dpi: float = DEFAULT_CHART_DPI,
) -> np.ndarray:
    """BGR image only; same pixels as YOLO sees (exact size, no resize)."""
    img, _, _ = render_candles_bgr_exact(ohlc, width, height, dark, dpi=dpi)
    return img


def run_yolo(
    image_path: Path,
    model_path: Path,
    device: str,
    save: bool,
) -> None:
    model = YOLO(str(model_path))
    results = model(str(image_path), device=device, verbose=False, save=save)
    for r in results:
        if r.boxes is None or len(r.boxes) == 0:
            print("No pattern detected.")
            continue
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            name = CLASSES[cls_id] if cls_id < len(CLASSES) else str(cls_id)
            xyxy = box.xyxy[0].tolist()
            print(f"{name}  conf={conf:.3f}  box={xyxy}")


def main() -> int:
    p = argparse.ArgumentParser(
        description="Binance klines → candlestick PNG → YOLO pattern detection"
    )
    p.add_argument("--symbol", default="BTCUSDT", help="Binance spot symbol, e.g. BTCUSDT")
    p.add_argument(
        "--interval",
        default="15m",
        help="Kline interval (1m,5m,15m,1h,4h,1d, ...)",
    )
    p.add_argument("--limit", type=int, default=300, help="Number of candles (max 1000)")
    p.add_argument("--width", type=int, default=1366, help="Output image width in pixels")
    p.add_argument("--height", type=int, default=768, help="Output image height in pixels")
    p.add_argument(
        "--dark",
        action="store_true",
        help="Dark theme (Binance-like colors); default is light background",
    )
    p.add_argument(
        "--chart-out",
        type=Path,
        default=None,
        help="Save rendered chart PNG here (default: ./rendered_<symbol>_<interval>.png)",
    )
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to model.pt")
    p.add_argument(
        "--device",
        default="0",
        help="CUDA device index only (e.g. 0); CPU inference is disabled",
    )
    p.add_argument("--save", action="store_true", help="Save YOLO annotated output under runs/")
    p.add_argument(
        "--render-only",
        action="store_true",
        help="Only fetch + render; do not run YOLO",
    )
    args = p.parse_args()

    if not args.model.is_file():
        print(f"Not found: {args.model}", file=sys.stderr)
        return 1

    out = args.chart_out
    if out is None:
        safe = args.symbol.replace("/", "_")
        out = Path(__file__).resolve().parent / f"rendered_{safe}_{args.interval}.png"

    print(f"Fetching {args.symbol} {args.interval} x{args.limit} …")
    ohlc = fetch_klines(args.symbol, args.interval, min(args.limit, 1000))
    print(f"Rendering {len(ohlc)} candles → {args.width}x{args.height} → {out}")
    render_candles(ohlc, out, args.width, args.height, dark=args.dark)

    if args.render_only:
        print("Done (render-only).")
        return 0

    args.device = require_cuda_device(args.device)
    print("Running YOLO …")
    run_yolo(out, args.model, args.device, args.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
