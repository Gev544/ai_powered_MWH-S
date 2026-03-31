#!/usr/bin/env python3
"""
Single configuration: 15m / 120 / 0.40–0.45 (HSMW + 1h TF + extended patterns, same as grid).

Runs the **last 5 full UTC calendar months before March** (March excluded):
  2025-10, 2025-11, 2025-12, 2026-01, 2026-02

One subprocess per month, **GPU 0 … 4** in parallel (CUDA_VISIBLE_DEVICES per job).

Writes a summary CSV (same columns as the March grid) with **one row per month** plus a final
**ALL (5 months)** row: Setup, Trades, Winrate, Avg RR, PnL, DD, Expectancy.

Outputs under: simulation_outputs/15m120_conf040_045_pre_march_5months/
"""
from __future__ import annotations

import argparse
import sys

import torch

from grid_backtest import (
    MONTHS,
    ROOT,
    aggregate_from_trade_dicts,
    read_trade_rows,
    run_config_parallel,
)
from last_week_grid_backtest import write_csv

SYMBOL = "BTCUSDT"
INTERVAL = "15m"
WINDOW = 120
CMIN = 0.40
CMAX = 0.45

OUT = ROOT / "simulation_outputs" / "15m120_conf040_045_pre_march_5months"
SUMMARY_CSV = OUT / f"{SYMBOL}_15m120_pre_march_by_month.csv"


def _tag_dir() -> str:
    return f"{INTERVAL}_w{WINDOW}_conf{CMIN:.2f}-{CMAX:.2f}"


def build_summary_rows_from_disk() -> list[tuple[str, dict[str, float]]]:
    """One row per month + combined row; same metrics as grid aggregate CSV."""
    tag = _tag_dir()
    rows_out: list[tuple[str, dict[str, float]]] = []
    all_trade_rows: list[dict[str, str]] = []
    for _ws, _we, label in MONTHS:
        p = OUT / SYMBOL / tag / label / "results.csv"
        trade_rows = read_trade_rows(p)
        all_trade_rows.extend(trade_rows)
        m = aggregate_from_trade_dicts(trade_rows)
        setup = f"{INTERVAL} / {WINDOW} / {CMIN:.2f}-{CMAX:.2f} | {label}"
        rows_out.append((setup, m))
    combined = aggregate_from_trade_dicts(all_trade_rows)
    rows_out.append(
        (
            f"{INTERVAL} / {WINDOW} / {CMIN:.2f}-{CMAX:.2f} | ALL (5 months)",
            combined,
        )
    )
    return rows_out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--csv-only",
        action="store_true",
        help="Only build the summary CSV from existing results.csv files (no backtest).",
    )
    args = p.parse_args()

    if args.csv_only:
        if not (OUT / SYMBOL / _tag_dir() / MONTHS[0][2] / "results.csv").is_file():
            print(
                f"Missing results under {OUT / SYMBOL / _tag_dir()}/ — run without --csv-only first.",
                file=sys.stderr,
            )
            return 1
        rows = build_summary_rows_from_disk()
        write_csv(SUMMARY_CSV, rows)
        print(f"Wrote {SUMMARY_CSV}", flush=True)
        return 0

    if not torch.cuda.is_available():
        print("CUDA is required.", file=sys.stderr)
        return 1
    n_gpu = torch.cuda.device_count()
    if n_gpu < 5:
        print(
            f"Need 5 CUDA devices for 5 parallel months; found {n_gpu}.",
            file=sys.stderr,
        )
        return 1

    print(
        f"{SYMBOL} {INTERVAL} / {WINDOW} / {CMIN:.2f}-{CMAX:.2f} "
        f"— {len(MONTHS)} UTC months (excluding March) → {OUT}",
        flush=True,
    )
    for _ws, _we, label in MONTHS:
        print(f"  month {label}", flush=True)

    m = run_config_parallel(
        SYMBOL,
        INTERVAL,
        WINDOW,
        CMIN,
        CMAX,
        months=MONTHS,
        out_dir=OUT,
    )
    rows = build_summary_rows_from_disk()
    write_csv(SUMMARY_CSV, rows)
    print(f"Wrote {SUMMARY_CSV}", flush=True)
    print(
        f"Combined aggregate: trades={int(m['trades'])} pnl={m['pnl']:.2f} "
        f"winrate={m['winrate']:.4f} avg_rr={m['avg_rr']:.4f} dd={m['dd']:.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
