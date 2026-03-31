#!/usr/bin/env python3
"""
Single configuration: 15m / 120 / 0.40–0.45 (same as pre-March run).

Runs the **5 full UTC calendar months immediately before October** (October excluded):
  2025-05, 2025-06, 2025-07, 2025-08, 2025-09

One subprocess per month on **GPU 0 … 4** in parallel.

Writes `BTCUSDT_15m120_pre_october_by_month.csv` (same columns as the March grid).
"""
from __future__ import annotations

import argparse
import sys

import torch

from grid_backtest import (
    ROOT,
    aggregate_from_trade_dicts,
    read_trade_rows,
    run_config_parallel,
)
from last_week_grid_backtest import write_csv

# Five full UTC months before 2025-10-01 (May–September 2025)
MONTHS_PRE_OCTOBER: list[tuple[str, str, str]] = [
    ("2025-05-01T00:00:00+00:00", "2025-06-01T00:00:00+00:00", "2025-05"),
    ("2025-06-01T00:00:00+00:00", "2025-07-01T00:00:00+00:00", "2025-06"),
    ("2025-07-01T00:00:00+00:00", "2025-08-01T00:00:00+00:00", "2025-07"),
    ("2025-08-01T00:00:00+00:00", "2025-09-01T00:00:00+00:00", "2025-08"),
    ("2025-09-01T00:00:00+00:00", "2025-10-01T00:00:00+00:00", "2025-09"),
]

SYMBOL = "BTCUSDT"
INTERVAL = "15m"
WINDOW = 120
CMIN = 0.40
CMAX = 0.45

OUT = ROOT / "simulation_outputs" / "15m120_conf040_045_pre_october_5months"
SUMMARY_CSV = OUT / f"{SYMBOL}_15m120_pre_october_by_month.csv"


def _tag_dir() -> str:
    return f"{INTERVAL}_w{WINDOW}_conf{CMIN:.2f}-{CMAX:.2f}"


def build_summary_rows_from_disk() -> list[tuple[str, dict[str, float]]]:
    tag = _tag_dir()
    rows_out: list[tuple[str, dict[str, float]]] = []
    all_trade_rows: list[dict[str, str]] = []
    for _ws, _we, label in MONTHS_PRE_OCTOBER:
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
        first = OUT / SYMBOL / _tag_dir() / MONTHS_PRE_OCTOBER[0][2] / "results.csv"
        if not first.is_file():
            print(
                f"Missing {first} — run without --csv-only first.",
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
        f"— {len(MONTHS_PRE_OCTOBER)} UTC months (pre-October) → {OUT}",
        flush=True,
    )
    for _ws, _we, label in MONTHS_PRE_OCTOBER:
        print(f"  month {label}", flush=True)

    m = run_config_parallel(
        SYMBOL,
        INTERVAL,
        WINDOW,
        CMIN,
        CMAX,
        months=MONTHS_PRE_OCTOBER,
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
