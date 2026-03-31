#!/usr/bin/env python3
"""
March 2026 (full calendar month, UTC): same 18-config grid as last_week_grid_backtest.py.
Batches of ≤5 on GPU 0–4; CUDA required. HSMW + 1h TF + avoid-late-entry + no entry images.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
import torch

from grid_backtest import GRID, ROOT
from last_week_grid_backtest import SYMBOL, run_batch

OUT_BASE = ROOT / "simulation_outputs" / "month_grid_mar2026"

# March 2026: 1st 00:00 UTC inclusive .. 1 Apr 2026 00:00 UTC exclusive
MONTH_START = datetime(2026, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
MONTH_END_EXCL = datetime(2026, 4, 1, 0, 0, 0, tzinfo=timezone.utc)
PERIOD_TAG = "2026-03-01_to_2026-03-31_UTC"


def main() -> int:
    if not torch.cuda.is_available():
        print(
            "CUDA is not available — refusing CPU inference.",
            file=sys.stderr,
        )
        return 1
    n_gpu = torch.cuda.device_count()
    if n_gpu < 5:
        print(
            f"Need at least 5 CUDA devices for 5-way parallel batches; found {n_gpu}.",
            file=sys.stderr,
        )
        return 1

    print(
        f"March 2026 UTC: {MONTH_START.isoformat()} .. {MONTH_END_EXCL.isoformat()} (exclusive)",
        flush=True,
    )
    print(
        f"Symbol={SYMBOL}, 18 configs, batches of ≤5 on GPU 0–4, "
        f"HSMW + 1h TF + avoid-late-entry — CUDA devices: {n_gpu}",
        flush=True,
    )

    out_csv = OUT_BASE / f"{SYMBOL}_march2026_grid_{PERIOD_TAG}.csv"
    all_rows: list[tuple[str, dict[str, float]]] = []
    for batch_idx in range(0, len(GRID), 5):
        batch = GRID[batch_idx : batch_idx + 5]
        print(
            f"Batch {batch_idx // 5 + 1}: {len(batch)} jobs on GPU 0..{len(batch)-1} …",
            flush=True,
        )
        rows = run_batch(
            MONTH_START,
            MONTH_END_EXCL,
            batch,
            week_tag=PERIOD_TAG,
            out_base=OUT_BASE,
            append_csv_path=out_csv,
        )
        all_rows.extend(rows)

    print(f"Summary CSV (rows appended as each job finished; re-run appends more): {out_csv}", flush=True)
    for setup, m in all_rows:
        print(
            f"  {setup} | trades={int(m['trades'])} pnl={m['pnl']:.2f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
