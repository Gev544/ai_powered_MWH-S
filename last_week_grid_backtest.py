#!/usr/bin/env python3
"""
Last calendar week (UTC): 18 TF/window/conf combos on CUDA only.
Runs in batches of up to 5 parallel jobs, each bound to GPU 0–4 (--device 0 … 4).
No CPU inference fallback (exits if CUDA is unavailable).
Conditions: HSMW, 1h trend filter, --avoid-late-entry, --no-entry-images.
Writes one CSV row per setup with formatted columns matching user example.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch

from backtest_futures import last_calendar_week_bounds_utc

from grid_backtest import (
    GRID,
    ROOT,
    PYTHON,
    BACKTEST,
    aggregate_from_trade_dicts,
    read_trade_rows,
)

SYMBOL = "BTCUSDT"
OUT_BASE_LAST_WEEK = ROOT / "simulation_outputs" / "last_week_grid"

# Limit BLAS/OpenMP threads per worker so N parallel jobs do not each spawn N×cores threads.
_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _subprocess_env(physical_gpu_index: int) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(physical_gpu_index)
    for k in _THREAD_ENV_KEYS:
        env[k] = "1"
    return env


def setup_display(interval: str, window: int, cmin: float, cmax: float) -> str:
    """Human-readable like: 15m / 120 / 0.40-0.45"""
    return f"{interval} / {window} / {cmin:.2f}-{cmax:.2f}"


def fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def fmt_signed_num(x: float, decimals: int = 0) -> str:
    if decimals == 0:
        s = f"{x:.0f}"
    else:
        s = f"{x:.{decimals}f}"
    if x > 0:
        return f"+{s}"
    return s


GRID_CSV_HEADER = ["Setup", "Trades", "Winrate", "Avg RR", "PnL", "DD", "Expectancy"]


def _grid_row_cells(setup: str, m: dict[str, float]) -> list:
    trades = int(m["trades"])
    winrate = fmt_pct(m["winrate"])
    avg_rr = f"{m['avg_rr']:.2f}"
    pnl = fmt_signed_num(m["pnl"], 0)
    dd = f"-{m['dd']:.0f}" if m["dd"] > 0 else "0"
    exp = fmt_signed_num(m["expectancy_usdt"], 0)
    return [setup, trades, winrate, avg_rr, pnl, dd, exp]


def append_grid_csv_row(path: Path, setup: str, m: dict[str, float]) -> None:
    """Append one summary row; write header if the file is new or empty (so a later run can append)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.is_file() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(GRID_CSV_HEADER)
        w.writerow(_grid_row_cells(setup, m))


def _build_cmd(
    interval: str,
    window: int,
    cmin: float,
    cmax: float,
    device: str,
    ws: str,
    we: str,
    run_dir: Path,
) -> list[str]:
    return [
        PYTHON,
        str(BACKTEST),
        "--symbol",
        SYMBOL,
        "--interval",
        interval,
        "--window",
        str(window),
        "--min-conf",
        str(cmin),
        "--max-conf",
        str(cmax),
        "--extended-patterns",
        "--htf-trend-filter",
        "1h",
        "--avoid-late-entry",
        "--dark",
        "--width",
        "1366",
        "--height",
        "768",
        "--device",
        device,
        "--no-entry-images",
        "--week-start",
        ws,
        "--week-end-excl",
        we,
        "--run-dir",
        str(run_dir),
    ]


def run_batch(
    week_start: datetime,
    week_end_excl: datetime,
    configs: list[tuple[str, int, float, float]],
    week_tag: str,
    out_base: Path,
    append_csv_path: Path | None = None,
) -> list[tuple[str, dict[str, float]]]:
    """Run up to 5 configs in parallel; job i pins physical GPU i via CUDA_VISIBLE_DEVICES (Ultralytics sees cuda:0).

    If append_csv_path is set, append one summary row to that file as each subprocess exits
    (completion order). The file is created with a header when first written; reruns can append.
    """
    ws = week_start.isoformat()
    we = week_end_excl.isoformat()
    metas: list[tuple[str, Path]] = []

    procs: list[subprocess.Popen] = []
    logs: list = []
    for i, (interval, window, cmin, cmax) in enumerate(configs):
        if i >= 5:
            raise ValueError("batch size must be <= 5 for one GPU per job")
        env = _subprocess_env(i)
        tag = f"{interval}_w{window}_conf{cmin:.2f}-{cmax:.2f}"
        run_dir = out_base / week_tag / SYMBOL / tag
        run_dir.mkdir(parents=True, exist_ok=True)
        setup = setup_display(interval, window, cmin, cmax)
        cmd = _build_cmd(interval, window, cmin, cmax, "0", ws, we, run_dir)
        log_path = run_dir / "run.log"
        lf = open(log_path, "w", encoding="utf-8")
        logs.append(lf)
        procs.append(
            subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
        )
        metas.append((setup, run_dir / "results.csv"))
    out: list[tuple[str, dict[str, float]]] = []
    work: list[tuple[subprocess.Popen, str, Path]] = list(zip(procs, [m[0] for m in metas], [m[1] for m in metas]))
    try:
        while work:
            remaining: list[tuple[subprocess.Popen, str, Path]] = []
            for p, setup, results_csv in work:
                rc = p.poll()
                if rc is None:
                    remaining.append((p, setup, results_csv))
                    continue
                if rc != 0:
                    raise RuntimeError(f"backtest subprocess failed with code {rc}")
                rows = read_trade_rows(results_csv)
                m = aggregate_from_trade_dicts(rows)
                out.append((setup, m))
                if append_csv_path is not None:
                    append_grid_csv_row(append_csv_path, setup, m)
                    print(f"  appended → {append_csv_path.name}: {setup}", flush=True)
            work = remaining
            if work:
                time.sleep(0.05)
    finally:
        for lf in logs:
            lf.close()

    return out


def write_csv(path: Path, rows: list[tuple[str, dict[str, float]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(GRID_CSV_HEADER)
        for setup, m in rows:
            w.writerow(_grid_row_cells(setup, m))


def main() -> int:
    if not torch.cuda.is_available():
        print(
            "CUDA is not available — refusing CPU inference. "
            "Run on a machine with NVIDIA GPU + drivers and a CUDA-enabled PyTorch.",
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

    week_start, week_end_excl = last_calendar_week_bounds_utc()
    if week_start.tzinfo is None:
        week_start = week_start.replace(tzinfo=timezone.utc)
    if week_end_excl.tzinfo is None:
        week_end_excl = week_end_excl.replace(tzinfo=timezone.utc)
    week_tag = f"{week_start.strftime('%Y-%m-%d')}_to_{(week_end_excl - timedelta(days=1)).strftime('%Y-%m-%d')}_UTC"

    print(
        f"Last week UTC: {week_start.isoformat()} .. {week_end_excl.isoformat()} (exclusive)",
        flush=True,
    )
    print(
        f"Symbol={SYMBOL}, 18 configs, batches of ≤5 on GPU 0–4 only (no CPU), "
        f"HSMW + 1h TF + avoid-late-entry — CUDA devices: {n_gpu}",
        flush=True,
    )

    out_csv = OUT_BASE_LAST_WEEK / f"{SYMBOL}_last_week_{week_tag}.csv"
    all_rows: list[tuple[str, dict[str, float]]] = []
    for batch_idx in range(0, len(GRID), 5):
        batch = GRID[batch_idx : batch_idx + 5]
        print(f"Batch {batch_idx // 5 + 1}: {len(batch)} jobs on GPU 0..{len(batch)-1} …", flush=True)
        rows = run_batch(
            week_start,
            week_end_excl,
            batch,
            week_tag=week_tag,
            out_base=OUT_BASE_LAST_WEEK,
            append_csv_path=out_csv,
        )
        all_rows.extend(rows)

    print(f"Summary CSV (rows appended as each job finished): {out_csv}", flush=True)
    for setup, m in all_rows:
        print(
            f"  {setup} | trades={int(m['trades'])} pnl={m['pnl']:.2f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
