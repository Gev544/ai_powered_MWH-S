#!/usr/bin/env python3
"""
Run 18 (TF × window × confidence) configs × 5 months on 5 GPUs in parallel per config;
1h EMA trend filter + extended patterns. Append one aggregate row per config to CSV.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PY = ROOT / ".venv" / "bin" / "python"
PYTHON = str(VENV_PY) if VENV_PY.is_file() else sys.executable
BACKTEST = ROOT / "backtest_simulate.py"
OUT_DIR = ROOT / "simulation_outputs" / "grid_mar2026"

_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _grid_subprocess_env(physical_gpu_index: int) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(physical_gpu_index)
    for k in _THREAD_ENV_KEYS:
        env[k] = "1"
    return env


# Last 5 full months before Mar 2026 (UTC calendar months)
MONTHS: list[tuple[str, str, str]] = [
    ("2025-10-01T00:00:00+00:00", "2025-11-01T00:00:00+00:00", "2025-10"),
    ("2025-11-01T00:00:00+00:00", "2025-12-01T00:00:00+00:00", "2025-11"),
    ("2025-12-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00", "2025-12"),
    ("2026-01-01T00:00:00+00:00", "2026-02-01T00:00:00+00:00", "2026-01"),
    ("2026-02-01T00:00:00+00:00", "2026-03-01T00:00:00+00:00", "2026-02"),
]

# (interval_cli, window, min_conf, max_conf)
GRID: list[tuple[str, int, float, float]] = [
    ("15m", 80, 0.40, 0.45),
    ("15m", 80, 0.45, 0.50),
    ("15m", 80, 0.50, 0.55),
    ("15m", 120, 0.40, 0.45),
    ("15m", 120, 0.45, 0.50),
    ("15m", 120, 0.50, 0.55),
    ("15m", 160, 0.40, 0.45),
    ("15m", 160, 0.45, 0.50),
    ("15m", 160, 0.50, 0.55),
    ("1h", 80, 0.40, 0.45),
    ("1h", 80, 0.45, 0.50),
    ("1h", 80, 0.50, 0.55),
    ("1h", 120, 0.40, 0.45),
    ("1h", 120, 0.45, 0.50),
    ("1h", 120, 0.50, 0.55),
    ("1h", 160, 0.40, 0.45),
    ("1h", 160, 0.45, 0.50),
    ("1h", 160, 0.50, 0.55),
]


def setup_name(symbol: str, interval: str, window: int, cmin: float, cmax: float) -> str:
    return f"{symbol}_{interval}_w{window}_conf{cmin:.2f}-{cmax:.2f}_1hTF"


def read_trade_rows(results_csv: Path) -> list[dict[str, str]]:
    if not results_csv.is_file():
        return []
    raw = results_csv.read_text(encoding="utf-8")
    if "SUMMARY" in raw:
        raw = raw.split("SUMMARY", 1)[0].strip()
    if not raw.strip():
        return []
    reader = csv.DictReader(StringIO(raw))
    out: list[dict[str, str]] = []
    for row in reader:
        pid = (row.get("trade_id") or "").strip()
        pat = (row.get("pattern") or "").strip()
        if not pid or not pat:
            continue
        out.append(row)
    return out


def risk_usdt(row: dict[str, str]) -> float:
    ep = float(row["entry_price"])
    sl = float(row["sl_price"])
    qty = float(row["qty_base"])
    return abs(ep - sl) * qty


def aggregate_from_trade_dicts(rows: list[dict[str, str]]) -> dict[str, float]:
    """Closed trades only; sort by exit time for DD."""
    closed = [r for r in rows if (r.get("exit_reason") or "").strip() in ("tp", "sl", "eod")]
    if not closed:
        return {
            "trades": 0,
            "winrate": 0.0,
            "avg_rr": 0.0,
            "pnl": 0.0,
            "dd": 0.0,
            "expectancy_usdt": 0.0,
        }

    def exit_key(r: dict[str, str]) -> str:
        return r.get("exit_time_utc") or ""

    closed.sort(key=exit_key)
    pnls: list[float] = []
    rrs: list[float] = []
    wins = 0
    total_pnl = 0.0
    for r in closed:
        pnl = float(r["pnl_usdt"])
        rk = risk_usdt(r)
        if rk <= 0:
            continue
        pnls.append(pnl)
        rrs.append(pnl / rk)
        total_pnl += pnl
        if pnl > 0:
            wins += 1
    n = len(pnls)
    if n == 0:
        return {
            "trades": 0,
            "winrate": 0.0,
            "avg_rr": 0.0,
            "pnl": 0.0,
            "dd": 0.0,
            "expectancy_usdt": 0.0,
        }
    winrate = wins / n
    avg_rr = sum(rrs) / n
    expectancy_usdt = total_pnl / n
    eq = 0.0
    peak = 0.0
    max_dd = 0.0
    for p in pnls:
        eq += p
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
    return {
        "trades": float(n),
        "winrate": winrate,
        "avg_rr": avg_rr,
        "pnl": total_pnl,
        "dd": max_dd,
        "expectancy_usdt": expectancy_usdt,
    }


def run_config_parallel(
    symbol: str,
    interval: str,
    window: int,
    cmin: float,
    cmax: float,
    *,
    months: list[tuple[str, str, str]] | None = None,
    out_dir: Path | None = None,
) -> dict[str, float]:
    """
    Run one (interval, window, conf band) across many calendar months in parallel.
    Each month index i uses physical GPU i % 5 (CUDA_VISIBLE_DEVICES + --device 0).
    """
    months_list = months if months is not None else MONTHS
    out_base = out_dir if out_dir is not None else OUT_DIR
    procs: list[subprocess.Popen] = []
    log_files: list = []
    for mi, (ws, we, label) in enumerate(months_list):
        env = _grid_subprocess_env(mi % 5)
        tag = f"{interval}_w{window}_conf{cmin:.2f}-{cmax:.2f}"
        run_dir = out_base / symbol / tag / label
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            PYTHON,
            str(BACKTEST),
            "--symbol",
            symbol,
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
            "--dark",
            "--width",
            "1366",
            "--height",
            "768",
            "--device",
            "0",
            "--no-entry-images",
            "--week-start",
            ws,
            "--week-end-excl",
            we,
            "--run-dir",
            str(run_dir),
        ]
        log = out_base / symbol / tag / f"log_{label}.txt"
        lf = open(log, "w", encoding="utf-8")
        log_files.append(lf)
        procs.append(subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT))
    try:
        for p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"one month failed with code {rc}")
    finally:
        for lf in log_files:
            lf.close()
    all_rows: list[dict[str, str]] = []
    for _ws, _we, label in months_list:
        tag = f"{interval}_w{window}_conf{cmin:.2f}-{cmax:.2f}"
        p = out_base / symbol / tag / label / "results.csv"
        all_rows.extend(read_trade_rows(p))
    return aggregate_from_trade_dicts(all_rows)


def append_aggregate_row(csv_path: Path, setup: str, m: dict[str, float]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not csv_path.is_file()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["Setup", "Trades", "Winrate", "Avg RR", "PnL", "DD", "Expectancy"])
        w.writerow(
            [
                setup,
                int(m["trades"]),
                f"{m['winrate']:.6f}",
                f"{m['avg_rr']:.6f}",
                f"{m['pnl']:.6f}",
                f"{m['dd']:.6f}",
                f"{m['expectancy_usdt']:.6f}",
            ]
        )


def main() -> int:
    symbols = ["BTCUSDT", "XAUUSDT"]
    for symbol in symbols:
        out_csv = ROOT / f"grid_aggregate_{symbol}.csv"
        if out_csv.is_file():
            out_csv.unlink()
        print(f"=== {symbol} → {out_csv} ===", flush=True)
        for interval, window, cmin, cmax in GRID:
            setup = setup_name(symbol, interval, window, cmin, cmax)
            print(f"Running {setup} …", flush=True)
            try:
                m = run_config_parallel(symbol, interval, window, cmin, cmax)
            except Exception as e:
                print(f"ERROR {setup}: {e}", flush=True)
                m = {
                    "trades": 0,
                    "winrate": 0.0,
                    "avg_rr": 0.0,
                    "pnl": 0.0,
                    "dd": 0.0,
                    "expectancy_usdt": 0.0,
                }
            append_aggregate_row(out_csv, setup, m)
            print(
                f"  → trades={int(m['trades'])} pnl={m['pnl']:.2f} winrate={m['winrate']:.4f}",
                flush=True,
            )
    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
