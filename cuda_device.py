#!/usr/bin/env python3
"""CUDA-only device validation for YOLO inference — CPU / MPS inference is disabled."""
from __future__ import annotations

import os
import re
import subprocess
import sys


def _patch_ultralytics_select_device_preserves_visible_devices() -> None:
    """
    Ultralytics select_device() assigns os.environ['CUDA_VISIBLE_DEVICES'] from the
    *logical* device string (often '0'). If we already pinned a *physical* GPU via
    CUDA_VISIBLE_DEVICES, that assignment would overwrite the pin and route all jobs
    to physical GPU 0. Restore the previous value after each call.
    """
    try:
        import ultralytics.utils.torch_utils as tu
    except ImportError:
        return
    if getattr(tu.select_device, "_cuda_visible_preserve", False):
        return
    _orig = tu.select_device

    def _wrapped(device="", newline=False, verbose=True):
        vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        r = _orig(device, newline=newline, verbose=verbose)
        if vis is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = vis
        return r

    _wrapped._cuda_visible_preserve = True
    tu.select_device = _wrapped


def _physical_gpu_count() -> int:
    """Count GPUs without initializing PyTorch CUDA (nvidia-smi)."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 0
    if r.returncode != 0:
        return 0
    return sum(1 for line in r.stdout.splitlines() if line.strip().startswith("GPU "))


def require_cuda_device(device_arg: str) -> str:
    """
    Validate --device: physical CUDA index when the process sees all GPUs, or logical
    0 when CUDA_VISIBLE_DEVICES was set by a launcher (grid workers).

    Returns the string to pass to Ultralytics (always '0' for a single visible GPU).
    """
    _patch_ultralytics_select_device_preserves_visible_devices()

    s = device_arg.strip().lower()
    if s == "cpu" or s.startswith("cpu"):
        print(
            "CPU inference is disabled. Use a CUDA device index, e.g. --device 0",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if s == "mps" or s.startswith("mps"):
        print("MPS is disabled; use CUDA only (e.g. --device 0).", file=sys.stderr)
        raise SystemExit(1)

    if s.startswith("cuda:"):
        m = re.match(r"cuda:(\d+)$", s)
        if not m:
            print(f"Invalid --device {device_arg!r}; use cuda:N with integer N.", file=sys.stderr)
            raise SystemExit(1)
        idx = int(m.group(1))
    else:
        try:
            idx = int(s, 10)
        except ValueError:
            print(
                f"Invalid --device {device_arg!r}; use an integer CUDA index (e.g. 0) or cuda:0.",
                file=sys.stderr,
            )
            raise SystemExit(1)

    already_masked = bool(os.environ.get("CUDA_VISIBLE_DEVICES", "").strip())

    if already_masked:
        # Launcher pinned one physical GPU; only logical cuda:0 is valid here.
        if idx != 0:
            print(
                "When CUDA_VISIBLE_DEVICES is set (e.g. grid launcher), use --device 0; "
                "the launcher selects the physical GPU.",
                file=sys.stderr,
            )
            raise SystemExit(1)
        import torch

        if not torch.cuda.is_available():
            print(
                "CUDA is required for YOLO inference; no GPU is available (check drivers / nvidia-smi).",
                file=sys.stderr,
            )
            raise SystemExit(1)
        return "0"

    n = _physical_gpu_count()
    if n == 0:
        print(
            "Could not list GPUs (nvidia-smi -L failed or not in PATH). "
            "Install NVIDIA drivers and ensure nvidia-smi works.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if idx < 0 or idx >= n:
        print(
            f"CUDA device index {idx} is invalid; only {n} GPU(s) available.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    # Pin one physical GPU before any torch.cuda init so this process only ever uses it.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(idx)
    import torch

    if not torch.cuda.is_available():
        print(
            "CUDA is required for YOLO inference; no GPU is available (check drivers / nvidia-smi).",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if torch.cuda.device_count() < 1:
        raise SystemExit(1)
    return "0"
