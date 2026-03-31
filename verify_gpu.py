#!/usr/bin/env python3
"""Quick check: PyTorch CUDA + YOLO model loads and runs on GPU."""
import sys

from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

MODEL = Path(__file__).resolve().parent / "model.pt"


def main() -> int:
    print(f"PyTorch {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available — check NVIDIA driver and torch+cu install.")
        return 1
    n = torch.cuda.device_count()
    print(f"GPU count: {n}")
    for i in range(n):
        print(f"  [{i}] {torch.cuda.get_device_name(i)}")

    if not MODEL.is_file():
        print(f"ERROR: missing {MODEL}", file=sys.stderr)
        return 1
    model = YOLO(str(MODEL))
    # Ultralytics uses GPU by default when available
    dummy = (np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8))
    results = model(dummy, verbose=False, device=0)
    print("Warmup inference on GPU 0: OK")
    if results:
        print(f"  Output shape (boxes): {len(results[0].boxes) if results[0].boxes is not None else 0} detections on random noise (expected ~0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
