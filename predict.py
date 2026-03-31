#!/usr/bin/env python3
"""Run stock-pattern YOLO on an image; uses first CUDA GPU by default."""
import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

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


def main() -> int:
    p = argparse.ArgumentParser(description="YOLOv8 stock chart pattern detection")
    p.add_argument("image", type=Path, help="Path to chart screenshot (png/jpg)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to model.pt")
    p.add_argument(
        "--device",
        default="0",
        help="CUDA device index only (e.g. 0); CPU inference is disabled",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Minimum confidence (match backtest default)",
    )
    p.add_argument("--save", action="store_true", help="Save annotated image next to runs/")
    args = p.parse_args()

    if not args.image.is_file():
        print(f"Not found: {args.image}", file=sys.stderr)
        return 1
    if not args.model.is_file():
        print(f"Not found: {args.model}", file=sys.stderr)
        return 1

    args.device = require_cuda_device(args.device)

    model = YOLO(str(args.model))
    results = model(
        str(args.image),
        device=args.device,
        verbose=False,
        save=args.save,
        conf=args.conf,
    )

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
