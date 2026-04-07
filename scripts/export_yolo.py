#!/usr/bin/env python3
"""
Export YOLOv8 model to ONNX format for use with the C++ tracker.

Usage:
    pip install ultralytics
    python scripts/export_yolo.py --model yolov8n --output models/yolov8n.onnx
"""
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Export YOLOv8 to ONNX")
    parser.add_argument("--model",  default="yolov8n",
                        help="Model variant: yolov8n, yolov8s, yolov8m (default: yolov8n)")
    parser.add_argument("--output", default="models/yolov8n.onnx",
                        help="Output path for the ONNX file")
    parser.add_argument("--imgsz",  default=640, type=int,
                        help="Input image size (default: 640)")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("Install ultralytics: pip install ultralytics")
        return

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model}...")
    model = YOLO(f"{args.model}.pt")

    print(f"Exporting to ONNX (imgsz={args.imgsz})...")
    model.export(format="onnx", imgsz=args.imgsz, simplify=True)

    # Ultralytics saves to <model>.onnx — move to desired path.
    default_output = Path(f"{args.model}.onnx")
    if default_output.exists() and str(default_output) != args.output:
        default_output.rename(output_path)

    print(f"Saved to {output_path}")
    print("Run the tracker with:")
    print(f"  ./build/mot_tracker {output_path} data/test.mp4")

if __name__ == "__main__":
    main()
