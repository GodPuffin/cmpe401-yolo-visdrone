"""Measure single-image (batch 1) inference latency of one or more checkpoints on VisDrone images.

Usage:
    python scripts/benchmark_speed.py --weights runs/baseline/weights/best.pt runs/yolov8n/weights/best.pt \
        --out results/speed/part5.json

Each model predicts the first --n images of the split one at a time (after --warmup images), at its training
image size unless --imgsz is given, with conf=0.25 (deployment setting) and FP16 if --half. Reports the median
and mean of Ultralytics' per-stage timings (preprocess / inference / postprocess, ms) and of the wall-clock
time per call. Run all models in one job so they see the same GPU state.
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")

from common import VISDRONE_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", nargs="+", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=None, help="default: the checkpoint's training imgsz")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--out", default="runs/speed.json")
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO

    images = sorted((VISDRONE_DIR / "images" / args.split).glob("*.jpg"))[: args.n + args.warmup]
    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "split": args.split, "n_images": args.n, "warmup": args.warmup,
        "half": args.half, "conf": 0.25, "batch": 1, "models": {},
    }
    for w in args.weights:
        model = YOLO(w)
        imgsz = args.imgsz or int(model.overrides.get("imgsz", 640))
        stages, wall = {"preprocess": [], "inference": [], "postprocess": []}, []
        for i, im in enumerate(images):
            t0 = time.perf_counter()
            r = model.predict(str(im), imgsz=imgsz, conf=0.25, quantize=16 if args.half else None, verbose=False)[0]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1e3
            if i >= args.warmup:
                wall.append(dt)
                for k in stages:
                    stages[k].append(r.speed[k])
        run = Path(w).parent.parent.name if Path(w).parent.name == "weights" else Path(w).stem
        backend = model.predictor.model  # AutoBackend actually used for inference
        net = getattr(getattr(backend, "backend", None), "model", None)  # the wrapped torch module (PyTorch backend)
        out["models"][run] = {
            "weights": w, "imgsz": imgsz,
            "fp16_effective": bool(getattr(backend, "fp16", False)),
            "param_dtype": str(next(net.parameters()).dtype) if net is not None else "unknown",
            **{f"{k}_ms_median": statistics.median(v) for k, v in stages.items()},
            **{f"{k}_ms_mean": statistics.fmean(v) for k, v in stages.items()},
            "wall_ms_median": statistics.median(wall), "wall_ms_mean": statistics.fmean(wall),
            "fps_inference_only": 1e3 / statistics.median(stages["inference"]),
        }
        print(run, json.dumps(out["models"][run]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
