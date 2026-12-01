"""Evaluate trained weights on a VisDrone split and save the metrics as JSON.

Usage:
    python scripts/val.py --weights runs/baseline/weights/best.pt
    python scripts/val.py --weights runs/baseline/weights/best.pt --split test --coco
    python scripts/val.py --weights runs/baseline/weights/best.pt --split train   # fit on the training images
    python scripts/val.py --weights runs/imgsz960/weights/best.pt --split test imgsz=960

Writes runs/<run>-val-<split>[-<tag>]/ (PR curves, confusion matrix plots) and metrics.json inside it, with:
  - overall P, R, mAP50, mAP50-95 (Ultralytics metrics, the numbers reported in the README)
  - per-class P, R, F1, mAP50, mAP75, mAP50-95 with image/instance counts
  - a confusion matrix at conf=0.25 (the plots Ultralytics writes use the val conf of 0.001)
  - speed in ms/image, parameter count and GFLOPs at the evaluation image size
  - with --coco: COCO-style AP by object size (small/medium/large) computed with pycocotools from the
    same predictions, with maxDets = max_det (500, as in the VisDrone-DET protocol) instead of COCO's 100
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # never pip-install at runtime; deps come from uv.lock

from common import RUNS_DIR, parse_overrides, visdrone_data_yaml

CM_CONF = 0.25
# Detections kept per image. Ultralytics' default is 300 and is silently raised to the largest ground-truth count
# of the evaluated split (val 317, test-dev 461, train 902), which would make val and test-dev use different caps.
# 500 is the cap of the official VisDrone-DET protocol and exceeds the object count of every val/test-dev image.
MAX_DET = 500


def make_validator_class():
    """DetectionValidator that also accumulates a confusion matrix at a deployment-style confidence threshold."""
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils.metrics import ConfusionMatrix

    class Validator(DetectionValidator):
        last = None

        def init_metrics(self, model):
            super().init_metrics(model)
            self.cm_deploy = ConfusionMatrix(names=model.names)
            Validator.last = self

        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            for si, pred in enumerate(preds):
                self.cm_deploy.process_batch(self._prepare_pred(pred), self._prepare_batch(si, batch), conf=CM_CONF)

        def eval_json(self, stats):
            return stats  # size metrics come from coco_eval.py (maxDets = max_det), not faster-coco-eval

    return Validator


def model_complexity(weights: Path, imgsz: int) -> dict:
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    m = YOLO(str(weights)).model
    return {"params": int(sum(p.numel() for p in m.parameters())), "gflops": float(get_flops(m, imgsz=imgsz))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="path to a .pt checkpoint")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"], help="'test' is VisDrone test-dev")
    parser.add_argument("--data", default=None, help="dataset YAML (default: repo-local VisDrone)")
    parser.add_argument("--coco", action="store_true", help="also compute COCO-style AP by object size (pycocotools)")
    parser.add_argument("--tag", default="", help="suffix for the output folder name, e.g. maxdet1000")
    parser.add_argument("overrides", nargs="*", help="extra val args as key=value")
    args = parser.parse_args()

    from ultralytics import YOLO

    weights = Path(args.weights)
    run_name = weights.parent.parent.name if weights.parent.name == "weights" else weights.stem
    name = f"{run_name}-val-{args.split}" + (f"-{args.tag}" if args.tag else "")
    overrides = parse_overrides(args.overrides)
    overrides.setdefault("max_det", MAX_DET)
    data = args.data or str(visdrone_data_yaml())

    Validator = make_validator_class()
    model = YOLO(str(weights))
    metrics = model.val(
        data=data,
        split=args.split,
        project=str(RUNS_DIR),
        name=name,
        exist_ok=True,
        save_json=args.coco,
        validator=Validator,
        **overrides,
    )
    v = Validator.last
    imgsz = v.args.imgsz if isinstance(v.args.imgsz, int) else max(v.args.imgsz)

    res = {k: float(val) for k, val in metrics.results_dict.items() if "mAP_" not in k}  # drop faster-coco-eval keys
    summary = {
        "weights": str(weights),
        "split": args.split,
        "imgsz": imgsz,
        "batch": int(v.args.batch),
        "max_det": int(v.args.max_det),
        "images": int(v.seen),
        "instances": int(metrics.nt_per_class.sum()),
        **res,
        "speed_ms_per_image": metrics.speed,
        **model_complexity(weights, imgsz),
        "per_class": metrics.summary(),
        "per_class_mAP50-95": {metrics.names[i]: float(m) for i, m in zip(metrics.ap_class_index, metrics.box.maps[metrics.ap_class_index])},
        "confusion_matrix": {
            "conf": CM_CONF,
            "iou": 0.5,
            "layout": "matrix[predicted][true]; last row/column = background (missed GT / false positive)",
            "names": [metrics.names[i] for i in range(len(metrics.names))] + ["background"],
            "matrix": v.cm_deploy.matrix.astype(int).tolist(),
        },
    }
    if args.coco:
        from coco_eval import evaluate_predictions

        summary["coco"] = evaluate_predictions(
            Path(metrics.save_dir) / "predictions.json", data, args.split, max_det=int(v.args.max_det)
        )
    out = Path(metrics.save_dir) / "metrics.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    brief = {k: summary[k] for k in summary if k.startswith("metrics/") or k in ("split", "imgsz", "params", "gflops")}
    if args.coco:
        brief["coco"] = {k: summary["coco"][k] for k in ("AP", "AP50", "AP_small", "AP_medium", "AP_large")}
    print(json.dumps(brief, indent=2))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
