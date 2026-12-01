"""COCO-style evaluation of an Ultralytics predictions.json against VisDrone YOLO labels (pycocotools).

Used by `val.py --coco`; can also be run on its own:
    python scripts/coco_eval.py runs/baseline-val-val/predictions.json --split val

Reports AP (IoU .50:.95), AP50, AP75 and AP / AR by object size, overall and per class. Object size follows the
COCO definition on original-image pixels: small < 32^2, medium 32^2-96^2, large >= 96^2. The detection cap
per image is max_det (500 in val.py, the VisDrone-DET protocol value) instead of COCO's 100, since dense VisDrone
images regularly contain more than 100 objects; AP at the COCO cap of 100 is also returned for reference.
These numbers use COCO's 101-point interpolation and are therefore close to, but not identical with,
Ultralytics' mAP50-95. VisDrone "ignored regions" are dropped by the label conversion and are not used.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

AREAS = ("all", "small", "medium", "large")


def build_gt(data_yaml: str, split: str):
    from ultralytics.utils import YAML

    data = YAML.load(data_yaml)
    root = Path(data["path"])
    img_dir = root / data[split]
    lbl_dir = root / str(data[split]).replace("images", "labels", 1)
    names = data["names"]
    images, anns, ids = [], [], {}
    for i, im in enumerate(sorted(img_dir.glob("*.jpg"))):
        w, h = Image.open(im).size
        ids[im.stem] = i
        images.append({"id": i, "file_name": im.name, "width": w, "height": h})
        lf = lbl_dir / f"{im.stem}.txt"
        if not (lf.exists() and lf.stat().st_size):
            continue
        for c, cx, cy, bw, bh in np.loadtxt(lf, ndmin=2):
            bw, bh = bw * w, bh * h
            anns.append({
                "id": len(anns) + 1, "image_id": i, "category_id": int(c) + 1, "iscrowd": 0,
                "bbox": [cx * w - bw / 2, cy * h - bh / 2, bw, bh], "area": bw * bh,
            })
    cats = [{"id": k + 1, "name": v} for k, v in sorted(names.items())]
    return {"images": images, "annotations": anns, "categories": cats}, ids


def _mean_valid(x: np.ndarray) -> float:
    x = x[x > -1]
    return float(x.mean()) if x.size else float("nan")


def evaluate_predictions(pred_json: str | Path, data_yaml: str, split: str, max_det: int = 300) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt_dict, ids = build_gt(data_yaml, split)
    preds = json.loads(Path(pred_json).read_text(encoding="utf-8"))
    dets = [
        {"image_id": ids[str(Path(p.get("file_name", str(p["image_id"]))).stem)], "category_id": p["category_id"],
         "bbox": p["bbox"], "score": p["score"]}
        for p in preds
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = gt_dict
        gt.createIndex()
        dt = gt.loadRes(dets) if dets else COCO()
        E = COCOeval(gt, dt, "bbox")
        E.params.maxDets = sorted({1, 10, 100, int(max_det)})
        E.evaluate()
        E.accumulate()
    P, R = E.eval["precision"], E.eval["recall"]  # P: [T, R, K, A, M], R: [T, K, A, M]
    m_last, m100 = len(E.params.maxDets) - 1, E.params.maxDets.index(100)
    iou = E.params.iouThrs
    t50, t75 = int(np.argmin(abs(iou - 0.5))), int(np.argmin(abs(iou - 0.75)))

    out = {
        "max_det": int(max_det),
        "AP": _mean_valid(P[:, :, :, 0, m_last]),
        "AP50": _mean_valid(P[t50, :, :, 0, m_last]),
        "AP75": _mean_valid(P[t75, :, :, 0, m_last]),
        "AP_maxdet100": _mean_valid(P[:, :, :, 0, m100]),
    }
    for a, area in enumerate(AREAS[1:], start=1):
        out[f"AP_{area}"] = _mean_valid(P[:, :, :, a, m_last])
        out[f"AP50_{area}"] = _mean_valid(P[t50, :, :, a, m_last])
    for a, area in enumerate(AREAS):
        out[f"AR_{area}"] = _mean_valid(R[:, :, a, m_last])
    gt_area = np.array([x["area"] for x in gt_dict["annotations"]])
    out["gt_counts"] = {
        "small": int((gt_area < 32**2).sum()),
        "medium": int(((gt_area >= 32**2) & (gt_area < 96**2)).sum()),
        "large": int((gt_area >= 96**2).sum()),
    }
    per_class = {}
    for k, cat in enumerate(gt_dict["categories"]):
        per_class[cat["name"]] = {
            "AP": _mean_valid(P[:, :, k, 0, m_last]),
            "AP50": _mean_valid(P[t50, :, k, 0, m_last]),
            **{f"AP_{area}": _mean_valid(P[:, :, k, a, m_last]) for a, area in enumerate(AREAS[1:], start=1)},
        }
    out["per_class"] = per_class
    return out


def main() -> None:
    from common import visdrone_data_yaml

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", help="predictions.json written by val.py --coco (Ultralytics save_json)")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--data", default=None)
    parser.add_argument("--max-det", type=int, default=500)
    args = parser.parse_args()
    res = evaluate_predictions(args.predictions, args.data or str(visdrone_data_yaml()), args.split, args.max_det)
    print(json.dumps({k: v for k, v in res.items() if k != "per_class"}, indent=2))


if __name__ == "__main__":
    main()
