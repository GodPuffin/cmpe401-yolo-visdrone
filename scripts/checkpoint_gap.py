"""Evaluate a run's periodic checkpoints on a fixed subset of TRAINING images and on val, without augmentation.

Usage:
    python scripts/checkpoint_gap.py --run baseline              # epoch checkpoints (save_period > 0) + last.pt
    python scripts/checkpoint_gap.py --run e50-s640 --only-last  # final weights only

Training loss is computed on augmented images (mosaic, scale, HSV, flips), so train-vs-val loss curves mix
the effect of augmentation with the generalisation gap. Evaluating the same checkpoints on clean training
images and on val with the same metric isolates the gap. The subset is drawn once with a fixed seed and is
materialised as symlinks under datasets/VisDrone/trainsub/ (so the training label cache is not touched).
Writes runs/<run>/checkpoint_gap.json.
"""

import argparse
import json
import os
import random
import re
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")

from common import DATASETS_DIR, RUNS_DIR, VISDRONE_DIR, visdrone_data_yaml


def make_subset(n: int, seed: int) -> Path:
    from ultralytics.utils import YAML

    sub = VISDRONE_DIR / "trainsub"
    (sub / "images").mkdir(parents=True, exist_ok=True)
    (sub / "labels").mkdir(parents=True, exist_ok=True)
    imgs = sorted((VISDRONE_DIR / "images" / "train").glob("*.jpg"))
    pick = sorted(random.Random(seed).sample(imgs, n))
    existing = {p.name for p in (sub / "images").glob("*.jpg")}
    if existing != {p.name for p in pick}:
        for p in (sub / "images").glob("*"):
            p.unlink()
        for p in (sub / "labels").glob("*"):
            p.unlink()
        for p in pick:
            (sub / "images" / p.name).symlink_to(p)
            lbl = VISDRONE_DIR / "labels" / "train" / f"{p.stem}.txt"
            if lbl.exists():
                (sub / "labels" / lbl.name).symlink_to(lbl)
    data = YAML.load(visdrone_data_yaml())
    data.update({"val": "trainsub/images", "test": "trainsub/images"})
    out = DATASETS_DIR / f"VisDrone-trainsub{n}.yaml"
    YAML.save(out, data)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--n", type=int, default=1000, help="training images in the subset")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only-last", action="store_true", help="evaluate only the final weights (last.pt)")
    args = parser.parse_args()

    from ultralytics import YOLO

    sub_yaml, val_yaml = make_subset(args.n, args.seed), visdrone_data_yaml()
    wdir = RUNS_DIR / args.run / "weights"
    ckpts = sorted(wdir.glob("epoch*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
    rows = []
    for ck in ([] if args.only_last else ckpts) + [wdir / "last.pt"]:
        model = YOLO(str(ck))
        import torch

        epoch = int(torch.load(ck, map_location="cpu", weights_only=False)["epoch"]) + 1  # 1-based, as results.csv
        if epoch <= 0:  # last.pt is optimizer-stripped (epoch = -1) after training finishes
            epoch = sum(1 for _ in open(RUNS_DIR / args.run / "results.csv")) - 1
        row = {"checkpoint": ck.name, "epoch": epoch}
        for tag, data in (("train", sub_yaml), ("val", val_yaml)):
            m = model.val(data=str(data), split="val", max_det=500, plots=False, verbose=False, project=str(RUNS_DIR / "_gap"), name="tmp", exist_ok=True)
            r = m.results_dict
            row.update({f"{tag}_P": r["metrics/precision(B)"], f"{tag}_R": r["metrics/recall(B)"],
                        f"{tag}_mAP50": r["metrics/mAP50(B)"], f"{tag}_mAP50-95": r["metrics/mAP50-95(B)"]})
        print(json.dumps(row))
        rows.append(row)
    out = RUNS_DIR / args.run / "checkpoint_gap.json"
    out.write_text(json.dumps({"run": args.run, "train_subset_images": args.n, "seed": args.seed, "rows": rows}, indent=2))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
