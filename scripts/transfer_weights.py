"""Build a COCO-initialised checkpoint for a modified architecture by copying weights from a stock checkpoint.

Usage:
    python scripts/transfer_weights.py --cfg configs/models/yolo11n-p2add.yaml --weights yolo11n.pt \
        --remap 23:26 --out runs/init/yolo11n-p2add-coco.pt

Ultralytics transfers pretrained weights by matching parameter names (which contain the layer index) and shapes.
When new layers are inserted before the Detect head, its index changes and its COCO weights would be dropped.
--remap SRC:DST renames layer SRC of the source checkpoint to DST before matching. The result is a normal
checkpoint that can be passed as `model=` to scripts/train.py, so fine-tuning then follows exactly the same
path as `model=yolo11n.pt` (Ultralytics keeps the COCO width of the classification branch and remaps the
class rows of the output convolution by class name: bicycle, car, truck and bus for VisDrone).
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--remap", nargs="*", default=[], help="SRC:DST layer index pairs")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(0)
    src = YOLO(args.weights).model
    nc = src.yaml.get("nc", 80)
    dst = DetectionModel(args.cfg, nc=nc, verbose=False)
    dst.names = dict(src.names)  # keep class names so fine-tuning can remap class rows by name, as for the source
    remap = {int(a): int(b) for a, b in (p.split(":") for p in args.remap)}
    sd = {}
    for k, v in src.float().state_dict().items():
        parts = k.split(".")  # model.<idx>.<...>
        if parts[0] == "model" and int(parts[1]) in remap:
            parts[1] = str(remap[int(parts[1])])
        sd[".".join(parts)] = v
    own = dst.state_dict()
    matched = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    dst.load_state_dict(matched, strict=False)
    new = [k for k in own if k not in matched]
    print(f"transferred {len(matched)}/{len(own)} tensors; not transferred ({len(new)}):")
    print(sorted({".".join(k.split(".")[:3]) for k in new}))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": dst.half(), "train_args": {}, "date": None, "version": None}, args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
