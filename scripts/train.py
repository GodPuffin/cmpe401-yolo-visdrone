"""Train a YOLO model on VisDrone from a config file, with optional key=value overrides.

Usage:
    python scripts/train.py --config configs/baseline.yaml --name baseline
    python scripts/train.py --config configs/baseline.yaml --name imgsz960 imgsz=960
    python scripts/train.py --config configs/baseline.yaml --name smoke --data coco8.yaml epochs=1

Every run is written to runs/<name>/ (weights/, results.csv, args.yaml, plots).
Any Ultralytics train argument can be set in the config or as an override:
https://docs.ultralytics.com/modes/train/#train-settings
"""

import argparse

from common import RUNS_DIR, load_config, parse_overrides, visdrone_data_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="training config YAML (see configs/)")
    parser.add_argument("--name", required=True, help="run name; output goes to runs/<name>/")
    parser.add_argument("--data", default=None, help="dataset YAML (default: repo-local VisDrone)")
    parser.add_argument("--exist-ok", action="store_true", help="overwrite runs/<name>/ if it exists")
    parser.add_argument("overrides", nargs="*", help="extra train args as key=value")
    args = parser.parse_args()

    from ultralytics import YOLO

    cfg = load_config(args.config)
    cfg.update(parse_overrides(args.overrides))
    weights = cfg.pop("model")

    model = YOLO(weights)
    model.train(
        data=args.data or str(visdrone_data_yaml()),
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=args.exist_ok,
        **cfg,
    )


if __name__ == "__main__":  # guard required for dataloader workers on Windows
    main()
