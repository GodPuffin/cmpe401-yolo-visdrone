"""Shared paths and helpers for the training / evaluation scripts."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Override with CMPE401_DATASETS_DIR to keep datasets elsewhere (e.g. on a faster disk).
DATASETS_DIR = Path(os.environ.get("CMPE401_DATASETS_DIR", REPO_ROOT / "datasets"))
RUNS_DIR = REPO_ROOT / "runs"
VISDRONE_DIR = DATASETS_DIR / "VisDrone"
VISDRONE_YAML = DATASETS_DIR / "VisDrone.yaml"


def visdrone_data_yaml() -> Path:
    """Return a VisDrone data YAML whose `path` points inside this repo's datasets/ folder.

    Ultralytics ships its own VisDrone.yaml (with an auto-download + YOLO-label conversion
    script), but resolves relative paths against a global settings directory. This writes a
    copy with an absolute path so the dataset always lives at <repo>/datasets/VisDrone
    regardless of where the script is launched from or which machine it runs on.
    """
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml

    data = YAML.load(check_yaml("VisDrone.yaml"))
    data.pop("yaml_file", None)
    data["path"] = str(VISDRONE_DIR)

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    YAML.save(VISDRONE_YAML, data)
    return VISDRONE_YAML


def load_config(path: str | Path) -> dict:
    """Load a training config YAML into a dict."""
    from ultralytics.utils import YAML

    return dict(YAML.load(path) or {})


def parse_overrides(pairs: list[str]) -> dict:
    """Turn ['epochs=50', 'imgsz=960', 'cos_lr=true'] into a typed dict (same rules as the `yolo` CLI)."""
    from ultralytics.cfg import smart_value

    out = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Override must look like key=value, got: {pair!r}")
        key, value = pair.split("=", 1)
        out[key.strip()] = smart_value(value.strip())
    return out
