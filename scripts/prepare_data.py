"""Download VisDrone2019-DET and convert it to YOLO format under datasets/VisDrone.

Usage:
    python scripts/prepare_data.py               # train / val / test-dev (~2 GB)
    python scripts/prepare_data.py --challenge   # also fetch test-challenge images (~300 MB, no labels)

The train/val/test-dev download and annotation conversion are handled by Ultralytics'
built-in VisDrone.yaml. Resulting layout:

    datasets/VisDrone/
        images/{train,val,test}/*.jpg
        labels/{train,val,test}/*.txt
        images/test-challenge/*.jpg    (only with --challenge)
"""

import argparse
import shutil

from common import VISDRONE_DIR, visdrone_data_yaml

CHALLENGE_ZIP = "VisDrone2019-DET-test-challenge.zip"


def download_challenge() -> None:
    from ultralytics.utils import ASSETS_URL
    from ultralytics.utils.downloads import download

    target = VISDRONE_DIR / "images" / "test-challenge"
    if target.exists() and any(target.glob("*.jpg")):
        print(f"test-challenge already present at {target}")
        return

    download([f"{ASSETS_URL}/{CHALLENGE_ZIP}"], dir=VISDRONE_DIR)
    extracted = VISDRONE_DIR / CHALLENGE_ZIP.removesuffix(".zip")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(extracted / "images"), str(target))
    shutil.rmtree(extracted, ignore_errors=True)
    print(f"test-challenge images: {len(list(target.glob('*.jpg')))} -> {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--challenge", action="store_true", help="also download the unlabeled test-challenge split")
    args = parser.parse_args()

    from ultralytics.data.utils import check_det_dataset

    data_yaml = visdrone_data_yaml()
    info = check_det_dataset(str(data_yaml), autodownload=True)
    for split in ("train", "val", "test"):
        split_dir = VISDRONE_DIR / "images" / split
        n = len(list(split_dir.glob("*.jpg"))) if split_dir.exists() else 0
        print(f"{split:>5}: {n} images")
    print(f"classes ({info['nc']}): {list(info['names'].values())}")

    if args.challenge:
        download_challenge()


if __name__ == "__main__":
    main()
