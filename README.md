# Design, optimization, and comparative evaluation of modern YOLO models for real-world object detection

CMPE 401 Instructor-defined Project 1: small-object detection on VisDrone2019-DET with Ultralytics YOLO.

## Objective

Drone imagery is hard for single-stage detectors. Most VisDrone objects are under 32x32 pixels, scenes often hold more than 100 objects, and several classes differ only in fine detail (pedestrian vs. people, tricycle vs. awning-tricycle).

This project trains a YOLO11 baseline (Part I), analyses how it fits the data (Part II), runs controlled single-variable experiments (Part III), improves the model based on that analysis (Part IV), and compares YOLO11 with YOLOv8 and YOLO26 (Part V). Each experiment has a detailed write-up in [`experiments/`](experiments/).

## Repository layout

```
configs/      baseline.yaml (Part I), grid_e50.yaml (50-epoch reference for Parts III-V), models/ (P2 variants)
scripts/      prepare_data, train, val (+ coco_eval for AP by size), checkpoint_gap, transfer_weights, benchmark_speed
experiments/  one write-up per experiment and improvement iteration
results/      dataset stats, per-run metrics (runs/), latency benchmarks (speed/), figures
datasets/     (git-ignored) VisDrone, after prepare_data.py
runs/         (git-ignored) training outputs and weights
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/). `uv sync` installs Python 3.12 and the locked dependencies, including the CUDA build of PyTorch. Training needs an NVIDIA GPU in practice.

```bash
uv sync
uv run scripts/prepare_data.py               # VisDrone train / val / test-dev -> datasets/VisDrone (~2 GB)

uv run scripts/train.py --config configs/baseline.yaml --name baseline
uv run scripts/val.py --weights runs/baseline/weights/best.pt --split test --coco
```

Each experiment is the reference config plus one `key=value` override, for example `uv run scripts/train.py --config configs/grid_e50.yaml --name e50-s640 model=yolo11s.pt`. [Trained models](#trained-models) lists the command for every run. If a run does not fit in GPU memory, lower `batch`.

## Dataset

| Split | Images | Instances | Objects / image (mean / max) | COCO-small (< 32² px) | Median object size at 640 px input | Objects < 8 px at 640 px input |
|---|---|---|---|---|---|---|
| train | 6,471 | 343,205 | 53.0 / 902 | 60.5% | 11.1 px | 33.3% |
| val | 548 | 38,759 | 70.7 / 317 | 68.6% | 11.3 px | 31.0% |
| test-dev | 1,610 | 75,102 | 46.6 / 461 | 67.7% | 9.8 px | 40.5% |

![Dataset statistics](results/figures/dataset_stats.png)

- At 640 px input the median training object is 11 px across, about one cell of YOLO11's finest (stride-8) feature map, and a third of all objects are smaller than one cell.
- Classes are imbalanced. Car (144.9k instances) outnumbers awning-tricycle (3.2k) 45 to 1.
- The 6,471 training images come from only 208 video sequences, so many are near-duplicates of the same scene.
- Test-dev objects are smaller than training objects, so test-dev scores come out below val scores.

## Evaluation protocol

All metrics come from `scripts/val.py` on each run's `best.pt` (the epoch with the highest val mAP50-95). Because val selects the checkpoint, test-dev is the unbiased estimate.

- Every evaluation keeps 500 detections per image, the VisDrone-DET protocol value. Ultralytics otherwise raises its default per split, which scores val and test-dev under different caps.
- AP by object size uses pycocotools with COCO size bins in original-image pixels.
- Confusion matrices use conf ≥ 0.25.
- This is not the official VisDrone toolkit, so the numbers are not comparable with the VisDrone leaderboard.

## Part I: Baseline model

| Setting | Value |
|---|---|
| Model | YOLO11n, COCO-pretrained, 2.61 M parameters, 6.6 GFLOPs |
| Training | 640 px, batch 16, 100 epochs (best epoch 88), seed 0, deterministic |
| Optimizer | SGD, lr0 0.01 with linear decay to 1e-4, weight decay 5e-4 |
| Augmentation | Ultralytics defaults (mosaic, off for the last 10 epochs) |
| Hardware | NVIDIA RTX 4060 Laptop GPU (8 GB), PyTorch 2.14.1, Ultralytics 8.4.220 |
| Training time | 1.30 h |

The optimizer is pinned to SGD because Ultralytics' `optimizer=auto` picks a different optimizer depending on run length, which would confound comparisons between 50- and 100-epoch runs.

| Split | Precision | Recall | mAP50 | mAP50-95 | AP small | AP medium | AP large |
|---|---|---|---|---|---|---|---|
| val | 0.447 | 0.346 | 0.331 | 0.188 | 0.101 | 0.285 | 0.471 |
| test-dev | 0.398 | 0.301 | 0.274 | 0.152 | 0.066 | 0.236 | 0.346 |

![Baseline training and validation losses](results/figures/baseline_losses.png)

| Class | Train instances | Median size (px) | val mAP50-95 | test-dev mAP50-95 |
|---|---|---|---|---|
| pedestrian | 79,337 | 18 | 0.150 | 0.089 |
| people | 27,059 | 17 | 0.097 | 0.039 |
| bicycle | 10,480 | 25 | 0.039 | 0.026 |
| car | 144,867 | 33 | 0.496 | 0.409 |
| van | 24,956 | 37 | 0.253 | 0.196 |
| truck | 12,875 | 46 | 0.198 | 0.200 |
| tricycle | 4,812 | 34 | 0.114 | 0.075 |
| awning-tricycle | 3,246 | 36 | 0.073 | 0.076 |
| bus | 5,926 | 49 | 0.313 | 0.324 |
| motor | 29,647 | 23 | 0.147 | 0.091 |

Per-class AP follows object size more than instance count. Pedestrian has the second-most training instances but scores 0.150, while bus has 5.9k instances and scores 0.313 because buses are large.

At conf ≥ 0.25 most errors are missed objects, not wrong classes. On test-dev the model misses 86% of people, 77% of pedestrians, 76% of bicycles and 74% of motors, the four classes with the smallest objects. The main confusion is vans labelled as cars (39% of vans).

![Baseline confusion matrix on test-dev](results/figures/baseline_confusion_test.png)

## Part II: Loss curves and fitting analysis

Training and validation losses fall together for about 90 epochs. Val mAP50-95 peaks at epoch 88 and reaches 90% of that peak by epoch 41.

The training loss stays above the validation loss because Ultralytics computes it on mosaic-augmented images, which are harder than the clean validation images. The loss curves therefore cannot show the generalisation gap. Instead, `scripts/checkpoint_gap.py` evaluates every tenth checkpoint on 1,000 training images and on val, with the same clean evaluation for both.

![Train-subset vs val mAP of the same checkpoints](results/figures/baseline_gap.png)

| Epoch | 1 | 21 | 41 | 61 | 81 | 100 |
|---|---|---|---|---|---|---|
| train-subset mAP50-95 | 0.095 | 0.174 | 0.205 | 0.230 | 0.251 | 0.258 |
| val mAP50-95 | 0.083 | 0.152 | 0.169 | 0.180 | 0.185 | 0.187 |
| gap | 0.012 | 0.022 | 0.036 | 0.050 | 0.066 | 0.071 |

The gap widens steadily. In the last 10 epochs, with mosaic off, the training losses drop by 5% to 8% while val mAP50-95 slips from 0.189 to 0.187. This is mild overfitting, and `best.pt` (epoch 88) comes before it.

Splitting the same evaluation by object size shows two different problems:

| AP@[.50:.95] | small | medium | large | all |
|---|---|---|---|---|
| train subset | 0.100 | 0.363 | 0.594 | 0.253 |
| val | 0.101 | 0.285 | 0.471 | 0.188 |
| test-dev | 0.066 | 0.236 | 0.346 | 0.152 |

- **Small objects are underfit.** AP on training images equals AP on val, so the model does no better on images it has seen 100 times. The training set holds over 200k small instances, so the limit is not the amount of data but the model's capacity at the right scale. At 640 px most small objects are 4 to 16 px across, at or below the 8 px stride of the finest detection layer, and more training cannot recover detail the input resolution has already discarded.
- **Medium and large objects overfit.** AP on training images exceeds val by 0.078 and 0.123. The dataset is small (about 5% of COCO's size), and its 6,471 training images come from only 208 source sequences, so even a 2.6 M-parameter network can memorise the vehicles and scenes that repeat across frames.

Small-object bias is the main error. Fixing it needs more resolution per object, from a larger input (Part III) or a finer detection layer (Part IV).

## Part III: Controlled experiments

Each experiment changes one setting of the 50-epoch reference `e50-n640` and is compared with the run that differs only in that setting. 960 px does not fit in 8 GB at batch 16, so the resolution pair runs at batch 8. The batch-size experiment shows that batch 8 vs 16 makes no difference.

| Experiment | Change | Compared with | val mAP50-95 | test-dev mAP50-95 | Δ test-dev | test-dev AP small | GFLOPs | Train time |
|---|---|---|---|---|---|---|---|---|
| Reference `e50-n640` | YOLO11n, 640 px, batch 16, 50 epochs | n/a | 0.181 | 0.147 | n/a | 0.060 | 6.6 | 0.65 h |
| [Training length](experiments/part3-epochs.md) | 50 to 100 epochs | reference | 0.188 | 0.152 | +0.005 | 0.066 | 6.6 | 1.30 h |
| [Batch size](experiments/part3-batch-size.md) | batch 16 to 8 | reference | 0.180 | 0.147 | −0.0003 | 0.062 | 6.6 | 0.83 h |
| [Model size](experiments/part3-model-size.md) | YOLO11n to YOLO11s | reference | 0.223 | 0.180 | +0.033 | 0.085 | 21.7 | 1.02 h |
| [Input resolution](experiments/part3-resolution.md) | 640 to 960 px | 640 px at batch 8 | 0.249 | 0.199 | +0.052 | 0.103 | 15.0 | 1.38 h |
| [Run-to-run noise](experiments/part3-seed.md) | seed 0 to 1 | reference | 0.181 | 0.147 | −0.0005 | 0.061 | 6.6 | 0.66 h |

A different seed changes mAP50-95 by at most 0.0005, so differences of a few thousandths are noise.

![Validation curves of the Part III runs](results/figures/part3_curves.png)
![AP by object size on test-dev](results/figures/part3_sizeap_test.png)

- **Input resolution has the largest effect** (+0.052, +35%). Small-object AP rises 65%, and the smallest classes gain the most (bicycle +102%, people +62%). This confirms the Part II diagnosis that small objects were under-resolved.
- **Model size comes second** (+0.033, +23%) at more FLOPs than the resolution change. YOLO11s also overfits more. Its train/val gap is 0.101 against 0.047 for YOLO11n, and its best checkpoint is epoch 42 of 50.
- **Training length adds little** (+0.005) for twice the GPU time, and most of the extra training fits the training images.
- **Batch size has no effect**, because gradients accumulate to the same nominal batch of 64 either way.

## Part IV: Iterative model improvement

Three iterations, each changing one thing. Iteration 1 targets the overfitting found in Part II. Iterations 2 and 3 target the small-object bias.

**Iteration 1: keep mosaic on for the whole run** (`close_mosaic=0`, [write-up](experiments/part4-iter1-close-mosaic.md)). The baseline overfits slightly once mosaic switches off for the last 10 epochs, so this run keeps it on. It removes the late val dip, but val (0.188 to 0.189) and test-dev (0.152 to 0.152) mAP50-95 are unchanged, and so is the train/val gap (0.071 to 0.070). The gap keeps growing under mosaic, so the switch does not cause it. Not adopted.

**Iteration 2: standard P2 detection head** ([write-up](experiments/part4-iter2-p2-head.md)). A stride-4 (P2) level gives the head 4 times as many cells for small objects. Small-object AP rose as expected, but overall mAP fell because large-object AP dropped 17% to 23%. The standard P2 layout shifts the index of every later layer, so the neck and head lose their COCO pretrained weights, and the classification branch shrinks from 80 to 32 channels. Not adopted.

**Iteration 3: P2 level added to the unchanged network** ([write-up](experiments/part4-iter3-p2-addon.md)). This keeps every YOLO11n layer and its COCO weights and adds the P2 level as a fourth detection input. `scripts/transfer_weights.py` moves the pretrained head weights to their new index.

| Run | val mAP50-95 | test-dev mAP50-95 | test-dev AP small | test-dev AP large | GFLOPs |
|---|---|---|---|---|---|
| Reference (640 px, batch 8) | 0.180 | 0.147 | 0.062 | 0.354 | 6.6 |
| Iteration 2: standard P2 head | 0.176 | 0.141 | 0.065 | 0.294 | 10.5 |
| **Iteration 3: P2 added to YOLO11n** | **0.187** | **0.153** | 0.068 | 0.337 | 10.7 |

![AP by object size on test-dev, Part IV](results/figures/part4_sizeap_test.png)

Iteration 3 raises mAP50-95 by 0.006 on test-dev (+4%), about twelve times the seed noise. Small-object AP rises 10% on test-dev and 14% on val, people and pedestrian gain 18% to 40%, and medium and large objects are unchanged within noise. Iteration 2's losses therefore came from the lost pretraining, not the P2 level. Iteration 3 is adopted. Per FLOP, a larger input image (+0.052 at 15.0 GFLOPs) is still the stronger change.

On dense batches the P2 runs needed more than the 8 GB of GPU memory, and those epochs spilled into system memory, which inflates their training times.

## Part V: Multi-version YOLO comparison

All models use the Part III reference recipe (640 px, batch 16, 50 epochs, SGD), not each model's own tuned recipe ([write-up](experiments/part5-version-comparison.md)). Latency is batch 1 in FP16 on the RTX 4060 Laptop GPU. Repeated measurements of the same model differ by up to about 0.3 ms.

| Model | Params (M) | GFLOPs | val mAP50-95 | test-dev mAP50-95 | test-dev AP small | Train time | Inference ms |
|---|---|---|---|---|---|---|---|
| YOLOv8n | 3.14 | 8.8 | 0.179 | 0.143 | 0.060 | 0.64 h | 5.1 |
| YOLO11n | 2.61 | 6.6 | 0.181 | 0.147 | 0.060 | 0.65 h | 6.2 |
| YOLO26n | 2.54 | 6.1 | 0.175 | 0.148 | 0.065 | 0.92 h | 7.3 |
| YOLO11s (Part III) | 9.43 | 21.7 | 0.223 | 0.180 | 0.085 | 1.02 h | 6.4 |
| YOLO11n at 960 px (Part III) | 2.61 | 15.0 | 0.249 | 0.199 | 0.103 | 1.38 h | 7.0 |
| YOLO11n + P2 (Part IV) | 2.69 | 10.7 | 0.187 | 0.153 | 0.068 | 2.56 h | 7.0 |

![Accuracy vs latency](results/figures/part5_tradeoff.png)

- The three nano models are within 0.006 mAP50-95 of each other, and YOLO26n ranks differently on val and test-dev. YOLO11n has the best accuracy per parameter.
- All three make the same errors, including vans labelled as cars and 75% to 88% of people, pedestrians, bicycles and motors missed at conf 0.25. Confusion matrices: [YOLOv8n](results/figures/e50-v8n640_confusion_test.png), [YOLO11n](results/figures/e50-n640_confusion_test.png), [YOLO26n](results/figures/e50-26n640_confusion_test.png).
- YOLO26n trains 43% slower per epoch.
- At batch 1, latency does not follow FLOPs. YOLOv8n is the fastest nano model, and YOLO11s costs only about 0.2 ms more than YOLO11n at 3.3 times the FLOPs.

## Test-challenge (optional)

Not attempted. `uv run scripts/prepare_data.py --challenge` downloads the test-challenge images.

## Key findings

1. **Small objects limit the model, and the cause is underfitting.** The baseline (0.152 test-dev) scores the same small-object AP on its training images as on val.
2. **Loss curves cannot show the generalisation gap here,** because the training loss is computed on augmented images. Clean evaluation of checkpoints shows the gap growing to 0.071, almost entirely on medium and large objects.
3. **Input resolution is the most effective change.** 960 px gives +0.052 mAP50-95 and +65% small-object AP. A larger model gives +0.033 but overfits more, and training length and batch size barely matter.
4. **A P2 detection level helps only when it is added without discarding pretrained weights.** The standard layout lost 0.006, and adding it to the unchanged YOLO11n gained 0.006.
5. **The YOLO version matters little.** YOLOv8n, YOLO11n and YOLO26n are within 0.006 of each other under the same recipe and make the same errors.

The best model trained here is YOLO11n at 960 px: 0.199 test-dev and 0.249 val mAP50-95.

## Trained models

Weights are not committed. Each run writes `runs/<name>/weights/best.pt`, and [`results/runs/`](results/runs/) holds each run's settings, per-epoch results and metrics. To reproduce a run, prepare the data, train, then evaluate:

| Run | Part | `uv run scripts/train.py ...` |
|---|---|---|
| `baseline` | I, II | `--config configs/baseline.yaml --name baseline` |
| `e100-n640-nocm` | IV.1 | `--config configs/baseline.yaml --name e100-n640-nocm close_mosaic=0` |
| `e50-n640` | III, V | `--config configs/grid_e50.yaml --name e50-n640` |
| `e50-n640-seed1` | III | `--config configs/grid_e50.yaml --name e50-n640-seed1 seed=1` |
| `e50-n640-b8` | III, IV | `--config configs/grid_e50.yaml --name e50-n640-b8 batch=8` |
| `e50-s640` | III | `--config configs/grid_e50.yaml --name e50-s640 model=yolo11s.pt` |
| `e50-n960-b8` | III | `--config configs/grid_e50.yaml --name e50-n960-b8 batch=8 imgsz=960` |
| `e50-n640-p2-b8` | IV.2 | `--config configs/grid_e50.yaml --name e50-n640-p2-b8 batch=8 model=configs/models/yolo11n-p2.yaml pretrained=yolo11n.pt` |
| `e50-n640-p2add-b8` | IV.3 | see [iteration 3](experiments/part4-iter3-p2-addon.md) (needs `transfer_weights.py` first) |
| `e50-v8n640` | V | `--config configs/grid_e50.yaml --name e50-v8n640 model=yolov8n.pt` |
| `e50-26n640` | V | `--config configs/grid_e50.yaml --name e50-26n640 model=yolo26n.pt` |

```bash
uv run scripts/val.py --weights runs/<name>/weights/best.pt --split val --coco
uv run scripts/val.py --weights runs/<name>/weights/best.pt --split test --coco
uv run scripts/checkpoint_gap.py --run <name> --only-last
```

With `seed=0` and `deterministic=True`, rerunning a command on the same software reproduces the training losses exactly.

## Team and contributions

Individual project by Marcus Lee.

## References

- Ultralytics YOLO11: https://docs.ultralytics.com/models/yolo11/
- Ultralytics YOLO26: https://docs.ultralytics.com/models/yolo26/
- Ultralytics: https://github.com/ultralytics/ultralytics
- VisDrone dataset: https://github.com/VisDrone/VisDrone-Dataset
