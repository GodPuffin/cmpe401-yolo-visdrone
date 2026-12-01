# Part IV, iteration 2: small-object bias with a standard P2 head (e50-n640-p2-b8)

## Baseline
`e50-n640-b8`: YOLO11n, 640 px, batch 8, 50 epochs ([`configs/grid_e50.yaml`](../configs/grid_e50.yaml) with `batch=8`). This is the matched reference, since the P2 model needs batch 8 to fit in 8 GB of GPU memory.

## Evidence from Part II and hypothesis
- On the baseline, small-object AP is the same on training images and on val (0.100 vs 0.101). The model underfits small objects rather than memorising them.
- At 640 px input the median object is 11 px, and 33% of training objects are smaller than 8 px. YOLO11's finest detection layer has stride 8, so most of these objects fall inside a single P3 cell.
- At conf ≥ 0.25, the model misses 74% to 86% of the instances of the four smallest classes (people, pedestrian, bicycle, motor) on test-dev.

A detection head predicts one box distribution and one vector of class scores per feature-map cell. When an object is smaller than a cell, the backbone's downsampling mixes its features with the surrounding background, and part of the signal that separates a 6 px pedestrian from clutter is lost before the head sees it. Neighbouring small objects, such as crowds or parked motorbikes, also compete for the same cell. A stride-4 level (P2) gives the head a feature map with 4 times as many cells, built by upsampling P3 features and fusing them with the high-resolution backbone stage. That adds spatial resolution where Part II found the bias, for 4% more parameters. The compute cost is larger (+72% GFLOPs), because the new level works at high resolution.

Hypothesis: AP small and recall rise, and medium and large AP stay about the same.

## Experimental settings
Identical to `e50-n640-b8`: 640 px, batch 8, 50 epochs, SGD with lr0 0.01 and linear decay, default augmentation, seed 0, deterministic kernels, same hardware and evaluation.

The weight initialisation has to differ. Layers 0 to 16 (the backbone and the top-down path to P3) load from `yolo11n.pt` exactly as in the reference ("Transferred 297/593 items"). The new P2 branch, the bottom-up path and the Detect head have new layer indices or shapes, so they start from random weights. In the reference those layers start from COCO weights, except for the class-specific output convolution. This handicaps the P2 model, if anything.

## Controlled modification
One change: the architecture [`configs/models/yolo11n-p2.yaml`](../configs/models/yolo11n-p2.yaml), with Detect on P2, P3, P4 and P5 instead of P3, P4 and P5, loaded from the same COCO checkpoint.

```bash
uv run scripts/train.py --config configs/grid_e50.yaml --name e50-n640-p2-b8 batch=8 \
    model=configs/models/yolo11n-p2.yaml pretrained=yolo11n.pt
uv run scripts/val.py --weights runs/e50-n640-p2-b8/weights/best.pt --split val --coco
uv run scripts/val.py --weights runs/e50-n640-p2-b8/weights/best.pt --split test --coco
```

## Evaluation

| Run | Detect levels | Split | P | R | mAP50 | mAP50-95 | AP small | AP medium | AP large | AR small |
|---|---|---|---|---|---|---|---|---|---|---|
| e50-n640-b8 | P3-P5 | val | 0.444 | 0.327 | 0.317 | 0.180 | 0.091 | 0.275 | 0.448 | 0.227 |
| e50-n640-p2-b8 | P2-P5 | val | 0.434 | 0.329 | 0.314 | 0.176 | 0.101 | 0.262 | 0.346 | 0.246 |
| e50-n640-b8 | P3-P5 | test-dev | 0.393 | 0.299 | 0.267 | 0.147 | 0.062 | 0.231 | 0.354 | 0.197 |
| e50-n640-p2-b8 | P2-P5 | test-dev | 0.364 | 0.305 | 0.261 | 0.141 | 0.065 | 0.217 | 0.294 | 0.210 |

Per-class change in test-dev mAP50-95: people +23%, pedestrian +11%, car +2%, motor +2%, van −2%, awning-tricycle −26%, tricycle −17%, truck −14%, bus −7%, bicycle −9%.

Validation mAP50-95 during training (per-epoch evaluation), against the reference: 0.121 vs 0.132 at epoch 10, 0.163 vs 0.166 at epoch 30, 0.177 vs 0.181 at epoch 50. Train-subset vs val mAP50-95 at the final epoch is 0.208 vs 0.176 (gap 0.032), against 0.221 vs 0.180 (gap 0.041) for the reference.

Cost: 2.67 M parameters (+2.3%), 10.5 GFLOPs (+59%), 8.9 vs 15.0 training iterations per second (1.7 times slower per step), and 2.8-2.9 ms vs 1.6 ms per image for inference in `val.py` (batch 16, FP32). Wall-clock training took 2.19 h, but memory rather than compute explains most of that. On dense batches, the P2 level's 25,600 extra anchors pushed the assigner past the 8 GB card (Ultralytics reported up to 11.6 GB reserved), and the overflow spilled into shared system memory. Ten epochs took 211 to 633 s instead of the median 98 s, adding 0.86 h. Without them the run would take about 1.36 h (50 × 98 s), 1.6 times the reference.

## Analysis
The P2 level did what the hypothesis predicted for small objects. Small-object AP rose 11% on val and 5% on test-dev, small-object recall rose by 0.019 and 0.013, and the two person classes gained 11% to 23% on test-dev. Overall mAP50-95 still fell (−0.004 val, −0.006 test-dev), because medium and especially large objects got worse. Large-object AP fell 23% on val and 17% on test-dev, and the larger vehicle classes (truck, tricycle, awning-tricycle, bus) dropped 7% to 26%.

The P2 level itself does not cause these losses. The standard P2 layout changes two other things at the same time.

1. **Weight initialisation.** Inserting the P2 branch shifts the index of every later layer. The bottom-up path (P3 to P4 to P5) and all Detect branches therefore cannot load their COCO weights and start from random weights (Ultralytics transferred 297 of 593 tensors). In the reference these layers are pretrained. Large objects come mostly from the deep P4 and P5 branches, which lost their pretraining.
2. **Head width and class initialisation.** When fine-tuning `yolo11n.pt`, Ultralytics 8.4.220 keeps the COCO width of the classification branch (80 channels at every level) and copies the output rows of the four classes whose names match COCO (bicycle, car, truck, bus). It only does this when the head's input widths match the source model. With the P2 layout they do not, so Ultralytics sizes the classification branch from the head's first input, the 32-channel P2 map. The branch is 32 channels at every level, 2.5 times narrower than the reference, and no class rows are copied. The box branch is 64 channels in both models. Loading both models in the same Ultralytics version confirms this: the reference reports "Remapped 4/10 cls head rows" and has 80-channel classification branches, and the P2 model has 32.

The training curves agree. The P2 model starts 0.011 behind the reference at epoch 10 and is still closing the gap at epoch 50, where it is 0.004 behind. It also fits the training images less well (train-subset 0.208 vs 0.221) and has a smaller train/val gap. It is undertrained, not overfitted, and 50 epochs were not enough to recover from the lost initialisation.

## Conclusion
Not adopted. The small-object gain is real, but this layout gives up the pretrained deep layers and most of the classification branch's width, which matter more for medium and large objects. The experiment therefore does not isolate the effect of a stride-4 level. Iteration 3 does: it adds P2 as a fourth level on top of the unchanged YOLO11n, so every original layer keeps its COCO weights and the head keeps its widths ([part4-iter3-p2-addon.md](part4-iter3-p2-addon.md)).
