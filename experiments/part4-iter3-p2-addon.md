# Part IV, iteration 3: P2 level without the confounds (e50-n640-p2add-b8)

## Baseline
`e50-n640-b8`: YOLO11n, 640 px, batch 8, 50 epochs, the same reference as iteration 2.

## Evidence and hypothesis
Iteration 2 ([part4-iter2-p2-head.md](part4-iter2-p2-head.md)) showed that a stride-4 level raises small-object AP and recall. Overall mAP still fell, because the standard P2 layout also re-initialised the bottom-up path and every Detect branch, and narrowed the classification branch from 80 to 32 channels at all levels. Large-object AP fell 17% to 23%.

Hypothesis: if the P2 level is added while every YOLO11n layer keeps its index, width and COCO weights, the small-object gain remains, the medium and large losses disappear, and overall mAP improves.

## Experimental settings
Identical to `e50-n640-b8`: 640 px, batch 8 (nominal 64), 50 epochs, SGD with lr0 0.01 decaying linearly to 1e-4, default augmentation, seed 0, deterministic kernels, same GPU and evaluation.

## Controlled modification
The architecture is [`configs/models/yolo11n-p2add.yaml`](../configs/models/yolo11n-p2add.yaml):

- Layers 0 to 22 are exactly YOLO11n (backbone, top-down path and bottom-up path).
- Three new layers upsample the P3 output to stride 4 and fuse it with the stride-4 backbone stage (layer 2), producing a 32-channel P2 feature map.
- Detect takes `[P3, P4, P5, P2]`. Its first three input widths match YOLO11n, so Ultralytics transfers the head as it does for the reference. It keeps the COCO classification-branch width (80 channels, now at all four levels) and copies the class rows for bicycle, car, truck and bus by name. The box branch is 64 channels, as in the reference.

Detect moves from layer 23 to layer 26, so `scripts/transfer_weights.py` builds the initial checkpoint by renaming layer 23 to 26 in `yolo11n.pt` before matching. It copies all 499 YOLO11n tensors unchanged, along with the COCO class names. On COCO's bus.jpg, the resulting checkpoint gives exactly the same detections as `yolo11n.pt`. The new layers and the P2 Detect branch start from random weights (seed 0). Fine-tuning then follows the same path as `model=yolo11n.pt`. Loading the checkpoint into a 10-class model reports "Remapped 4/10 cls head rows ... Transferred 563/563 items", against 499/499 for the reference.

```bash
uv run scripts/transfer_weights.py --cfg configs/models/yolo11n-p2add.yaml --weights yolo11n.pt \
    --remap 23:26 --out runs/init/yolo11n-p2add-coco.pt
uv run scripts/train.py --config configs/grid_e50.yaml --name e50-n640-p2add-b8 batch=8 \
    model=runs/init/yolo11n-p2add-coco.pt
uv run scripts/val.py --weights runs/e50-n640-p2add-b8/weights/best.pt --split val --coco
uv run scripts/val.py --weights runs/e50-n640-p2add-b8/weights/best.pt --split test --coco
```

Unlike the standard layout, the P2 features do not feed back into the bottom-up path. The change is one more prediction level and nothing else.

## Evaluation

The training log confirms the initialisation: "Remapped 4/10 cls head rows from pretrained weights by class name; Transferred 563/563 items from pretrained weights".

| Run | Split | P | R | mAP50 | mAP50-95 | AP small | AP medium | AP large | AR small | GFLOPs |
|---|---|---|---|---|---|---|---|---|---|---|
| e50-n640-b8 (reference) | val | 0.444 | 0.327 | 0.317 | 0.180 | 0.091 | 0.275 | 0.448 | 0.227 | 6.6 |
| e50-n640-p2-b8 (iteration 2) | val | 0.434 | 0.329 | 0.314 | 0.176 | 0.101 | 0.262 | 0.346 | 0.246 | 10.5 |
| **e50-n640-p2add-b8** | val | 0.447 | 0.340 | 0.327 | **0.187** | 0.103 | 0.274 | 0.454 | 0.252 | 10.7 |
| e50-n640-b8 (reference) | test-dev | 0.393 | 0.299 | 0.267 | 0.147 | 0.062 | 0.231 | 0.354 | 0.197 | |
| e50-n640-p2-b8 (iteration 2) | test-dev | 0.364 | 0.305 | 0.261 | 0.141 | 0.065 | 0.217 | 0.294 | 0.210 | |
| **e50-n640-p2add-b8** | test-dev | 0.405 | 0.309 | 0.278 | **0.153** | 0.068 | 0.234 | 0.337 | 0.214 | |

Change against the reference, to four decimals (val / test-dev): mAP50-95 +0.0068 / +0.0060, mAP50 +0.0095 / +0.0109, recall +0.0122 / +0.0102, AP small +0.0127 (+14%) / +0.0062 (+10%).

Per-class change in test-dev mAP50-95: people +40%, pedestrian +19%, tricycle +8%, bicycle +7%, motor +6%, car +4%, van +2%, bus +2%, truck 0%, awning-tricycle −10%. On val: people +26%, pedestrian +18%, motor +15%, car +5%, awning-tricycle −19%, bicycle −10%, truck −8%.

Validation mAP50-95 during training (per-epoch evaluation), against the reference: 0.131 vs 0.132 at epoch 10, 0.160 vs 0.155 at epoch 20, 0.174 vs 0.166 at epoch 30, 0.185 vs 0.176 at epoch 40, 0.188 vs 0.181 at epoch 50. Train-subset vs val mAP50-95 at the final epoch is 0.226 vs 0.187 (gap 0.039), against 0.221 vs 0.180 (gap 0.041) for the reference.

Cost: 2.69 M parameters (+3%), 10.7 GFLOPs (+62%), and 2.8 ms vs 1.6 ms per image for inference in `val.py` (batch 16, FP32). The median epoch took 102.9 s against 57.3 s (1.8 times). Wall-clock training took 2.56 h, of which 1.16 h came from twelve epochs (142 to 690 s each) in which the extra anchors on dense batches pushed memory past the 8 GB card and into shared system memory. Without those epochs the run would take about 1.43 h.

## Analysis
With the confounds removed, the P2 level improves the detector. mAP50-95 rises by 0.006 to 0.007 on both splits, about twelve times the seed-to-seed difference ([part3-seed.md](part3-seed.md)), and mAP50 and recall each rise by about 0.01. The gain appears where Part II predicted.

- **Small objects.** AP small rises 14% on val and 10% on test-dev, and small-object recall rises by 0.025 and 0.017. People and pedestrian, the two classes with the smallest median size (17 to 18 px in the original image), gain the most on both splits (+18% to +40%).
- **Medium and large objects are unchanged.** AP medium moves by −0.001 on val and +0.003 on test-dev, and AP large by +0.005 and −0.017, inside the AP-large noise of about 0.03 measured with the seed replicate. Keeping every YOLO11n layer and its COCO initialisation removed iteration 2's 17% to 23% loss on large objects. The re-initialisation and the narrower classification branch caused that loss, not the P2 level.
- **Convergence.** Unlike iteration 2, the model starts level with the reference at epoch 10 and pulls ahead steadily. The train/val gap is unchanged (0.039 vs 0.041). The extra level adds accuracy on training and validation images alike, which is what removing a bias should look like.
- **Loss curves** ([figure](../results/figures/part4_p2_curves.png)). Loss values cannot be compared across these architectures. The P2 models have four times as many anchors, so the assigner matches different anchors and the loss covers a different set. Iteration 3's losses step up around epoch 7 with no matching change in mAP. One possible explanation, not verified, is that the randomly initialised P2 level starts winning assignments for small objects at that point.
- **Per-class drops.** The few classes that move down (awning-tricycle, plus bicycle and truck on val only) are medium-sized, have few instances, and move in opposite directions on the two splits, so they are within per-class noise.

The improvement is real but much smaller than the one from 960 px input (+0.052 on test-dev at 15.0 GFLOPs, [part3-resolution.md](part3-resolution.md)). The P2 level takes its stride-4 detail from layer 2 of the backbone, which is only three layers deep (two strided convolutions and one C3k2 block, 64 channels at the n scale), plus upsampled P3 features. It adds spatial resolution but little processing of that detail. A larger input runs the whole backbone, deep layers included, at higher resolution, and also helps medium objects (+28% to +34%).

## Conclusion
Adopted as the Part IV improvement: +0.006 test-dev mAP50-95 (+4%), driven by small objects, for 62% more FLOPs, and well above the seed noise floor. Going from iteration 2 to iteration 3 also shows why the modification has to be controlled. The standard P2 layout looked harmful (−0.006), but only because it changed initialisation and head width along with the architecture. Per FLOP, input resolution is still the better lever on this dataset. The next step, a P2 level at 960 px, would need more than 8 GB of GPU memory at batch 8 and was not run.
