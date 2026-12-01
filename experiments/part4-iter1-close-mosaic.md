# Part IV, iteration 1: overfitting control (e100-n640-nocm)

## Baseline
`baseline`: YOLO11n, 640 px, batch 16, 100 epochs, [`configs/baseline.yaml`](../configs/baseline.yaml). Val mAP50-95 0.188, test-dev 0.152.

## Evidence from Part II and hypothesis
- Ultralytics switches mosaic off for the last 10 epochs by default (`close_mosaic=10`). Over those epochs the baseline's training box and cls losses drop by 5.5% and 7.7%, while the val cls loss rises slightly (1.030 to 1.032) and val mAP50-95 slips from 0.189 (epoch 88) to 0.187.
- The clean train-subset vs val gap in mAP50-95 grows from 0.066 to 0.071 over epochs 81 to 100, while val stays flat (0.185 to 0.187).
- The gap sits in medium and large objects, where train-subset AP exceeds val by 0.078 and 0.123. Small objects show no gap.

Mosaic is a strong regulariser. Each training sample combines four images at random offsets, so the network rarely sees the same full frame twice. Switching it off at the end of training, when the learning rate is lowest, lets the model fit the exact appearance of the training frames. Many frames in this dataset come from the same video sequences, so that fit does not transfer to held-out frames.

Hypothesis: keeping mosaic on until the end (`close_mosaic=0`) prevents the late widening of the gap and leaves validation accuracy the same or slightly better. Ultralytics disables mosaic so that the final epochs match the test-time image distribution. On VisDrone that benefit may be smaller than the cost, since the baseline gains nothing on validation from it.

## Experimental settings
Identical to the baseline: COCO-pretrained YOLO11n, 640 px, batch 16, 100 epochs, SGD with lr0 0.01 decaying linearly to 1e-4, seed 0, deterministic kernels, same hardware. Evaluation follows the README (max_det 500, `best.pt`, val and test-dev).

## Controlled modification
One change: `close_mosaic=10` to `close_mosaic=0`.

```bash
uv run scripts/train.py --config configs/baseline.yaml --name e100-n640-nocm close_mosaic=0
uv run scripts/val.py --weights runs/e100-n640-nocm/weights/best.pt --split val --coco
uv run scripts/val.py --weights runs/e100-n640-nocm/weights/best.pt --split test --coco
uv run scripts/checkpoint_gap.py --run e100-n640-nocm
```

## Evaluation

| Run | close_mosaic | Split | P | R | mAP50 | mAP50-95 | AP small | AP medium | AP large | Best epoch | Train time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 10 | val | 0.447 | 0.346 | 0.331 | 0.188 | 0.101 | 0.285 | 0.471 | 88 | 1.30 h |
| e100-n640-nocm | 0 | val | 0.466 | 0.341 | 0.332 | 0.189 | 0.102 | 0.286 | 0.463 | 100 | 1.34 h |
| baseline | 10 | test-dev | 0.398 | 0.301 | 0.274 | 0.152 | 0.066 | 0.236 | 0.346 | | |
| e100-n640-nocm | 0 | test-dev | 0.395 | 0.306 | 0.273 | 0.152 | 0.066 | 0.236 | 0.355 | | |

mAP50-95 to four decimals: val 0.1879 to 0.1885 (+0.0006), test-dev 0.1525 to 0.1522 (−0.0003).

Clean train-subset vs val mAP50-95 (`checkpoint_gap.py`, same checkpoints, no augmentation):

| Epoch | 81 | 91 | 100 |
|---|---|---|---|
| baseline: train subset / val / gap | 0.251 / 0.185 / 0.066 | 0.253 / 0.187 / 0.066 | 0.258 / 0.187 / 0.071 |
| close_mosaic=0: train subset / val / gap | 0.251 / 0.185 / 0.066 | 0.256 / 0.188 / 0.068 | 0.259 / 0.189 / 0.070 |

![Last 30 epochs, baseline vs close_mosaic=0](../results/figures/part4_iter1_curves.png)

The y-axes are zoomed. The val mAP50-95 panel spans 0.183 to 0.190.

## Analysis
Both runs use the same seed and deterministic kernels, and their logged training losses are identical through epoch 90. Their validation metrics also match through epoch 90 except at epoch 9. There, one validation batch in the baseline hit Ultralytics' NMS time limit (a 3.6 s wall-clock cutoff that truncates detections), and the logged val mAP50-95 came out 0.001 lower. Validation does not feed back into training, and epoch 10 matches again. The runs diverge only when the baseline switches mosaic off, so the modification causes every difference below.

- **The training-loss drop comes from augmentation.** With mosaic kept on, the training box and cls losses continue their slow decline, ending at 1.439 and 0.932 at epoch 100 against 1.383 and 0.887 in the baseline. The baseline's sharp drop at epoch 91 came from the easier non-mosaic images, not from learning.
- **The validation dip disappears.** The baseline's per-epoch val mAP50-95 falls from 0.188 to 0.187 after epoch 90 while its val cls loss rises. With mosaic kept on, val mAP50-95 keeps rising slowly to 0.189 at epoch 100 and the val cls loss keeps falling (1.0287 vs 1.0324).
- **The held-out result does not change.** The baseline's `best.pt` is from epoch 88, before the dip, so checkpoint selection on val had already avoided it. On the selected checkpoints, val (+0.0006) and test-dev (−0.0003) are unchanged and within the seed-to-seed difference of the reference setup ([part3-seed.md](part3-seed.md): −0.0002 val, −0.0005 test-dev).
- **The generalisation gap does not change.** With mosaic kept on, training-subset AP still rises in the final epochs, and the gap at epoch 100 is 0.070 vs 0.071. The data do not support the hypothesis that the mosaic-off phase drives the late overfitting. It only adds a small dip on top. The gap keeps widening under mosaic, so the cause is continued low-learning-rate fitting of a small, redundant training set, not the augmentation switch.

## Conclusion
Not adopted. `close_mosaic=0` removes the val dip after epoch 90 but leaves held-out accuracy and the train/val gap unchanged. The variance component found in Part II is real but small at 640 px, and best-checkpoint selection already controls it. Small-object bias remains the main error, since training-set AP equals val AP for small objects. Iteration 2 targets that bias by adding resolution inside the network.
