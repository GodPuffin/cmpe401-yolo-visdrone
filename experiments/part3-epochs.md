# Part III: training length (baseline vs e50-n640)

## Baseline
Reference `e50-n640`: YOLO11n, 640 px, batch 16, 50 epochs ([`configs/grid_e50.yaml`](../configs/grid_e50.yaml)).

## Experimental settings
Held fixed: COCO-pretrained YOLO11n, 640 px, batch 16 (nominal 64), SGD with lr0 0.01 decaying linearly to 1e-4, 3 warm-up epochs, mosaic off for the last 10 epochs, default augmentation, seed 0, deterministic kernels, RTX 4060 Laptop GPU. Evaluation uses `best.pt` with max_det 500 on val and test-dev.

## Controlled modification
Changed `epochs=50` to `epochs=100`. The 100-epoch run is the Part I baseline ([`configs/baseline.yaml`](../configs/baseline.yaml)), which differs from `grid_e50.yaml` only in `epochs`. The learning-rate schedule and the mosaic-off phase scale with run length, as they would in practice. The comparison is the same recipe trained twice as long, not 50 more epochs at the final learning rate.

```bash
uv run scripts/train.py --config configs/grid_e50.yaml --name e50-n640
uv run scripts/train.py --config configs/baseline.yaml --name baseline
```

## Evaluation

| Run | Epochs | Split | P | R | mAP50 | mAP50-95 | AP small | AP medium | AP large | Train time |
|---|---|---|---|---|---|---|---|---|---|---|
| e50-n640 | 50 | val | 0.451 | 0.331 | 0.320 | 0.181 | 0.092 | 0.277 | 0.441 | 0.65 h |
| baseline | 100 | val | 0.447 | 0.346 | 0.331 | 0.188 | 0.101 | 0.285 | 0.471 | 1.30 h |
| e50-n640 | 50 | test-dev | 0.393 | 0.293 | 0.265 | 0.147 | 0.060 | 0.229 | 0.348 | |
| baseline | 100 | test-dev | 0.398 | 0.301 | 0.274 | 0.152 | 0.066 | 0.236 | 0.346 | |

Train-subset vs val mAP50-95 at the final epoch (`checkpoint_gap.py`) is 0.228 vs 0.181 (gap 0.047) at 50 epochs and 0.258 vs 0.187 (gap 0.071) at 100 epochs.

Curves for the 50-epoch run: [losses](../results/figures/e50-n640_losses.png), [metrics](../results/figures/e50-n640_metrics.png). For the 100-epoch run: [losses](../results/figures/baseline_losses.png), [metrics](../results/figures/baseline_metrics.png).

## Analysis
Doubling the training length raises mAP50-95 by 0.007 on val and 0.005 on test-dev (+3.6% relative) for twice the GPU time. Most of the gain is recall (+0.015 val, +0.008 test-dev) and small and medium AP. Over the same extra 50 epochs, AP on the training subset rises by 0.030, more than five times the test-dev gain, and the train/val gap grows from 0.047 to 0.071. Most of the extra optimisation goes into fitting the training images. The Part II curves show the same thing: val mAP reached 90% of its peak by epoch 41 of the 100-epoch run.

## Conclusion
50 epochs reach about 96% of the 100-epoch accuracy at half the cost, so the rest of the grid uses 50 epochs. The grid compares configurations against each other, and the GPU time saved goes to resolution and capacity experiments. For a final model, the extra 0.005 to 0.007 is real but small.
