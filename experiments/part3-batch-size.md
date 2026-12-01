# Part III: batch size (e50-n640-b8)

## Baseline
Reference `e50-n640`: YOLO11n, 640 px, batch 16, 50 epochs.

## Experimental settings
Everything else matches the reference (see [part3-epochs.md](part3-epochs.md)). Ultralytics accumulates gradients up to a nominal batch of 64, so each optimiser step averages 64 images: 4 accumulation steps at batch 16, 8 at batch 8. Weight decay scales the same way. Two things change: BatchNorm computes its statistics over 8 images instead of 16, and each optimiser step takes twice as many forward and backward passes.

This run exists because 960 px training does not fit in 8 GB of GPU memory at batch 16 (a timing run reserved 14.6 GB). The resolution experiment therefore runs at batch 8, and this run measures what batch 8 does on its own.

## Controlled modification
Changed `batch=16` to `batch=8`.

```bash
uv run scripts/train.py --config configs/grid_e50.yaml --name e50-n640-b8 batch=8
```

## Evaluation

| Run | Batch | Split | P | R | mAP50 | mAP50-95 | AP small | AP medium | AP large | Train time |
|---|---|---|---|---|---|---|---|---|---|---|
| e50-n640 | 16 | val | 0.451 | 0.331 | 0.320 | 0.181 | 0.092 | 0.277 | 0.441 | 0.65 h |
| e50-n640-b8 | 8 | val | 0.444 | 0.327 | 0.317 | 0.180 | 0.091 | 0.275 | 0.448 | 0.83 h |
| e50-n640 | 16 | test-dev | 0.393 | 0.293 | 0.265 | 0.147 | 0.060 | 0.229 | 0.348 | |
| e50-n640-b8 | 8 | test-dev | 0.393 | 0.299 | 0.267 | 0.147 | 0.062 | 0.231 | 0.354 | |

## Analysis
mAP50-95 changes by −0.0014 on val and −0.0003 on test-dev, and the other metrics move up and down by similar amounts. That matches the seed-to-seed difference ([part3-seed.md](part3-seed.md): −0.0002 val, −0.0005 test-dev), so batch size has no measurable effect. With gradients accumulated to a nominal batch of 64, halving the mini-batch leaves the optimisation the same. BatchNorm statistics over 8 images, each with dozens of objects, are still stable.

Batch 8 is slower, with a median epoch of 57.3 s against 46.9 s, because smaller batches use the GPU less fully. Epochs 36 to 44 took about 70 s each for reasons outside the training process, which adds about 2 minutes to the 0.83 h total.

## Conclusion
Batch size (8 vs 16) changes speed but not accuracy. The resolution comparison at batch 8 (`e50-n960-b8` vs `e50-n640-b8`) can therefore be read like a batch-16 comparison.
