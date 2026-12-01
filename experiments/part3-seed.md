# Part III: run-to-run noise (e50-n640-seed1)

## Baseline
Reference `e50-n640`: YOLO11n, 640 px, batch 16, 50 epochs, seed 0.

## Experimental settings
Everything matches the reference, including `deterministic=True`. With the same seed, a rerun reproduces training exactly: the iteration 1 run matches the baseline's training losses through epoch 90, where its configuration starts to differ. The one exception is a per-epoch validation affected by Ultralytics' NMS time limit (see [part4-iter1-close-mosaic.md](part4-iter1-close-mosaic.md)). This experiment measures how large a difference has to be before it counts as an effect.

## Controlled modification
Changed `seed=0` to `seed=1`. The seed sets the initial values of the re-initialised head rows, the data order and every augmentation draw.

```bash
uv run scripts/train.py --config configs/grid_e50.yaml --name e50-n640-seed1 seed=1
```

## Evaluation

| Run | Seed | Split | P | R | mAP50 | mAP50-95 | AP small | AP medium | AP large | Train time |
|---|---|---|---|---|---|---|---|---|---|---|
| e50-n640 | 0 | val | 0.451 | 0.331 | 0.320 | 0.181 | 0.092 | 0.277 | 0.441 | 0.65 h |
| e50-n640-seed1 | 1 | val | 0.436 | 0.334 | 0.320 | 0.181 | 0.092 | 0.278 | 0.441 | 0.66 h |
| e50-n640 | 0 | test-dev | 0.393 | 0.293 | 0.265 | 0.147 | 0.060 | 0.229 | 0.348 | |
| e50-n640-seed1 | 1 | test-dev | 0.386 | 0.297 | 0.265 | 0.147 | 0.061 | 0.228 | 0.375 | |

Differences (seed 1 minus seed 0), to four decimals:

| Split | P | R | mAP50 | mAP50-95 | AP small | AP medium | AP large | Largest per-class mAP50-95 change |
|---|---|---|---|---|---|---|---|---|
| val | −0.0143 | +0.0030 | +0.0000 | −0.0002 | −0.0001 | +0.0015 | +0.0001 | ±0.005 (truck, bus) |
| test-dev | −0.0065 | +0.0032 | +0.0002 | −0.0005 | +0.0011 | −0.0014 | +0.0271 | −0.006 (awning-tricycle) |

Train-subset vs val mAP50-95 at the final epoch is 0.231 vs 0.181 for seed 1 and 0.228 vs 0.181 for seed 0.

## Analysis
The aggregate metrics barely move. mAP50 and mAP50-95 change by less than 0.001 on both splits, so the large Part III effects (+0.033 for model size, +0.052 for resolution) are 65 to 100 times the seed-to-seed difference. The smaller effects need more care:

- Training length (+0.005 test-dev) is about ten times the seed difference, so it is small but real.
- Batch size (−0.0003 test-dev, −0.0014 val) and Part IV iteration 1 (+0.0006 val, −0.0003 test-dev) are the same size as the seed difference, so they have no effect.
- Precision moves by up to 0.014 between seeds. Ultralytics reports P and R at the single confidence threshold that maximises F1, and small shifts in that threshold trade P against R. mAP integrates over thresholds, so it is the reliable metric for comparisons.
- Test-dev AP large moves by 0.027. Test-dev has only 2,409 large objects (3% of instances), so this bin is noisy, and AP-large differences below about 0.03 are not effects.
- Individual classes move by up to 0.006 mAP50-95, so per-class changes of that size in other experiments are noise.

Two seeds give one sample of the run-to-run difference, not a standard deviation. The conclusions above rely only on differences an order of magnitude larger, or on differences that agree across val and test-dev.

## Conclusion
mAP50-95 reproduces to well under 0.001 between seeds in this setup. Differences of a few thousandths in mAP50-95, a few hundredths in AP large, or a few hundredths in precision are not interpreted.
