# Part III: model capacity (e50-s640)

## Baseline
Reference `e50-n640`: YOLO11n (2.61 M parameters, 6.6 GFLOPs), 640 px, batch 16, 50 epochs.

## Experimental settings
Held fixed: 640 px, batch 16 (nominal 64), 50 epochs, SGD with lr0 0.01 decaying linearly to 1e-4, default augmentation, seed 0, deterministic kernels, same GPU. Both sizes use the same hyperparameters rather than Ultralytics' size-specific recipes, and both start from COCO-pretrained weights.

## Controlled modification
Changed `model=yolo11n.pt` to `model=yolo11s.pt`, the same architecture at twice the channel width (9.43 M parameters, 21.7 GFLOPs).

```bash
uv run scripts/train.py --config configs/grid_e50.yaml --name e50-s640 model=yolo11s.pt
```

## Evaluation

| Run | Model | Split | P | R | mAP50 | mAP50-95 | AP small | AP medium | AP large | Params | Train time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e50-n640 | YOLO11n | val | 0.451 | 0.331 | 0.320 | 0.181 | 0.092 | 0.277 | 0.441 | 2.61 M | 0.65 h |
| e50-s640 | YOLO11s | val | 0.520 | 0.380 | 0.384 | 0.223 | 0.129 | 0.337 | 0.464 | 9.43 M | 1.02 h |
| e50-n640 | YOLO11n | test-dev | 0.393 | 0.293 | 0.265 | 0.147 | 0.060 | 0.229 | 0.348 | | |
| e50-s640 | YOLO11s | test-dev | 0.441 | 0.345 | 0.315 | 0.180 | 0.085 | 0.273 | 0.426 | | |

Train-subset vs val mAP50-95 at the final epoch is 0.228 vs 0.181 (gap 0.047) for YOLO11n and 0.325 vs 0.223 (gap 0.101) for YOLO11s.

## Analysis
3.6 times the parameters raise mAP50-95 by 0.042 on val and 0.033 on test-dev (+23% on both). Every class and size bin improves. Small-object AP improves most in relative terms (+40% val, +42% test-dev), because wider layers keep more fine detail at the same stride. The absolute small-object gain on test-dev (+0.025) is about 60% of what 960 px input gave the nano model (+0.041).

The larger model also overfits more, as Part II predicted for medium and large objects. YOLO11s reaches 0.325 mAP50-95 on training images, and its train/val gap is 0.101, more than twice the nano model's 0.047 after the same 50 epochs. Its validation curve flattens from about epoch 40, and its best checkpoint is epoch 42 of 50, while the nano runs peak at the final epoch. With about 6.5k images drawn from a limited set of video sequences, the larger network starts to memorise within 50 epochs. Training it longer would need stronger regularisation (more augmentation or weight decay), which this comparison keeps fixed on purpose.

Cost: 3.3 times the FLOPs, 1.57 times the epoch time (46.9 s to 73.6 s), and about 2.1 times the inference time in `val.py` (1.5 ms to 3.2-3.3 ms per image at batch 16, FP32).

## Conclusion
Model capacity helps, but per FLOP it is less effective than input resolution on this dataset. The 960 px nano model (15.0 GFLOPs, test-dev 0.199) beats the 640 px small model (21.7 GFLOPs, test-dev 0.180). Capacity also increases variance, which the nano model barely shows at 50 epochs.
