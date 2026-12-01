# Part III: input resolution (e50-n960-b8)

## Baseline
Reference `e50-n640-b8`: YOLO11n, 640 px, batch 8, 50 epochs. The pair runs at batch 8 because 960 px at batch 16 needs more than the 8 GB of GPU memory available. [part3-batch-size.md](part3-batch-size.md) shows that batch 8 vs 16 makes no measurable difference at 640 px.

## Experimental settings
Held fixed: COCO-pretrained YOLO11n, batch 8 (nominal 64), 50 epochs, SGD with lr0 0.01 decaying linearly to 1e-4, default augmentation, seed 0, deterministic kernels, same GPU. `val.py` evaluates each model at its training resolution (the checkpoint's `imgsz`) with max_det 500.

## Controlled modification
Changed `imgsz=640` to `imgsz=960`. The letterbox resize maps the long image side to 960 px instead of 640, so every object is 1.5 times larger in pixels at the network input. Across the training set, the share of objects smaller than 8 px drops from 33% to 17%, and the median object grows from 11 px to 17 px ([dataset statistics](../README.md#dataset)).

```bash
uv run scripts/train.py --config configs/grid_e50.yaml --name e50-n640-b8 batch=8
uv run scripts/train.py --config configs/grid_e50.yaml --name e50-n960-b8 batch=8 imgsz=960
```

## Evaluation

| Run | imgsz | Split | P | R | mAP50 | mAP50-95 | AP small | AP medium | AP large | GFLOPs | Train time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e50-n640-b8 | 640 | val | 0.444 | 0.327 | 0.317 | 0.180 | 0.091 | 0.275 | 0.448 | 6.6 | 0.83 h |
| e50-n960-b8 | 960 | val | 0.544 | 0.408 | 0.418 | 0.249 | 0.150 | 0.368 | 0.481 | 15.0 | 1.38 h |
| e50-n640-b8 | 640 | test-dev | 0.393 | 0.299 | 0.267 | 0.147 | 0.062 | 0.231 | 0.354 | | |
| e50-n960-b8 | 960 | test-dev | 0.457 | 0.367 | 0.345 | 0.199 | 0.103 | 0.296 | 0.435 | | |

Small-object recall (COCO AR_small, maxDets 500) rises from 0.227 to 0.323 on val and from 0.197 to 0.272 on test-dev.

AP by size for all Part III runs: [val](../results/figures/part3_sizeap_val.png), [test-dev](../results/figures/part3_sizeap_test.png).

Per-class change in test-dev mAP50-95: bicycle +102%, people +62%, motor +58%, pedestrian +50%, tricycle +68%, van +43%, truck +36%, awning-tricycle +35%, bus +24%, car +20%.

## Analysis
Resolution has the largest effect of any single change in this study: +0.069 mAP50-95 on val (+38%) and +0.052 on test-dev (+35%), with the same 2.6 M-parameter network. The gain falls where Part II found the bias. Small-object AP rises 65% on both splits, against +28% to +34% for medium objects. On val, large objects gain only 7%, since 640 px already resolved them well. The per-class gains follow object size. The smallest classes (bicycle, people, motor and pedestrian, with median sizes of 17 to 25 px in the original image) gain 50% to 102% on test-dev, while car and bus gain 20% to 24%.

This confirms the Part II diagnosis. The model did not fit small objects better on training images than on val, so the problem was missing information, not missing regularisation. At 960 px each object covers 2.25 times as many stride-8 cells, so the P3 features carry more of the object and less background. Training-set fit also improves (train-subset mAP50-95 from 0.221 to 0.310), and the train/val gap widens from 0.041 to 0.062. Once the input resolves the objects, variance starts to limit the model again, as it did for medium and large objects at 640 px.

The cost is 2.25 times the FLOPs (6.6 to 15.0 GFLOPs), 1.75 times the epoch time (57.3 s to 100.4 s) and 2.2 to 2.4 times the inference time in `val.py` (1.6 ms to 3.7-3.9 ms per image at batch 16, FP32). Part V reports batch-1 latency.

## Conclusion
Higher input resolution is the most effective change for VisDrone, and its gains match the small-object analysis. A 960 px nano model beats the 640 px small model (`e50-s640`, test-dev 0.180) with 31% fewer FLOPs. The next step for small objects is to add resolution inside the network instead of at the input, which costs fewer FLOPs than enlarging the whole image (Part IV, iteration 2).
