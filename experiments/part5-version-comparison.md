# Part V: YOLOv8n vs YOLO11n vs YOLO26n

## Baseline
`e50-n640` (YOLO11n), the Part III reference: 640 px, batch 16, 50 epochs ([`configs/grid_e50.yaml`](../configs/grid_e50.yaml)).

## Experimental settings
All three models use the same recipe: COCO-pretrained nano weights from Ultralytics 8.4.220, 640 px, batch 16 (nominal 64), 50 epochs, SGD with lr0 0.01 decaying linearly to 1e-4 after 3 warm-up epochs, default augmentation with mosaic off for the last 10 epochs, seed 0, deterministic kernels, same GPU. Evaluation is the same as everywhere else: `best.pt`, max_det 500, val and test-dev. All three load their full COCO checkpoint, including Ultralytics' class-name remapping for 4 of the 10 classes. The logs report "Transferred 355/355" for YOLOv8n, 499/499 for YOLO11n and 708/708 for YOLO26n.

The recipe is fixed on purpose and is not each model's best recipe. YOLO26 in particular is an NMS-free, end-to-end design (one-to-one head, no DFL), and Ultralytics' `optimizer=auto` would train it with MuSGD. It may be at a disadvantage under this fixed SGD protocol.

[`scripts/benchmark_speed.py`](../scripts/benchmark_speed.py) measures latency for all models in one run: batch 1, FP16 (the inference module's parameters are `torch.float16`), conf 0.25, 300 val images after 30 warm-up images, PyTorch eager on the RTX 4060 Laptop GPU. "Inference" is the network forward pass only. "End-to-end" adds image loading, letterboxing and NMS.

## Controlled modification
Changed `model=yolo11n.pt` to `model=yolov8n.pt` and to `model=yolo26n.pt`.

```bash
uv run scripts/train.py --config configs/grid_e50.yaml --name e50-v8n640 model=yolov8n.pt
uv run scripts/train.py --config configs/grid_e50.yaml --name e50-26n640 model=yolo26n.pt
uv run scripts/benchmark_speed.py --half --out results/speed/speed_fp16_b1.json --weights \
    runs/e50-n640/weights/best.pt runs/e50-v8n640/weights/best.pt runs/e50-26n640/weights/best.pt
```

## Evaluation

| Model | Params (M) | GFLOPs | val mAP50 | val mAP50-95 | test-dev P | test-dev R | test-dev mAP50 | test-dev mAP50-95 | test-dev AP small | Train time (50 ep) | Inference ms (b1, FP16) | End-to-end ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLOv8n | 3.14 | 8.8 | 0.321 | 0.179 | 0.385 | 0.288 | 0.257 | 0.143 | 0.060 | 0.64 h | 5.1 | 10.5 |
| YOLO11n | 2.61 | 6.6 | 0.320 | 0.181 | 0.393 | 0.293 | 0.265 | 0.147 | 0.060 | 0.65 h | 6.2 | 11.5 |
| YOLO26n | 2.54 | 6.1 | 0.315 | 0.175 | 0.373 | 0.304 | 0.269 | 0.148 | 0.065 | 0.92 h | 7.3 | 12.5 |

Parameters and GFLOPs are for the fine-tuned 10-class models as evaluated. Ultralytics keeps COCO's wider classification branch when fine-tuning, so the counts are slightly above the published 80-class figures for the same architectures. The same architecture measured twice (`baseline` and `e50-n640`) gave 6.05 and 6.21 ms inference, and a separate FP16/FP32 check gave 5.96 ms, so latency differences under about 0.3 ms are not meaningful.

Confusion at conf ≥ 0.25 and IoU ≥ 0.5 on test-dev, given as the fraction of each true class detected with the correct label / missed entirely:

| Class | YOLOv8n | YOLO11n | YOLO26n |
|---|---|---|---|
| pedestrian | 0.20 / 0.80 | 0.20 / 0.79 | 0.21 / 0.79 |
| people | 0.07 / 0.87 | 0.07 / 0.88 | 0.07 / 0.88 |
| bicycle | 0.05 / 0.78 | 0.04 / 0.77 | 0.04 / 0.79 |
| car | 0.63 / 0.33 | 0.64 / 0.33 | 0.64 / 0.33 |
| van | 0.23 / 0.35 | 0.23 / 0.36 | 0.23 / 0.36 |
| truck | 0.29 / 0.52 | 0.31 / 0.51 | 0.28 / 0.53 |
| tricycle | 0.13 / 0.66 | 0.13 / 0.67 | 0.12 / 0.69 |
| awning-tricycle | 0.08 / 0.68 | 0.09 / 0.69 | 0.08 / 0.68 |
| bus | 0.42 / 0.46 | 0.45 / 0.44 | 0.42 / 0.47 |
| motor | 0.20 / 0.76 | 0.20 / 0.77 | 0.21 / 0.75 |

The largest confusions are the same for all three models: vans labelled as cars (0.38 to 0.39 of vans), bicycles as motors (0.14 to 0.15) and awning-tricycles as cars (0.11 to 0.13). Confusion matrices: [YOLOv8n](../results/figures/e50-v8n640_confusion_test.png), [YOLO11n](../results/figures/e50-n640_confusion_test.png), [YOLO26n](../results/figures/e50-26n640_confusion_test.png).

## Analysis
- **Accuracy is nearly the same across three generations.** YOLO11n leads YOLOv8n by 0.002 (val) and 0.004 (test-dev) mAP50-95, with 17% fewer parameters and 25% fewer FLOPs. YOLO26n is 0.006 below YOLO11n on val but 0.001 above on test-dev. A difference whose sign changes between splits is not a ranking. YOLO26n has the highest test-dev recall (0.304) and small-object AP (0.065), but the lowest precision. All of these gaps are far smaller than the Part III effects of input resolution (+0.052) and model size (+0.033).
- **All three make the same errors.** Per-class detection and miss rates agree to within a few points, and the confusions match. The data (object size, look-alike classes) and the 640 px input set the errors, not the architecture generation.
- **Training cost.** YOLOv8n and YOLO11n train at the same speed (46 to 47 s per epoch). YOLO26n is 43% slower (66.9 s per epoch), which fits its training-time dual assignment (one-to-many and one-to-one heads). Its loss values cannot be compared with the others, because its loss terms differ: it has no DFL term and uses an L1 box term instead.
- **Latency does not follow FLOPs at batch 1.** Of the three nano models, YOLOv8n has the most FLOPs but the lowest latency (5.1 ms). YOLO11s (21.7 GFLOPs, Part III) runs in 6.4 ms, only slightly slower than YOLO11n (6.2 ms) at 3.3 times the FLOPs. On this GPU, the number of sequential layers and kernel launches limits single-image inference for networks this small, not arithmetic. YOLO26n's NMS-free design gives no end-to-end advantage here, since NMS at conf 0.25 takes about 1 ms for every model. FP16 did not help at this scale either: the same YOLO11n ran in 5.3 ms in FP32 vs 6.0 ms in FP16 in the check run.

![Accuracy vs latency](../results/figures/part5_tradeoff.png)

More figures: [validation curves](../results/figures/part5_curves.png), [AP by object size (test-dev)](../results/figures/part5_sizeap_test.png), [per-class mAP50-95 (test-dev)](../results/figures/part5_perclass_test.png).

## Conclusion
Under one fixed recipe, YOLO11n, YOLOv8n and YOLO26n are within 0.006 mAP50-95 of each other on VisDrone and make the same errors. YOLO11n gives the best accuracy per parameter, YOLOv8n the lowest latency, and YOLO26n trains 43% slower with no consistent accuracy gain. On this dataset, input resolution and model width matter far more than the YOLO generation.
