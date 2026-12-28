# C.2X | WASB development comparison

**No-go.** Keep native six-tile detection unchanged. The two WASB predictions on 74 targets recovered no additional 16 px hits. No threshold search, training, full-game tracker, or production change.

## Locked comparison

Base 641962a5f8b444652260e1b956fb1618af3fb117. The frozen C.2C sample and hash-checked C.2D native control use 74 exposed development targets from two 2026 games. No holdout scoring. Each target was verified against its original blind Studio pixel digest and source time. The 222 decoded Studio frames matched native 1920x1080 PTS at 30 or 60 Hz. Every target starts a step-three group, so input is t,t+1,t+2 and output is channel zero (33 or 67 ms lookahead). This is a sparse first-channel detector comparison. No intervening tracker history or claim about continuous official tracking. C.2W queue items lack verified labels and C.2U events belong to another clip.

[NTT model zoo](https://github.com/nttcom/WASB-SBDT/blob/923462cacdeb3353b84ddebdedb3f4b7a8553b0f/MODEL_ZOO.md), [evaluation instructions](https://github.com/nttcom/WASB-SBDT/blob/923462cacdeb3353b84ddebdedb3f4b7a8553b0f/GET_STARTED.md), [paper](https://proceedings.bmvc2023.org/310/). Authors supply the basketball checkpoint for evaluation. Limited to local research evaluation. No separate weight redistribution grant verified. Software MIT license alone does not establish that grant. Authors link the SAM basketball dataset. The official file predates both fixtures (Drive Last-Modified 2023-11-15). No known same-game overlap, no independent training manifest audit.

Official Drive ID 1nfECuSyJvPUmz3njZCdFERSQQbERt8FU, 6,102,633 bytes, matched served CRC32C WJfwYw==. Locally computed SHA256 8d1ba9870d0a6ab37b06ab82bed593c6c09133e713810bac475d0c000bb7e948 checked before weights-only strict load. No publisher SHA256 found. Local pinned HRNet and YAML, FP32, RGB linear affine 512x288, ImageNet normalization, sigmoid >0.5, connected components ranked by summed heatmap with weighted centroid mapped back by 3.75. Native baseline uses cached top ball per tile and highest score >=0.42. Confirmed absent only for negative denominator. Wrong location counts FP and FN.

| Radius px | Native TP/FP/FN | WASB TP/FP/FN | Wrong native/WASB | Gained/lost |
|---|---|---|---|---|
|8|22/7/38|0/2/60|6/2|0/22|
|16|27/2/33|1/1/59|1/1|0/26|
|32|27/2/33|2/0/58|1/0|0/25|

Primary recall 45.00% vs 1.67%, precision 93.10% vs 50.00%. Alarm rate 1/14 vs 0/14. Game A 11 vs 0 hits of 30, game B 16 vs 1 of 30. Visible 27 vs 1 of 53, partial 0 vs 0 of 7. Required >=33 hits, >=80% precision and <=1 absence alarm. Only the absence gate passed. These small, correlated samples cannot establish generalization or isolate the cause.

## Timing and reproduction

RTX 5060 Laptop, Torch 2.10.0+cu128, one sequential run, 37 batches of two triplets. Peak Torch allocated/reserved 523.30/742 MiB. Separate checkpoint download 12.41 s. CLI 26.91 s including startup, measured run 26.27 s including preparation and cached replay 7.097 s, setup 2.241 s, normalization and upload 0.241 s, first forward 14.369 s, remaining 36 forwards 1.623 s (22.55 ms/target), transfer and postprocessing 0.689 s, scoring 0.00031 s. No comparable fresh six-tile timing.

100x would require 0.263 s. Even zero-cost forward passes leave 10.277 s at unchanged serial costs, at most 2.56x from accelerating forward alone. This bound applies to this workload and cost split only. No measured speedup claim.

From repository root, with authorized local Studio and C.2C runs, place the pinned official checkout under runs/c2x/upstream/WASB-SBDT-<revision> and the official wasb_basketball_best.pth.tar under runs/c2x. Use PyAV, NumPy, OpenCV, PyYAML and CUDA Torch. Local predictions stay ignored, in development sample order.

    python -m unittest discover -s tests -p test_wasb_compare.py
    python -m evaluation.wasb_compare --runs <local-project-runs-directory>
