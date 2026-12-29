# C2BO: disjoint temporal-frame transfer of static occupancy

**Frozen intermediate gate passed on new frames of the same camera.** C2BN identified repeated static far-sideline boxes in the original 25 sampled frames. Freeze 24 midpoint indices between original samples before inference, no overlap with original evaluated frames. Same existing pinned C2AY source video and GT, same specialist ONNX, six native tiles, exact original tile preprocessor, score thresholds and seam/NMS, CPU. Store prediction hashes/PTS/pixels before scoring. C2BL court polygon and C2BN occupancy rule unchanged. Only original 25 court-kept observation rows used as occupancy context, never adapt to target frames. Same camera, same 30-second game and source already exposed; **temporal transfer, not independent game validation**.

| Policy | TP | FP | FN | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Specialist baseline | 212 | 233 | 28 | 88.33% | 47.64% |
| Fixed court gate | 212 | 206 | 28 | 88.33% | 50.72% |
| Court + static occupancy | 212 | 84 | 28 | 88.33% | 71.62% |

122/206 (59.22%) unmatched boxes removed versus court, zero original matched pairs lost; combined 149/233 (63.95%) fewer false boxes vs ungated, +23.98pp precision, unchanged recall. Prespecified >=30% reduction, >=60% precision, <=2 original matches lost gate passed. Close replication of original C2BN (59.07% reduction, 71.61% precision). The absolute 90% recall/precision product target still fails. This is a camera-calibrated, offline/noncausal role rejection tool; new-camera, live causality and role/generalization evidence required before promotion. No training, threshold changes, or GPU. 10 focused tests, 144 CPU forwards in 112.47s. Prereg SHA eb7ce5e6e61d874f08383f1b971ff983c2bb9df813fb63d1fc2d068d4ff03d92; sealed predictions a6797a81ecea29fe98b6c3add90720023388e8851edfed103f03a5fae02777a5. Raw source media, annotations, detector weights, outputs stay local.