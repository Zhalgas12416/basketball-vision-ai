# C2AS | Incomplete external player diagnostic — S1 only

**Measured on one indoor 3×3 clip.** No pooling or substitution. The publisher returned HTTP 200 quota HTML instead of MP4s for S2 and S3. After that failure and before any predictions, the approved scope narrowed to verified S1 only. The [C2AR](c2ar-trackid.md) three-clip registry remains unchanged. Only the isolated scoring namespace contains the S1 subset.

| Indoor clip | Annotated frames | Player boxes | Planned frames | Scored | TP | FP | FN | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| basket_S1T1_pre | 168 | 1,008 | 100 | 100 | 529 | 250 | 71 | 529/600 (88.17%) | 529/779 (67.91%) |
| basket_S2T1_pre | 30 | 180 | 30 | unavailable | — | — | — | — | — |
| basket_S3T1_pre | 62 | 372 | 62 | unavailable | — | — | — | — | — |

The 250 unmatched person detections are false positives against the six active-player references. They may include real people outside the six. Their roles were not labeled here. No visibility inference, ID tracking, ball measurement, independent-game or 5×5 generalization claim. The sampled frames are temporally correlated.

## Source and measurement

Credit [TrackID3x3 authors](https://arxiv.org/html/2503.18282v2) and [OpenStarlab](https://github.com/open-starlab/TrackID3x3/tree/ea0e641ee248b54369ac248c907fe8eecd579c41), original dataset [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) unless otherwise specified. No exception found for these original indoor files. No media or labels redistributed. All MOT bytes matched the C2AR Git blob pins. Following the [author drawing code](https://github.com/open-starlab/TrackID3x3/blob/ea0e641ee248b54369ac248c907fe8eecd579c41/script/Indoor/draw_GT_data.ipynb), map matching stems, subtract one from frames, and use direct pixel xywh. All rows have identical four -1 suffixes, unused by that reader. Every frame contains unique IDs 1–6 and valid boxes. Completeness refers only to these six players.

[Original S1](https://drive.google.com/file/d/1ONVOjVBPmNdpQWQ_9WJCNYte__4NJ5Ol/view) SHA256 8af3f89ccd3549f885f24223d6265044965c7a5f5a4d16b773d7b0ae8a85eaad. Verified 168 native 1280×720 decoded frames 0–167, PTS 0–133600 step 800, time base 1/15984. Selection sealed before detection with C2AR evenly spaced ranks, PTS and RGB hashes. One CPU OpenCV Zoo YOLOX-S model, native full view using existing adapter preprocessing, person threshold 0.50, NMS 0.50, no height gate. One-to-one IoU ≥0.50. Detector including model setup took 15.639 s. Measured run through scoring took 16.667 s excluding acquisition and initial sealing. Predictions were persisted before scoring. Rechecking cached rows after switching isolated scorer initialization from run_module to run_path to eliminate a duplicate-import warning returned identical counts. No second inference.

Local selection SHA256 97d0445cb6b0ec293c99a568c93cd924ad83d7ce27d315b15d93934505952788. Prediction SHA256 f4081efadad75041bb222a61f4b1a1729926b3d2642b70a0aa45ba26c67a0a1e. Commands used from the isolated worktree with the approved local assets in ignored runs/c2as and the sibling original weight path:

    python -m evaluation.c2as
    python -m evaluation.c2as --sealed-sha 97d0445cb6b0ec293c99a568c93cd924ad83d7ce27d315b15d93934505952788
    python -m pytest -q tests/test_c2ar.py tests/test_c2as.py

The completed run refuses overwrite. S2/S3 video alignment and metrics remain unverified.
