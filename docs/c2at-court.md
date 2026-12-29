# C2AT | One cached Indoor S1 court test

**Pass on S1 only.** The fixed gate retained all 529 original detection–reference pairs. Precision exceeded 80% and zero original matches were lost (limit two). No additional players recovered. No adoption or 5×5 claim.

|100 frames, 600 active-player references|Detections|TP|FP|FN|Precision|Recall|
|---|---:|---:|---:|---:|---:|---:|
|Frozen S1|779|529|250|71|67.91%|88.17%|
|Court + 0.50 m|547|529|18|71|96.71%|88.17%|

Removed 232/250 unmatched detections (92.8%), precision +28.80 percentage points. Zero gains, losses, reassignments, invalid mappings or previously matched boxes removed. Unmatched people may be real bystanders. Reused [C2AS](c2as-trackid.md) selection, predictions and S1 MOT with exact pins. Same one-to-one IoU ≥0.50 matching in the original order. No detector call. One run: 2.88 ms gate including list construction, 79.47 ms in main including cache verification and scoring, 325.73 ms CLI including process startup.

[TrackID3x3 authors](https://arxiv.org/html/2503.18282v2), [OpenStarlab Indoor mapping](https://github.com/open-starlab/TrackID3x3/blob/ea0e641ee248b54369ac248c907fe8eecd579c41/script/Indoor/rule-based_heuristic_methods.ipynb), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The publisher uses one fixed Indoor map across clips. Original Indoor.ndjson (16,176 bytes, Git blob 6569076e078f5459814de51bea3d33fa2d94fc55) supplies 1280×720 points. Keys 1,6,12,9 map to (0,0),(0,1505),(950,1505),(950,0) cm. Fit with findHomography and convert to metres. The convexity, rank, horizon and four-corner residual checks verify the transform implementation, not independent calibration accuracy.

Project box bottom center. Keep points in the closed 9.50 × 15.05 m rectangle or within 0.50 m Euclidean distance of it, including rounded corners. Keep invalid projections unfiltered. No label fitting, alternate margins or role cues. S1 is exposed, temporally correlated and camera-specific. Boundary players under other conditions remain a risk.

Place only the pinned calibration in ignored runs/c2at/Indoor.ndjson alongside the existing sibling C2AS worktree. Commands used:

    python -m pytest -q tests/test_c2at.py tests/test_c2as.py tests/test_c2ar.py
    python -m evaluation.c2at
