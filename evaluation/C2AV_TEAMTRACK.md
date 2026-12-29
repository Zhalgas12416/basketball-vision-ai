# C2AV — independent TeamTrack 5v5 diagnostic (failed transfer)

Source: [TeamTrack paper](https://arxiv.org/html/2404.13868v1), [author-published Kaggle release v6](https://www.kaggle.com/datasets/atomscott/teamtrack), MIT listing. One metadata-selected test clip Q4_side_480-510, public outdoor side view; 3840×2160, 900 frames. 100 equally spaced indices frozen before inference. Exact source pins in evaluation/c2av.py; separate role CSV identifies five players per team and one ball, matched to all 9,900 MOT rows within integer-export truncation. Fractional role CSV boxes used for scoring. Interpolated labels are not independent manual annotations per frame. Court calibration is four manually read painted boundary corners from unannotated first frame, with nominal 28×15 m dimensions, not a surveyed or camera-motion-corrected calibration. No model tuning or training; one forward per frame, two NMS decodes.

| Policy | TP | FP | FN | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Frozen full-frame .50 | 436 | 139 | 564 | 43.6% | 75.83% |
| Nominal court gate | 426 | 120 | 574 | 42.6% | 78.02% |
| C2AU-style .25 recovery | 575 | 225 | 425 | 57.5% | 71.88% |

Target 90% recall and 90% precision failed; no adoption. The gate removed 10 matched players and 19 false positives. All 10 removed matches also had GT footpoints outside the nominal gate. Low-confidence recovery added 149 matches and 105 FPs; no gated incumbent match lost. Ungated .25 cache: 585 TP / 264 FP / 415 FN (58.5% R,68.9% P). Remaining 425 misses: 54 have any low proposal IoU>=.5, 180 best IoU .25–.50, 191 best IoU<.25. This is a descriptive overlap audit, not a simultaneously recoverable matching ceiling.

Full-frame resize yielded ball box maximum dimension 3.83–7.00 px, median 4.67 px. Frozen COCO sports-ball threshold .35 detected zero of 100 annotated balls; annotation visibility unknown. These results support testing resolution as a hypothesis, not proving it is sole cause. One outdoor viewpoint cannot establish generalization. Next diagnostic: fixed higher-resolution overlapping court-view tiles on this now-exposed clip, then a separate untouched camera/sequence before promotion. No private footage or weights exported.

Source freeze dc52716; pre-inference 53 tests passed. CPU inference 14.79s, entire run 28.37s, one run. Cache SHA e51ec8bfe4c079f0f2b97e2d72107eb88d54922752b39302bbb07c6b32ae9579; report SHA c592e5ac2ae2b35fcc8e30c3d478236357881e6b3571d62e6db586a8b6b5dc22; prereg SHA 4a37853dcfbe3d544f54d9ddc25a4a1d8df66730a78f0a8499ef3281b9c5fd2b. Only source and aggregate findings committed.
