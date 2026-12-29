# C2AX — paired basketball-specific role detector

Frozen 25 equally-spaced members of C2AW's exposed 100-frame cohort, same four 1280px views and seam/NMS controls. The existing local YOLOX-M is the author-pinned Apache-2.0 basketball model, SHA 5f2f05c6890f513a06e6c94154363b351c1eefde0c57b2c9b16c2d48557d5c77. [Original model](https://huggingface.co/ortizeg/basketball-yolox-m-640); [author category conversion](https://raw.githubusercontent.com/ortizeg/YOLOX/main/scripts/build_basketball_datasets.py) verifies classes 3–7 player, 8 referee, 0 ball. BGR input, already-decoded cxcywh. Distinct ball-in-basket excluded as in incumbent adapter. Training data is NBA broadcast footage from three games, so strong publisher test mAP is not new-game evidence. No new training.

| Policy | TP | FP | FN | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Same COCO tiles cached | 173 | 335 | 77 | 69.2% | 34.06% |
| Basketball-specific YOLOX-M | 239 | 139 | 11 | 95.6% | 63.23% |
| Exploratory same nominal court gate | 233 | 85 | 17 | 93.2% | 73.27% |
| Post-hoc static lower-leg screen | 233 | 67 | 17 | 93.2% | 77.67% |

Primary fixed diagnostic failed 80%/80% because precision failed. No promotion. Geometry secondary was cached only, removed 54 false positives and six true positives. 92/139 unmatched ungated predictions had zero reference overlap; 36 had overlap <.25, 11 in .25–.5. Deterministic local visual sample of 16/85 gated unmatched boxes (seed 5729) suggests repeated gray-clad official/staff and seated spectators; one appears to be a real white-uniform player, one box mixed player/background. This is a single subjective review, not independent relabeling. Existing lower-leg cue at static .42 removed 18 unmatched boxes and zero matches in this sample; the existing temporal possession veto is distinct, and previous external tests showed player losses. No static filter adoption. At 233 true positives, no more than 25 FP are allowed for 90% precision, so a further 42 false positives must disappear even after the post-hoc leg screen.

Ball: COCO 1 hit/25, no other outputs; specialist 2 hits/25, 4 wrong, 19 missing. Ball diagnostic fails 5 hits and .80 precision; no claim visibility/absence performance. The high player recall is encouraging, but needs validation on a separate camera. Do not further tune on this outdoor clip.

59 pre-inference tests; source freeze f49ff38; 100 CPU forwards, 27.87s inference, 40.25s total. Cache c677d22f789d2fbbc86a80b4c1427d191c47d4d7a3200769d1e97a8c469a5bfc; prereg 2c7fd6ee6c56f8e26b39896b48f0223b9c213aaa6be45f76544f82320fa67169; report 91bba1921290494e5ae0253172a8d832c844e9f41b96600d7413d21c59dd569d. Local assets not committed.
