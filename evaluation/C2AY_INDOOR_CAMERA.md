# C2AY — independent indoor panoramic camera

Source: author-public TeamTrack v6 basketball_side_2/test/P3_fisheye_90-120, selected from public listing before C2AX result. Distinct indoor venue, 6242×1080, 901 native frames, 30fps, all 9,911 source role CSV boxes align to frame IDs; exactly 10 team players + one ball per frame. MOT GT not listed for this directory, so role CSV is sole reference, with unknown visibility/interpolation status. 25 deterministic sampled frames, six overlapping 1280-wide full-height views (pad 100 model-input rows below content), same .5/.35 thresholds, NMS, six native pixel seam rule. No geometry because panoramic camera calibration is uncertain. Source pins and exact regions in evaluation/c2ay.py; camera and game distinct from exposed outdoor sequence. Not the formal prospective multi-game protocol.

| Policy | TP | FP | FN | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| COCO | 143 | 372 | 107 | 57.2% | 27.77% |
| Basketball-specific YOLOX-M | 222 | 244 | 28 | 88.8% | 47.64% |

Specialist improves recall +31.6pp and precision +19.87pp for the same fixed views, but misses both 90% targets. No adoption. The prior exposed outdoor result 95.6% recall cannot be represented as generalized performance. 187 of 244 unmatched specialist boxes have zero IoU with GT; 42 overlap <.25, 15 overlap .25–.5. Among 28 missed references, 12 have some qualifying proposal overlap, 15 .25–.5, one <.25. Distinct matching remains necessary; overlap is not simultaneously recoverable. To reach 225/250 recall and >=90% precision, need at least three more true matches and at most 25 false positives (at 225 TP), so rejection alone cannot pass both targets.

Ball: COCO zero hits, one wrong, 24 missing; specialist four hits within 16 native px, zero emitted wrong, 21 missing (median emitted center error 3.39 px). Median effective annotated ball max dimension 17.2 model px (range12–29.5). No visibility or absence benchmark, so this is an annotated-frame hit rate, not proof of operational precision; 16% is far too low for event inference.

63 tests before inference; freeze 1329cfd. Sequential CPU networks, paired exact decoded pixel hashes. 300 total forwards, COCO 24.34s and specialist 41.11s, 85.72s total. Cache SHA 2b1c30959ded40501e376089d1cbaaa1fdb671ce17bdeb799ea09fe53bf5e220 and 459c372d8d100b8d9f4dbf8c8e078c7d5f6fcc05e753d0f8db9b5d83e1509e6f; prereg 30f8d7beb1ca0ef0612451de6995604840f664521fd068643f66c0a25caafc0f; report 967df061f0a06951ae5c4066d9605630ef29a1bd045dc79e5ae9a4e9e26dffb2. No raw assets committed.

Decision: stop repeated threshold and scale sweeps on these now-exposed clips. Investigate cached role and temporal-discrimination feasibility, including existing prior role classifiers and unsupervised team-appearance methods. Preserve training/game separation. Test ball-specific full-frame tiled candidate models separately with existing frozen weights; visibility/absence labels are mandatory for deployment acceptance.
