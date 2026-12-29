# C2BN: fixed far-sideline static-occupancy screen

**Diagnostic gate passed on exposed indoor panorama; not independent-camera validation.** C2BM blind audit found likely bench/staff in 20/32 unmatched, with repeated stationary people wearing player-like uniforms near far sideline. Test one fixed offline role cue on original 25 sparse frames after C2BL court gate. Static camera, no tracking identity assumed. Consider only footpoints near far sideline (fixed first-frame line y=69*1080/332 plus .5 box height). Reject if a location recurs in at least 10 distinct sampled frames spanning >=12 seconds, box IoU>=.5, footpoint displacement <=.25 of smaller box height, box-height ratio >=.75. Includes future frames, so noncausal whole-clip review only, not real-time inference. No GT used for selection. No threshold selection or model call.

| Metric | Prior court gate | Static occupancy |
|---|---:|---:|
| True positives | 222 | 222 |
| Unmatched predictions | 215 | 88 |
| False negatives | 28 | 28 |
| Recall | 88.8% | 88.8% |
| Precision | 50.80% | 71.61% |

Removes 127/215 unmatched (59.1%), zero original matched pairs lost, +20.81pp precision. Versus ungated specialist 47.64% precision: +23.97pp at unchanged recall. Passes fixed intermediate diagnostic gate (>=30% unmatched reduction, >=60% precision, <=2 lost pairs). Still fails 90% recall/precision product targets. Because repeated static locations can represent active players and sample is exposed, this does not establish generalization or deployment readiness. Next fixed transfer to disjoint temporal frames using only original 25 samples as occupancy context; then genuinely independent camera. No threshold changes. Eight focused tests passed, 0.09s cached replay, zero detector forwards. Source only; no production/main changes.