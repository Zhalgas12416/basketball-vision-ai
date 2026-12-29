# C2BG: relative-motion veto for pose-based possession

**Frozen diagnostic failed; do not adopt or tune on this cohort.** C2BD showed oracle wrist proximity improved supported recall but failed the false-control guard. C2BG asks whether rejecting fast motion relative to a visible player compensates. Unit tests first. Fixed threshold .16 player-box heights per native frame (half existing .32 spatial radius); measured ball offset from player box center, normalized per frame. No veto without adjacent measured support, same shot and same player. All other wrist association and five-frame lock unchanged. Three arms and gate specified in code and local prereg before predictions; individual possession metrics for these four distinct synthetic test seeds not previously evaluated, but C2BF used the same states as shot oracle, so not a formal pristine holdout. Source evidence hashes sealed; no GPU or production changes.

| Metric (3600 frames) | Chest | Wrist | Wrist + motion veto |
|---|---:|---:|---:|
| Correct / 1993 supported owner frames | 673 | 916 | 909 |
| Supported owner recall | 33.77% | 45.96% | 45.61% |
| Correct / emitted | 673/905 | 916/1165 | 909/1155 |
| Emitted precision | 74.36% | 78.63% | 78.70% |
| False control / 1303 no-owner frames | 197 | 236 | 233 |
| False-control rate | 15.12% | 18.11% | 17.88% |

Motion veto removes 3 false control frames but 7 correct owner frames relative to wrist alone; +2.76 pp false-control rate versus chest exceeds +2pp guard. Gain +11.84 pp supported recall and +4.34 pp emitted precision versus chest, but gate fails. No threshold sweep or promotion. Relative speed alone is not sufficient to discriminate flight from control on these idealized observations; stronger contact/flight evidence or a learned temporal signal on independent observations is needed. No claims regarding real detector or pose quality. 11 focused CPU tests passed. Full prior stacked C2BF regression separately verified: 892 passed, 6 skipped, 244 subtests passed, plus 5 Torch-dependent CPU tests passed; core and Torch-dependent tests run in compatible separated dependency paths with CUDA disabled. Initial combined collection failed due to missing Torch and conflicting NumPy versions, not code assertions. No source changes required for runtime split.