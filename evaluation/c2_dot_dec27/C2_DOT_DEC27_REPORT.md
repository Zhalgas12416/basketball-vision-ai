# Basketball Vision AI — December 27 experimental review

**Status:** exploratory only; no production behavior changes, no training, no commits or pushes during the experiments (this review archive is separate). The experiment working branch was `evaluation/c2b-ball-scale` at C.2A commit `1bf408817139d121007c5bd55cf71bab6327b824`. Original untracked Phase 2B source remains untouched. All footage, labels, model weights and generated raw tensors remain in ignored local directories. PR #1 remains unchanged.

## 1. Player detection results

The common calibration corpus is 3,881 independently annotated player observations across 448 frames from 16 already-inspected NBA games. Precision counts only matched players (officials are false positives under this metric). Match at IoU >= 0.50 with one-to-one assignment against players and officials.

| Policy | TP | Predictions | Recall | Precision |
|---|---:|---:|---:|---:|
| Full inference | 2,826 | 4,203 | 72.82% | 67.24% |
| Calibrated baseline | 3,009 | 4,462 | 77.53% | 67.44% |
| C.2A locked combined 0.60 | 3,109 | 3,970 | 80.11% | 78.31% |
| Fixed union (baseline first, suppress IoU >= .50) | 3,318 | 5,270 | 85.49% | 62.96% |
| Extra-only combined 0.70, dev-selected | 3,152 | 4,069 | 81.22% | 77.46% |
| Retro role-only extra cutoff; pooled 16 games | 3,310 | 4,887 | 85.29% | 67.73% |
| Retro leave-one-game-out role cutoff | 3,310 | 4,889 | 85.29% | 67.70% |

**Interpretation:** The fixed union added 209 matched players and 1,091 false positives, with no baseline match lost. The original role classifier is materially useful when applied only to the additions, not when allowed to remove baseline players. The exact single-score retrospective ceiling crosses both intermediate gates for role and combined, but not geometry or confidence alone. At the 85% recall point, role alone achieves 69.64% precision retrospectively. Leave-one-game-out cutoff selection yielded 201 additional matches, all 16 games improved, zero baseline references lost, and still six games below the precision floor. The frozen role model and cohort are previously exposed: this is threshold stability, not independent generalization.

The full crop-plus-calibrated duplicate-inclusive oracle for these existing pools was 3,489/3,881 (89.90%); the optimistic count is still below the 3,493 required for 90%. Do not present it as actual detector recall. Wider low-confidence raw proposal pools would need separate evaluation before the final 90% target.

## 2. Ball detection results

### C.2B scale
The positive-conditioned 630-crop diagnostic showed better IoU .50 recall at 0.75x scale vs native at >=80% precision (236 vs 165 of 626), but the locked full-frame evaluation on a previously inspected fourth game failed: 112/261 vs 101/261 correct centers at 16px (42.91% vs38.70% recall), 61.54% vs73.19% precision, absent false positives 28/161 vs14/161. Do not adopt the scale change. Crop and center metrics are not interchangeable.

### Candidate coverage
On the same 460 full-frame test rows (261 positives,161 absent,38 occluded), the maximum possible coverage of cached per-region top-one detections was native nine views 166/261 and native plus scaled 170/261. That cache did not retain all raw proposals.

The separate stratified 116-frame dev/validation raw capture had 90 positive and 26 absent rows. At no score floor, top100 per native region gave 86/90 oracle center coverage with 900 candidates/frame, but uncut top-one selection gave 61TP/55FP. Deduplication (8 native px, 50 distinct centers) with class-probability ranking retained oracle coverage 56/60 dev and 26/30 validation. Class-only score at the development-selected cutoff failed operationally. Cross-view agreement rescued one extra correct ball out of 60 dev positives, adding two FPs; orange-disk evidence strongly favored distractors. No more hand-tuning based on these repeatedly viewed samples.

### Frozen E-BARD comparison
Pinned public E-BARD YOLOv8n ONNX (704 input, CPU, SHA256 5201171a4e76e770d26b52455981bdabc4595fc74dcf65cd664bcf73e634b230). Source: https://huggingface.co/GabrieleGiudici/E-BARD-detection-models/blob/24056f3/BODD_yolov8n_0001.onnx . Model card reports CC-BY-4.0; confirm underlying rights and attribution before distribution. The Studio sources inspected in metadata were non-NBA recordings, with no apparent overlap with the publisher's stated NBA 2024–25 training corpus, but exact source membership has not been independently audited. The same small dev and validation labels have been reused for exploration.

| Policy | Dev TP / FP | Dev R / P | Validation TP / FP | Validation R / P |
|---|---:|---:|---:|---:|
| Native six tiles .42 | 27/2 | 45.0% / 93.1% | 9/2 | 30.0% / 81.8% |
| E-BARD nine views .5149248838424683 | 24/2 | 40.0% / 92.3% | 9/1 | 30.0% / 90.0% |
| Native-first fallback (only when native abstains) | 38/3 | 63.3% / 92.7% | 11/3 | 36.7% / 78.6% |

E-BARD inference 106.55ms/region vs native 489.3ms/region on same local CPU capture, not a GPU or integrated latency benchmark. Native-first false-positive absence dev 2/14 vs1/14; validation0/12. The fallback failed the +5pp absence guardrail on dev and 80% precision on validation. Combined top50 pools have oracle center coverage 58/60 dev and 28/30 validation. No production integration.

## 3. Prospective validation plan — freeze before collecting labels

Machine-readable protocol: `validation_protocol.json`. Do not use the current test set, training crop labels or existing calibration to retune a threshold after viewing new outcomes.

### Player primary arm
Preserve C.2A combined score >=0.60 boxes. Append non-overlapping calibrated full-view proposals (calibrated score >=.15; descending original confidence, suppress IoU >=.50 against incumbent and preceding additions). Calculate frozen role-only scores for additions in full union context and keep additions with score >=0.24172594571122372, the previously exposed calibration's pooled cutoff. This is a candidate for prospective validation, NOT an approved deployment default. Baselines: calibrated original, combined0.60, fixed all-addition union. No per-game threshold tuning.

### Ball primary arm
Keep native six tiles at .42; request E-BARD nine views at fixed .5149248838424683 only when native abstains. CPU timing here is diagnostic only. Keep standalone comparators unchanged. If the primary arm fails, record the result; a different score/architecture needs a separately locked test and new data. A distinct WASB heatmap comparator can be researched if candidate ranking remains poor.

### Dataset requirements
- Target three newly sourced games from different venues/views; preferably at least one local/campus recording. Verify full source SHA-256, metadata and no source overlap against prior labels before any inference; keep footage local.
- Player: 40–50 randomly chosen native frames per game, at least 1,000 labeled active-player observations pooled; label officials, spectators/bench separately or mark ambiguous, boundary/inbounders, small and crowded cases explicitly. Blind annotators to detectors and preserve exact label policy.
- Ball: at least 200 positive (visible/partial, with >=30 partial if feasible) and 100 confirmed absent sampled observations, plus contiguous clips for tracking. Keep fully occluded/unresolved separate. A fixed sampling seed and provenance manifest must be written before models run. Use existing Annotation Studio for ball labels (docs/annotation-studio.md); do not infer absence from occlusion or skipped samples.
- Use game-grouped metrics and per-game bootstrap; report every game, class, sample count, and excluded ambiguous labels. Never treat individual adjacent frames as independent samples for intervals.
- Intermediate player go/no-go: >=85% pooled recall, >=67.44% pooled precision, zero incumbent matched reference losses; inspect each game precision and failure subgroup; final goal >=90% recall with preserved precision. No production approval solely from pooled results.
- Ball go/no-go: >=5 percentage-point recall gain vs native at 16 native px, precision >=80%, confirmed-absence false-alarm rate no more than 5pp above baseline. Include 8/32px sensitivity, wrong-position FP+FN, partial/occluded separate, and CPU/GPU timing and peak memory. Longer-term 75% center recall and 80% precision target. Continuous tracking requires contiguous independent labels, track false alarms and gap duration; no oracle inputs.
- Stop if no verified fresh source or sufficient labels, if input/weight hashes differ, or if any requested action changes production, requires paid APIs, training, or private data publication without review.

## 4. Reproduction locations

All paths relative to local repo root, excluded from git. Source and complete/failure logs are retained. Do not re-run GPU/inference if these caches exist.

- `runs/c2b-dot-cpu-20261227-212910` and `runs/c2b-dot-fullframe-20261227-215539`
- `runs/c2c-dot-topk-20261227-2321`: raw cache, sample, compression and verification replays
- `runs/c2d-dot-ebard-20261227-2338`: model, raw outputs, lock, complete and complementarity replay
- `runs/c2e-dot-player-union-20261227-2347-retry`: fixed union (first attempt retained separately; cache identity required original OpenCV 4.14.0, NumPy 2.3.5, Pillow 13.0.0)
- `runs/c2f-dot-player-rescue-20261227-2349`: development lock and calibration
- `runs/c2g-dot-rescue-ceiling-20261227-2350`: all exact single-score retrospective cutoffs
- `runs/c2h-dot-rescue-loogo-20261227-2352`: leave-one-game-out threshold stability

**Recommended next work:** validate the locked player rescue first on new unseen footage; validate ball fallback on the same game-grouped prospective data without adjusting it after outcomes. Existing caches and the previous test game are exhausted as evidence for fresh generalization. Revisit broader player proposal pool or an independent specialist only if the prospective failure audit warrants it.
