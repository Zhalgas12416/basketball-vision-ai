# C2BD: external synthetic possession evidence, chest versus visible wrists

## Motivation and source

C2BC shows long gaps cannot reliably be filled, and C2BB found 4/9 live-play ball hits for AL. Separately test a key early Layer 3 assumption: chest distance and fixed lock frames should map exact person/ball observations to possession. If this fails with idealized perception, optimizing the detector alone will not fix downstream statistics.

Source: [Sim2Rim synthetic basketball](https://huggingface.co/datasets/nyamkhuu/sim2rim-hoops-10h-720p/tree/50f1b84c1645356bb713a9944f9be30e6bd72103), dataset card MIT. Official index SHA-256 verified against HF metadata; 1,200 views, 930 unique seeds (732 train, 99 validation, 99 test). No seed overlaps across splits; 90 four-view groups have identical non-camera-cut event records, so only one view per seed counts independently. All timestamps are ordered and within frame range with <=1.01-frame rounding. Scenario requests are not event names: inspect actual `made` points, `shot` kind, `steal` or `block`. The 109 make-three, 75 dunk, 78 steal and 72 block requested unique plays all contain the corresponding generated event under those mappings. This is independent simulation data, not real footage or independent camera generalization. No model/video downloaded; only small parquet indexes and the 471,834,923-byte smallest validation annotation shard verified by SHA, stored ignored locally. We selected all four FIBA clips in that shard before prediction: 0130004, 0140000, 0140003, 0140015, each 900 frames at 30 fps, 1280x720, distinct seeds.

## Frozen protocol

Exact synthetic COCO visible player/referee boxes (not hidden bodies), track ID and team as oracle; ball bbox accepted only when publisher reports visible and in frame with positive visible pixels; COCO standard wrists accepted only at visibility=2 and in frame. Camera shot ID used to reset FSM, never infer from event labels. Inputs and truth written into separate JSON caches; predictions for all four clips and both arms saved before truth is scored. No game state passed to predictors. Baseline `events.possession.possessions()` unmodified with current .32 radius, .06 margin and 5-frame lock. Wrist arm swaps only player chest distance for nearest visible wrist normalized by box height, no chest fallback, same official chest veto, margin, radius and lock, no weight training or tuning. This is an oracle pose variant, not measured pose-estimation model quality. An emitted player must match actual simulated holder ID during held/dribble (not referee, flight or dead ball); report all 3,600 frames and subset where both ball and holder visibly supported. Gate frozen before predictions: >=10 percentage-point supported correct-owner recall gain, no >1 pp precision loss, no >2 pp rise in false-control rate on no-player frames. Transfers are only FSM candidates, not full event recognition or box-score accuracy; completed pass references require observed matching catch, not intended outcomes. Pair candidate receipt within six native frames and exact sender/recipient, or opponent candidate with exact losing actor and turnover time. Greedy lowest-time-error one-to-one diagnostic (not event adoption). No complete shot, rebound or assist logic metrics claimed.

## Measured result

| Metric | Original chest | Visible wrist |
|---|---:|---:|
| Exact owner, all 2,543 player-control frames | 741 (29.1%) | 1,125 (44.2%) |
| Exact owner, 2,235 supported frames | 741 (33.2%) | 1,125 (50.3%) |
| Emitted player ID precision (all frames; correct / emitted) | 741/839 (88.3%) | 1,125/1,227 (91.7%) |
| False control, 1,057 no-player-control frames | 58 (5.49%) | 86 (8.14%) |
| Wrong ID when actual player controls | 40 | 16 |
| Supported dribble recall | 339/1,518 (22.3%) | 697/1,518 (45.9%) |
| Supported held recall | 402/717 (56.1%) | 428/717 (59.7%) |
| Matching completed pass candidates / 11 | 2/11 (8 candidates) | 4/11 (5 candidates) |
| Matching opponent-control candidates / 3 turnovers | 1/3 (2 candidates) | 1/3 (3 candidates) |

Supported recalls per clip: chest 27.9,25.0,37.6,43.2%; wrist 45.7,38.0,58.6,59.1%. Wrist improves +17.18 pp recall and +3.37 pp precision, but false-control +2.65 pp exceeds +2 pp guard. Both have poor coverage; wrist **fails frozen adoption diagnostic**. All 308 unsupported positives lack both visible evidence and correct output; do not treat synthetic hidden ball coordinates as observations. No production change.

## Cached cause analysis (not threshold selection)

At identical fixed proximity and role guards, before hysteresis, chest identifies 1,218/2,235 supported owners correctly (54.5%), wrong candidate 217, abstains 800; wrist 1,674/2,235 (74.9%), wrong 155, abstains 406. Correct pre-lock evidence is lost on 477 chest and 549 wrist frames, respectively. Thus geometry and temporal lock both constrain coverage even with exact perception. False wrist controls are primarily flight: 76 vs chest 41; non-player held 10 vs 17. Wrist false runs 26, max13 frames, chest 13, max14. Simply shortening the lock or using near-hand distance without motion/flight discrimination risks false possession. Next narrowly test a fixed motion-aware association with independent seeds/visibility, preserving false-control guard, without modifying existing production logic. A real pose-model validation is separate.

32 related CPU tests passed; run `python -m evaluation.c2bd` once and `python -m evaluation.c2bd --diagnose` on sealed caches. Report SHA `07503ec4c50bb88894d0a40520739a3b761c4c045603e67bb1f18ca2bc5923d7`. No data, masks, videos or weights committed. No main merge.
