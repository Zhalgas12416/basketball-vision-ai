# C.2AH — fully trainable ball detector: decision proposal (not authorization)

## Problem and evidence

The existing basketball YOLOX-M is a fused inference ONNX. A custom
reconstruction recovered differentiable convolution weights but not the
original training architecture, normalization statistics or training recipe
(B.3). C.2 Phase 1 recorded 174/626 true positives at 0.35, 45 false
positives and 0/46 partial positives. Correct IoU-0.5 geometry existed for
579/626 with scores ignored: a **theoretical** localization ceiling, not
recoverable detections. Of the 46 partials, 35 had suitable geometry but
insufficient objectness; 11 lacked suitable geometry. C.2AB included 79
supplemental foreground anchors, but matched control and treatment both
recovered 0/46 and had equal aggregate error counts. C.2AC's deeper prior
weights had 0/46 at 0.35. C.2X full and tiled WASB achieved 1/60 and 2/60
against native 27/60. Changing thresholds, repeating frozen-head fits or
adding another generic pretrained temporal detector is therefore low value.

C.2AF now has 14 additional partial and 24 visible point/diameter
observations. Partial totals before precise box review are 60, up 30.4%
from 46, with game4/1/3 partial counts 35/18/7 versus old 29/14/3.
These are not independent from prior clips, and are not training-ready
until C.2AG explicit box acceptance. New partial diameters are about
20–49 native pixels, so this sample cannot address the smallest-ball
regime alone. The 35 human-verified physical-ball-negative patches remain
separate. At 0.35 and 0.42 the unchanged model had no alarms on them;
the earlier negative-only fit was correctly stopped.

## Recommendation

First seek a real trainable task-specific checkpoint from the original
publisher with clear permitted-use and data provenance. B.3 has already
looked and found only the inference export. If unavailable, the official
YOLOX-S COCO training checkpoint is the next candidate, not another
conversion of fused ONNX weights. Verify its exact release, file digest,
license, training-data provenance and supported dependencies before
acquiring or running it. Do not assert weight redistribution rights from
a source-code license. Candidate release:
https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0

YOLOX-S is smaller than the current M model, so 8GB compatibility is a
reasonable hypothesis, not measured. Use the authentic unfused
implementation, with one basketball class and matched initialization:
the official COCO checkpoint loader permits replacing a differently sized
class head. Consider retaining its sports-ball classifier initialization
only after confirming the exact COCO class mapping; the same choice must
be used in both arms. Do not claim comparison to M isolates the effect
of architecture or pretraining. The paper and upstream implementation
use adaptive foreground assignment and separate localization, objectness
and class losses. The intended comparison exercises those losses, rather
than applying BCE only on 64 selected objectness logits.

Sources (verified Dec 28): [paper](https://arxiv.org/abs/2107.08430),
[official training guide](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/docs/train_custom_data.md),
[head losses](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/yolox/models/yolo_head.py),
[training configuration](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/yolox/exp/yolox_base.py),
[image sizes](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/docs/manipulate_training_image_size.md).
Pin an exact upstream commit before implementation; the linked main
branch is research evidence, not a reproducibility pin.

## Stage 0 — dataset and synthetic compatibility gate

- Preserve original 630 crop IDs, exact arrays, source IDs, labels and
  fixed game splits. The 626 original positives and 38 new point labels
  are not automatically a complete physical-ball annotation set.
- Require explicit C.2AG accepted native tight boxes and original label
  provenance. Reject/unresolved/occluded are **not** negative examples.
  In a positive 640px crop, every physical ball must be annotated or
  ambiguous/unreviewed regions excluded from objectness supervision.
  Do not call spare balls negatives or use motion to suppress active balls
  in the detector loss. Use the 35 explicitly verified negative patches
  only within the appropriate training-source fold. Verify the four
  historical absence samples separately before treating them as negatives.
- The prior active ball-only target and physical-ball role ambiguity differ.
  C.2AD found 3 actual active balls in 19 reviewed candidates previously
  treated as absent. Avoid training on incomplete labels; if a defensible
  completeness audit or tested ignore-region loss is not feasible, STOP.
- Make exact integer 640x640 native crops; no up/downsampling.
  For training only, choose deterministic legal crop offsets independent
  of held-source or model scores, with the complete reviewed visible box
  inside the tile. Assert coordinates, hash, source/time identity,
  group membership and target area before/after transforms in tests.
  Unseen neighboring/near-duplicate frames remain in the same source fold.
- Fixed three leave-one-source-out folds. Preserve source-level counts.
  Within the two training sources, select a small clip-disjoint
  calibration split before fitting. The outer held source is never used
  for checkpoint/threshold selection or augmentation decisions.
- No crop, model, C2Q held-out/prospective asset or restricted recording
  outside the approved development groups. Never touch the excluded
  recording or reserved game.
- Cloud: synthetic CPU tests for one image with one ball, one image with
  two distinct balls, one verified background, valid empty targets,
  correct assignment, native transform and explicit ignore/exclusion
  behavior if needed. Check finite loss/gradients and actual parameter
  updates, serialization and deterministic reload. No heavy GPU in cloud.
  For dependency blockers, use legitimate compatible installs only;
  never bypass Windows Application Control.
- Before real training, proposed authorized laptop smoke: one sequential
  CUDA training step with synthetic 640x640 data, batch 1 then 2 if safe;
  no model coexistence, fp16 autocast with scaler, FP32 optimizer,
  measure allocated AND reserved peak. Hard stop above 6 GiB reserved,
  below 1.5 GiB free or on any OOM/nonfinite loss; no larger model sweep.
  Measure actual step time and extrapolate a conservative wall-time
  budget. A training step is not equivalent to prior inference timings.

## Stage 1 — matched, fixed-budget learning test (requires separate approval)

One ball detector, not simultaneous player detector or VLM. Use the
pinned official trainable YOLOX-S architecture and same initialization,
optimizer, fixed 640 input, seed 5729, fixed equal optimizer steps,
batch 1/2 and gradient accumulation only if synthetic validation passes.
Propose maximum 300 optimizer updates per arm/fold and at most 10 minutes
wall time per arm/fold, whichever comes first; if measured timing cannot
complete a matched budget, reduce the predeclared update count for both
before starting; never truncate just the worse arm. Proceed one fold/arm
at a time and stop before the others if the setup violates safety parity.

Control: complete eligible old positive crops and common verified
negative training patches. Treatment: same plus accepted new visible
and partial crops. Keep the number of update steps, optimizer, sampling
policy and augmentation identical; report realized positive state and
source exposure. Predeclare source-balanced sampling, with no held
source in either arm. The only treatment difference is eligibility of
the newly verified rows; do not simultaneously change loss or add
synthetic occlusion. Disable mosaic, mixup, random resizing and
destructive random crops from the start, not merely the last epochs.
Use fixed single-scale config, modest photometric-only jitter if any,
and assert no target pixel shrinkage. The official training default
allows augmentation and multiscale, so override explicitly rather than
assuming a fixed input size is sufficient. Select a score threshold
using only the inner training calibration clips at target precision;
also report fixed .35/.42 for comparison without choosing the best
held-out threshold. Freeze threshold, NMS, crop geometry, seeds,
checkpoint selection and all gates before the first held-source output.

Record each loss component, foreground counts by state, peak VRAM,
training/validation time, number of optimizer steps, precision/recall
at fixed scores, proposal coverage, full box IoU and center errors.
Stop on nonfinite loss, failure to learn on synthetic examples, memory
guard, rights/lineage or annotation completeness failure. Do not repeat
with other thresholds after a failed held-source result.

## Success and stopping criteria

On the original held-source 626 positive crop cohort and approved
common negative evaluation cohort, compare pooled counts and per-game
counts to native ONNX and matched control. Both arms use the same
untouched evaluation inputs. New accepted boxes are evaluated only
when their own source is outer held-out, separately from the original
denominator. Avoid claiming hundreds of independent observations;
report clip-level paired resampling and game-level counts descriptively.

- Recover at least 10/46 original partials at IoU >= .50 (21.7% partial
  recall improvement over zero) at the frozen calibration operating
  point, including at least two of the three games.
- No more than 2 percentage-point visible recall decrease versus native
  and matched control (580 visible original; native 174/580 at .35).
  Precision >=80% and not below matched control on the identical crop
  cohort; at most one additional alarm among the 35 verified negatives
  compared with either.
- Report matched treatment-control changes and uncertainty even if
  native comparison passes. Additional labels justify their own use only
  if treatment improves corresponding partial recall without worsening
  the guardrails. If both trainable arms recover partials similarly, the
  evidence supports authentic training, not the additional-data effect.
- No adoption from centered-crop performance alone. A later separate
  pre-registered native full-frame/tiling and independent actual game
  validation must measure false associations, absence alarms, per-game
  small/occluded recall and event-level consequences. Do not alter the
  frozen C2Q time-forward protocol; design a separate prospective gate.
- C.2AE context remains advisory until a separate fresh role panel
  includes >=30 active (with stationary/inbound/free-throw cases) and
  >=30 inactive across unfamiliar games; >=50% inactive flagging and
  zero active flags. Keep the detector physical-ball task independent.

Status: paper, official API and proposal reviewed; no model download,
code import, training, data merge, production change or experiment launch.
Review staged data eligibility plus exact checkpoint before approving
Stage 0/1. C2AG human box review is the immediate prerequisite.
