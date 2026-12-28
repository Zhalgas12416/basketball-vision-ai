# C.2AB | Opt-in partial-objectness head trial

Status: runner prepared and synthetic-tested, **actual local GPU
extraction, fitting, and held-source replay not yet run or approved**.
This is an evaluation-only branch. Never alter default behavior or
merge without approval.

Inputs are the exact C.2AA local 79-anchor plan (26 censored partials),
old manifest, 630-crop full raw baseline, top-64 feature cache, original
pinned YOLOX-M ONNX, C.2Z 35 verified negatives with their final receipt.
The old source split and game ordering remain fixed (4/1/3); original
reserved test and time-forward held-out games are not read. All private
files stay local.

The runner has three separate executable stages:

- extract: sequential local CUDA, one native 640×640 forward per 26
  supplemental images, only 79 objectness feature vectors cached.
  Authentic source crop PNG digest checked, full raw output checked
  against pinned old cache (coordinate tolerance .02 absolute plus
  1e-4 relative, probability 2e-5 absolute plus 1e-4 relative), exact
  anchor-index and logit reconstruction check. No parameter update.
  Max 120 s, require >=2 GiB free, memory fraction .8, no concurrent GPU
  work. Cache stored under ignored local directory.
- fit: explicit `--approved-fit` required, CPU only; original three
  stride objectness rows total 579 parameters. Reproduce prior control
  using exact original positive (IoU≥.50) and negative (IoU<.2, class
  probability≥.25, objectness≥.01) rules. Same initialization, ten
  full-batch Adam steps at .001, BCE. Treatment only adds the selected
  positive features from the other two source groups; each held source
  is excluded. No learning-rate search or checkpoint selection.
- replay: sequential local CUDA, one model feature pass per 630 old
  crops and 35 verified negatives, both head arms recomputed on all
  8,400 candidates. No label-derived candidate indices at evaluation.
  Compare original/control exact old baseline counts at .35/.05 before
  accepting any result. Reuse a single feature pass for both head
  arms, report per-source visible/partial and verified-negative alarm
  counts. Max 240 s; peak reserved memory reported.

Fixed primary .35 gate: >=10/46 correct partial attempts, visible
recall no more than 2 pp below either original/matched control,
precision no worse than either (same 665-crop cohort), no more than one
extra verified-negative alarm vs either baseline. Report .05 sensitivity
and every source; no deployment based on these exposed crop results.
A fresh full-frame/event-critical trial is still mandatory before
production changes.

Representative invocation, exact pins and local paths required:

    python -m evaluation.partial_head_trial extract --plan <anchor-plan> --plan-sha256 <pin> --manifest <manifest> --baseline <full-cache> --features <old-features> --dataset <ball-v2-folder> --model <pinned-onnx> --out <supplement.pt>
    python -m evaluation.partial_head_trial fit --approved-fit --plan <anchor-plan> --plan-sha256 <pin> --manifest <manifest> --baseline <full-cache> --features <old-features> --supplement <supplement.pt> --supplement-sha256 <pin> --out <heads.pt>
    python -m evaluation.partial_head_trial replay --plan <anchor-plan> --plan-sha256 <pin> --manifest <manifest> --baseline <full-cache> --features <old-features> --heads <heads.pt> --heads-sha256 <pin> --negative-plan <plan> --negative-plan-sha256 <pin> --queue-dir <review-folder> --dataset <ball-v2-folder> --model <pinned-onnx> --out <local-report.json>

16 focused CPU synthetic tests passed, including held-source exclusion,
deterministic toy optimizer, full candidate objectness-only update,
and gate. Actual CUDA/real fit/replay has not been run. No measured
accuracy improvement yet.

## Approved execution — no-go

User approved the bounded fit. Initial extraction stopped before model
inference because ONNX was missing from the selected Python path.
Using the previously installed project ONNX 1.17.0 dependency resolved
the missing import without new download, Windows policy change or bypass.
Torch 2.10.0+cu128, OpenCV 4.14.0, NumPy 1.26.4, RTX 5060 Laptop.

79 supplemental vectors from 26 crops passed exact anchor/logit checks:
5.406 s, 866 MiB reserved. Three CPU control and treatment fits completed;
each loss curve declined. Reproduced prior control weights to maximum
absolute difference 2.98e-8; added positives per held fold 19/64/75,
negative anchor counts unchanged. Full original/control replay parity
passed at both thresholds. One shared 665-crop GPU feature pass,
26.65 s and 846 MiB reserved. No new inference needed.

| Arm | Visible TP @.35 | Partial TP /46 | Total FP | Added negative FP /35 | Visible TP @.05 | Partial TP /46 @.05 | Total FP @.05 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 174 | 0 | 45 | 0 | 240 | 0 | 116 |
| Matched control | 178 | 0 | 49 | 0 | 246 | 0 | 125 |
| Added anchors | 178 | 0 | 49 | 0 | 246 | 0 | 125 |

Control and treatment aggregate counts are identical in every
source/state/threshold/status subgroup (individual predictions are not
proven identical). The new negative alarms at .05 are 6/35 original and
8/35 control/treatment. Primary partial-recovery gate fails, and precision
does not exceed the original model. **No adoption; end this fit.**

Post-hoc CPU diagnostic, not a tuning step: on the 79 supplemental
correct anchors scored in their respective held-source heads,
original/control/treatment median objectness 0.00001645/0.00001800/
0.00001868; maxima .005607/.006627/.006714. Median treatment-control
logit shift .01795, range -.00870 to .10756. This is a tiny effect, far
below even the .05 threshold. Correct-anchor inclusion alone did not
supply enough signal under the frozen 10-step linear-head objective.
A different objective/deeper representation is an untested hypothesis;
do not infer it will work. No further fitting or threshold search.

Independent source-only cloud full headless regression of the prepared
exact C2AB stack: 694 passed, 6 environment-related skips (Torch and
desktop display unavailable), 1 desktop-only blind Studio deselected,
244 subtests, 204.26 s. 16 local focused CPU tests including Torch
already verified. No source labels, weights, media or generated
predictions uploaded. No production or main change.
