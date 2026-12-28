# C.2AJ — bounded real trainable-detector feasibility (approved)

User approved one fixed held-game matched comparison after safety preflight.
No production/adoption, no new or excluded recording or C2Q use, no model
weight redistribution. Local source-only code and reports are separate.

Official YOLOX release `0.1.1rc0`, commit
`e1052df71842031413f6030723c3607b839c80ce`, Apache-2.0 source; the
publisher expressly provides COCO weights for custom training. Weight
file `yolox_s.pth` from that exact official release has locally observed
SHA-256 `f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30`.
The source license alone is not weight redistribution permission.
Strict weights-only CPU checkpoint load into the original 80-class
model succeeded. Reuse the exact COCO sports-ball classifier index 32,
slice each of the three class convolutions, strict-load the new one-class
model. No fused ONNX conversion. Original YOLOX assignment, localization
and classification retained. Original head source digest pinned, scoped
BCE modifies objectness only, verified background mean normalized
separately, unassigned cells in incomplete positive crops ignored.
This is a feasibility hypothesis; accepting the mask does not establish
accuracy. Source: official [release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0)
and [custom training instructions](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/docs/train_custom_data.md).

Synthetic CPU tests: 6 focused pytest, exact zero ignored gradients,
verified negative gradients, native crop bounds; real authentic model
one-ball/background and two-ball/background steps with finite losses and
weights changing, deterministic evaluation reload. CPU steps 1.516/1.203s.
First CUDA synthetic attempt stopped at a nonfinite gradient; independent
conservative scale 128 (no growth within trial) corrected it, no real
data fit had run. Retry 18.938s cold / .187s warm, finite loss and genuine
weight update, deterministic reload, peak reserved 512 MiB. Release
model before reload. Model has 8,937,682 trainable parameters. Guard
free >=1.5 GiB, peak reserved <=6 GiB, fraction capped below available
headroom, abort on invalid loss/gradient/OOM. One sequential model only.

## Locked one-fold feasibility before actual fit

Hold game 4 (group 0): original 489 positives = 29 partial and 460
visible, 4 historical absences evaluation-only. Training 137 old positives,
15 verified background patches. Treatment adds 20 newly reviewed
boxes in games 1/3. Both arms use the same official checkpoint,
seed 5729, batch 2 (one positive and one verified background from
same selected source), alternating training sources and positive
visible/partial strata, SGD .0005 momentum .9, 5e-4 decay, clip norm 10,
mixed precision with scaler 128, fixed 640 native input; no augment
or destructive resize. Exact original and new images/boxes, all parents
pinned. No old absence or held-source examples in fit. Sampling with
replacement, small groups correlated; report exposure.
Stop at exactly 300 updates each or if either arm exceeds 600s,
with no unmatched-budget efficacy claim. Based on cold 18.938 plus
299 * max(1.0,4*.187) seconds <540 prior to fit. Report measured.
No held-source model selection, no threshold calibration or sweep in this
one-fold trial. Fixed .35 primary, .42 sensitivity. Held original and
new positives are oracle/native crops, not full-frame detection proof.

Original game4 at .35: 127/460 visible and 0/29 partial (C2AA).
One-fold continuation gate >=6/29 partial, >=80% precision on original
plus verified negative cohort (exclude separately reported unconfirmed
absences), no >2 pp visible recall drop vs native (>=118/460) or control,
<=1 extra verified-negative alarm relative to control and old baseline
(0/20 at .35). Must report matched control and treatment; both similarly
good implies no incremental-data evidence. Fresh held-source/fold pooled
10/46 and prospective validation remain outstanding, no adoption from
one fold. Stop after this trial, irrespective of success; no extra fit.

## Completed approved run — one fold, NO-GO for adoption

| Game 4 original positive crop result at 0.35 | Native prior | Control | New-label treatment |
|---|---:|---:|---:|
| Correct visible | 127/460 | 183/460 | 241/460 |
| Correct partial | 0/29 | 0/29 | 4/29 |
| Correct total | 127/489 (26.0%) | 183/489 (37.4%) | 245/489 (50.1%) |
| Precision (original + 20 verified negatives) | Not recomputed per group | 36.38% | 48.51% |
| Verified negative alarms | 0/20 | 16/20 | 16/20 |
| New held positives, separately | Not replayed | 3/18 | 6/18 |
| New held partial | Not replayed | 0/6 | 1/6 |

0.42: treatment counts unchanged; control has one fewer old visible false
positive. Four historical unconfirmed absences alarmed for both, separately.
No operating-threshold tuning. The treatment gained 62 aggregate old
positive hits over control, +12.68 pp recall; no rowwise paired recovery
claim. Original baseline exact 127/489 at 0.35, +24.13 pp versus it. Partial
4/29 (<6 gate) plus 1/6 new is a first improvement on these crops, but
the 80% precision and background gates failed badly. **No deployment or
further training under this approval.** The background-only masking
hypothesis allows too much objectness outside annotated targets; this is
a plausible explanation, not a proven isolated causal factor.

Control 300 updates in 42.969s, 512 MiB reserved; treatment 300 in 31.703s,
514 MiB reserved; held-source inference 16.594s / 14.875s. No simultaneous
models. End losses 1.413/2.318, not directly accuracy metrics. Exact
identical initialization and source/visibility sampling policy, but
posthoc deterministic schedule comparison found only 137/300 identical
background draws and 44/300 identical positive draws because shared RNG
consumption depends on available pool length. This weakens causal
attribution of improvement to extra rows alone. Both arms used all 15
unique verified training backgrounds. Old-only vs new-label draw exposure
recorded; new labels appeared in 74/300 treatment positives (60 partial,
14 visible). Distinct positive training rows 101 vs 112. Future matched
design should precompute common background schedule with an independent
RNG and paired old-positive replacement slots; do not replay this trial
just to repair design.

Local private report SHA-256
`8b2a4c2a1bc615296a4a71225fe8674034aebed2ed85a5c5ad9670fddbad112f`.
Weights and source images remained local. CPU smoke and actual GPU result
verified through normal Torch runtime; no App Control bypass.
