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
