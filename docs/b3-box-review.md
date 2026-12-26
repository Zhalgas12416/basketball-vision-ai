# B.3 feasibility and review ledger

Stop at human verification. No optimizer, checkpoint write, training export or
production change. Base d1a85b8. Private work stays under runs/b3. Preserve
runs/studio_eval/arrays and its game split.

## Review

Open Annotation Studio.cmd and choose Review basketball boxes. Enter or
Accept confirms the current rectangle. Drag a corner to resize, inside to
move, outside to redraw. Scroll zooms. C resets to the proposal. U marks
uncertain, R rejects, A and D browse, Z undoes this session's last decision.
Edits are saved when confirmed. Use one window. Reopening finds the first
unreviewed sample. Aim for a tight rectangle around visible ball pixels.
Avoid inventing hidden edges. Use U for ambiguity or multiple possible balls.

The immutable queue.json contains proposals, original references and native
coordinates. reviews.json is created by the first decision and bound to the
queue digest. Only explicit accepted entries have boxes, stored as left, top,
exclusive right and bottom. Rejected proposals are not negatives. No human
labels are overwritten. Unreviewed boxes are never verified by default.

## Phase 1

Publisher card and file inventory
https://huggingface.co/ortizeg/basketball-yolox-m-640/tree/ad60ffd84c819ed2e0e73e90ef872a99810eae60
describe Apache-2.0 and a basketball YOLOX-M export. Training repository
https://github.com/ortizeg/YOLOX was named by the card. No original trainable
checkpoint located in the model release or local weights. Full training
recipe, underlying data rights and upstream release availability remain
unverified. Treat the model license separately from footage permissions.

Run python -m evaluation.box_graph with ONNX, CUDA PyTorch and OpenCV.
The graph is specific to the pinned SHA in adapters/basketball_yolox.py.
Unnormalized BGR, 1x3x640x640, 107 convolutions, 25,264,317 parameters,
1x8400x15 decoded output. Fused convolutions do not recover the original
normalization statistics, assignment, losses, optimizer or scheduler.
Initial probe failed on a Slice missing its optional steps. Defaulting to
unit steps fixed execution.

graph2.log compares CUDA float32 to OpenCV ONNX on 16 development crops
centered using clicks. Maximum absolute output difference 0.01795 or less,
score columns below 0.000014. Both had 9 hits at 16 px and 0.05 confidence,
with matching presence decisions. General OpenCV YOLOX produced 6 hits.
Median probe forward plus transfer 24.9 ms GPU versus 158.9 ms general
CPU including preprocessing and decoding. Different backends, incomparable
training cost. These are oracle crops, not detection accuracy on new games.
All 214 parameter tensors had finite gradients in one synthetic backward
pass on mean output probabilities. Peak allocated 843 MiB, reserved 894 MiB.
No proof of full training memory or exact checkpoint equivalence.

## Phase 2

Run python -m evaluation.box_proposals once on the frozen Studio export.
Optional pilot reference.json maps development positive indices to xyxy.
Use python -m evaluation.box_temporal and python -m evaluation.box_sam with
the project's respective environments. Finish with python -m evaluation.box_queue.
Queue generation refuses to overwrite existing proposals. Keep private
references paired with the exact source order. SAM requires the local
checkpoint and SAM environment. Single positive prompting and a second
trial adding four negative points both gave zero usable masks. The original
session wrapper rejected offload_state_to_cpu. Direct state initialization
ran but checkpoint key warnings limit interpretation. Peak reserved 6218 MiB.

Local blind.py drew random jittered windows before proposal inspection.
30 visual reference boxes estimated by the assistant across two development
games, with two ambiguous examples skipped. These are not independent human
verification. This is an exploratory selection sample. No validation or test
images used for fitting proposals. Missing boxes count as zero IoU.

| Method | Returned | IoU at least 0.5 |
|---|---:|---:|
| Recorded diameter | 14 | 4 |
| Contour | 26 | 2 |
| Ellipse enclosing rectangle | 19 | 3 |
| Hough circle | 30 | 19 |
| Radial edges | 30 | 14 |
| Centered detector | 12 | 12 |
| Adjacent frame detector with optical flow | 13 | 13 |
| Detector then circle then radial | 30 | 23 |
| Detector then adjacent then circle | 30 | 25 |

Retain the single-frame queue for this first review. Median IoU 0.771
versus 0.763 with the extra temporal pass. No reliable winner established.
599 proposals comprise 289 detector, 304 circle and 6 radial. 437 tests passed
using the normal project dependencies after a conflicting optional NumPy
version broke imports. Temporary UI session verified edit, accept, reject,
uncertain, undo and resume. Next action is human review. No automatic training.

## Review controls experiment

The queue remains immutable. W grows each dimension by about 10 percent,
S shrinks it, arrows move one native pixel. A and D browse. When offered,
G previews a larger estimate from the original box, C resets and Enter
accepts. Changes are saved only on a decision. The counter measures edits
against original proposals among accepted items first reviewed with the
new controls. Rejections and uncertain decisions only count toward progress.

Run python -m evaluation.box_sizing_eval against the original 137 reviews
to reproduce the comparison (mean IoU, count at IoU >= 0.70, changed boxes,
previously unchanged boxes affected, accepted count). First 96 entries across
six clips provided 95 accepts for calibration. Entries 97-137 came from three
other clips. These are assisted reviews and cannot establish independent
accuracy. Mean overlap with prior accepts on the 41 held-out samples was
0.914 original, 0.727 drag-based expansion, 0.828 neighboring proposal sizes
and 0.723 combined. Drag-based expansion altered 11 unchanged boxes.
No expansion by default. 213 optional estimates for 462 pending entries.
Measure manual corrections prospectively after 50 more decisions.
439 tests passed. Temporary session verified G, reset, nudge, enlarge,
accept, progress, undo, navigation and resume. No training.
