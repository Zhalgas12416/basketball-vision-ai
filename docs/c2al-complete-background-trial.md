# C.2AL — matched complete-positive background supervision (proposed)

C2AK all 57 exact training crops were explicitly confirmed by user to
contain only the marked physical ball (25 partial,32 visible). All
verified native crop pixels and exact existing boxes match the panel.
57 positive rows and 15 independently verified negative patches from
training games 1/3 only; Game 4 never in training. Panel, review and
summary pinned in code.
One fixed schedule generated once with separate RNG streams for
positives/background, identical order for both arms (300 batches, one
positive + one verified background; 55 unique positives and all 15
verified negative patches visited). Same seed, initial official YOLOX-S
checkpoint, batch size, 640 input, SGD .0005+momentum/decay, scale16,
clipped gradient, no augmentation or model coexistence.

Control: previous masked objectness, ignored unassigned cells on
positive crops. Treatment: only certified complete-positive crops
permit all unassigned cells to contribute negative objectness, using
the upstream foreground-normalized sum. Verified background mean
contribution retained identically; class, regression and assignments
identical. Do not conflate this opt-in full-positive loss with a
complete implementation of official YOLOX trainer. No other changes.

7 focused tests passed; direct gradient tests prove additional
negative terms only change gradients on complete-positive unassigned
cells, earlier masked behavior unaffected. CPU synthetic authentic
model steps 1.594s and 1.375s, finite losses, genuine weight change,
deterministic reload. GPU smoke required with same normal runtime,
hard guard 6GiB reserved and 1.5GiB free; stop nonfinite/OOM.
Explicit approval required before real trial.

Fixed primary threshold .35, .42 sensitivity; same held 489 old positives
and 20 verified backgrounds, 18 new positives and 4 unconfirmed
historical absences separately. Original native 127/489, previous
C2AJ treatment245/489 but48.51% precision and16/20 background alarms.
Gate: >=6/29 old partial, >=118/460 visible and <=2 pp loss vs matched
control, precision >=80% on original+verified negatives, <=1 verified
negative alarm. Report actual counts and comparison to prior result,
no threshold sweep or deployment. 300 matched updates per arm, 10min
cap per arm, abort if time budget cannot finish, no further training
under this scope. No new data sources, C2Q, held-out assets, production
changes, or private media/model weights upload.

## Completed user-approved precision trial — adoption gate NO-GO

All 57 complete crops verified exact reviewed pixels before fit; fixed
schedule SHA-256 `93612bd4653f4d761535ac16623797afcd0d80c118a43852cc82a4d284a5091d`.
GPU synthetic complete-positive smoke passed (6.313s cold / 0.219s
warm;512MiB reserved, genuine update, exact reload). Two arms ran same
300 batches, exact common sequence, same physical patches and initial
checkpoint. Masked41.360s, complete33.828s train; 16.344s / 13.734s
evaluations; 514MiB reserved for each. No simultaneous models.

| Metric, original held Game 4 at .35 | Original native | Matched masked | Complete positive |
|---|---:|---:|---:|
| Native crop correct visible | 127/460 | 233/460 | 178/460 |
| Correct partial | 0/29 | 4/29 | 0/29 |
| Correct total / 489 | 127 (25.97%) | 237 (48.47%) | 178 (36.40%) |
| Precision on old positives + verified backgrounds | per-group not recomputed | 47.02% | **86.83%** |
| FP on old positives + verified backgrounds | not recomputed | 267 | **27** |
| Verified background alarms | 0/20 | 15/20 | **1/20** |
| New held positives separately | not replayed | 5/18 | 3/18 |
| New held partial separately | not replayed | 0/6 | 0/6 |

Complete-positive supervision reduces aggregate FP 240/267 (89.89%),
background alarms 14/15, at the cost of 59 fewer correct original crops
and 55/460 =11.96 pp visible recall loss relative to matched masked
control. It remains +51 old positives (+10.43 pp recall) versus original
native. At fixed .42 complete 172 correct/22 FP (88.66% precision),
1/20 verified background alarms, no partials; masked unchanged.
No threshold tuning. Unconfirmed old absences reported separately.
**Precision and background gates passed, but partial and visible-recall
retention failed. No simultaneous recall/precision success or adoption.**
Unlike C2AJ, exactly identical schedule isolates loss-policy change.
This is strong development evidence that background supervision drives
false alarms; no claim of source-generalized success.
A later trial could predeclare an intermediate verified-negative weight
and/or partial-specific foreground weighting, but must use fresh
source groups or prospectively locked evaluation; no sweep on this
exposed game. Prefer additional verified complete partials before
attempting more optimization.

Local report SHA-256
`6ce6a1ae149aadfbd9c9c38e0a439e1d2422f6b6a6dc5a679f7de6a58ac28d92`.
The two checkpoints and exact source data remain local.
