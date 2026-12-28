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
