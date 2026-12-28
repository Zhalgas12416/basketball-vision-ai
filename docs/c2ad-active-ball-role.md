# C.2AD | Active-game-ball candidate role review

The prior independent patch pass excluded 25 patches with a visible
physical basketball from negative training, including 19 hard
nominations and six no-proposal backgrounds. A physical ball can be
inactive (spare ball), or the detector's nominated point can instead
be an unrelated object in the same patch. C.2Z showed zero false
alarms on 35 verified negative patches at .35/.42, so the candidate's
role, rather than more negative training, is the useful question.

This panel contains **only the 19 previously hard, visible-ball
patches**. Reconstruct the exact highest cached nomination point and
check score, crop origin, row, source, clip, native frame and array
hash against the frozen queue. The full native RGB scene and 640×640
patch come from the exact previously authorized development frame
cache. Every patch is pixel-identical to the human-reviewed C.2W
patch. Seven nominations were >=.35 and five >=.42 in the old
collector; these are selection counts, not true or false positive
counts. No new detector inference, temporal frames or role labels.

Open Annotation Studio -> Review active-ball candidate roles, or:

    python -m evaluation.annotation_studio --active-ball-panel <folder> --panel-sha256 <pin> --receipt-sha256 <pin>

The circled coordinate is the model's old proposal, not a label.
Full/patch toggling shows scene context and native patch in the same
frame. A active game ball, S inactive/spare, N not a ball, U uncertain.
Use U if a still image does not establish the role. Do not assign
active merely because a ball appears somewhere in the patch. Scores
are hidden in the viewer. Reviewer ID and every case must be explicit;
draft auto-saves, undo and resume are supported, final immutable.
The C.2W label remains untouched. Do not turn the role review into
negative training examples or game event credits.

The output summarizes candidate roles across all selected cases and
the fixed prior score cutoffs .35/.42, not general detector precision,
recall, or an independent game test. A separate validated motion/court
context experiment would be needed before any production rejection.

    python -m evaluation.active_ball_role prepare --manifest <manifest> --manifest-sha256 <pin> --complete <collector> --complete-sha256 <pin> --raw <raw.jsonl> --labels <labels.csv> --arrays <native arrays> --queue-dir <review folder> --queue-sha256 <pin> --receipt-sha256 <pin> --review-sha256 <pin> --out <new local panel>
    python -m evaluation.active_ball_role summarize --folder <panel> --panel-sha256 <pin> --receipt-sha256 <pin> --out <new local summary>

18 focused synthetic/review tests passed; all 19 real scene/patch pairs
verified, UI opened read-only and full/patch mode toggled. Zero human
role decisions were manufactured. No private images, labels, cached
proposals, or model weights committed.
