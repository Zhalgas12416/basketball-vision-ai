# C.2AC | Inspect previously trained deeper models on partial-only crops

Read-only, evaluation-only use of already trained B3 frozen/deep
checkpoints. No optimizer or new model fitting. Motivation: C.2AA
identified the 46 partials as an objectness failure; C.2AB added
79 censored positive anchors to the matched frozen head and recovered
zero partials. Before suggesting a more expensive fit, inspect the
prior deeper arm (23,264,403 trained parameters) against its prior
matched one-epoch frozen arm (579 parameters). This isolates old recipe
performance without retraining or replaying the 580 visible positives.

Verified exact old manifest, feature cache, model, six local checkpoint
SHA-256 pins. The manifests verify source group and native crop PNG
hash before decoding. Each group receives its old checkpoint trained
on other sources. Load one fresh pinned original Probe at a time and
restore only the named checkpoint tensors; no simultaneous models.
Score all 8,400 outputs at .35 and .05; no label-derived inference
indices. Partial crops account for 29/14/3 observations across three
games. This is a **previously exposed** held-source crop diagnostic,
not a new independent full-frame test. Prior aggregate performance
of these checkpoints is recorded in b3-candidate-audit.md, not
recomputed here.

| Arm | Correct @.35 | Wrong @.35 | Correct @.05 | Wrong @.05 |
|---|---:|---:|---:|---:|
| Unchanged original (C.2AA) | 0 | 1 | 0 | 3 |
| Previous matched frozen | 0 | 1 | 1 | 6 |
| Previous matched deeper | 0 | 1 | 2 | 10 |

At .35 every partial row has the same status in the previous frozen
and deeper arms (45 none, one wrong). At .05, deeper preserved the
one frozen hit and added one hit, but also added four wrong locations;
all six frozen wrong locations persisted. Both correct deeper hits
were on game 1. No primary-threshold partial recovery. Earlier pooled
deeper improvement therefore did not resolve the partial problem at
the normal operating point. This does not prove all deeper modeling
would fail; it rules out repeating this old recipe as a justified fix.
No adoption, no separate threshold search.

Sequential 92 native forward passes (46 × 2 arms) completed in
5.531 seconds with peak Torch reserved 858 MiB on RTX 5060 Laptop.
Six focused synthetic tests passed including checkpoint key/shape
and expected trainable parameter count checks and existing head
trial tests. No source data or private model weights uploaded.

    python -m evaluation.prior_depth_partial --manifest <manifest> --manifest-sha256 <pin> --features <features.pt> --features-sha256 <pin> --dataset <ball-v2> --model <onnx> --model-sha256 <pin> --checkpoints <prior-candidate-audit> --out <new-local-report>
    python -m pytest -q tests/test_prior_depth_partial.py tests/test_partial_head_trial.py

Next direction: independent real partial/blurred active-ball reference
with balanced sources; positive-aware assignment from the start and
a visibility-stratified objective rather than an indiscriminate
deeper objectness-only fit. Do not treat real spare balls as
background negatives. To claim new recall improvement, require a new
locked full-frame, event-critical cohort and inspect active-ball role
and outcome accuracy independently.
