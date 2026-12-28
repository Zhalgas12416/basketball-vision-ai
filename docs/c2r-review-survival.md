# C.2R | Synthetic review survival

## Design locked before candidate execution

Start from 337a6bdae37f19cc6a52665ddaa8fb65bb9b0739. Require the exact [C.2M](c2m-evidence-audit.md) SHA-256 before testing. One pass only. Count a gain only on a previously unmatched same-kind overlapping reference with exact team, actor and recipient, no guessed outcome or points. Preserve all existing events and contributions. Require at least 15 of 71 dropout/pause misses, no wrong confirmed credits, no clean changes, no new false reviews or additional wrong known outcomes. No parameter search.

Use only an observed named release and a contiguous IN_FLIGHT sequence. Allow one interior missing ball sample bracketed within 120 ms or one elapsed step over 120 through 450 ms, never both. Total at most 800 ms. Reject missing endpoints, frame skips, repeated timestamps, explicit out-of-view, contested or uncertain control. A timestamp pause is reviewable evidence of a break, never proof of uninterrupted play.

1. Transfer. Require a different verified receiver, at least two flight rows and one measured interior point. Require at least 20 px travel, strictly forward progress, middle support at 20â€“80%, perpendicular deviation at most 20% of travel and the observed path below the rim band by half a rim width. Same team suggests pass, opposing teams suggest turnover review.
2. Rim flight. Require at least three measured flight rows, observed rise from below the rim to at least 0.35 rim widths above, a single rising then falling arc, measured descent to rim height, and no backward horizontal reversal or lateral exit. Apex and descent within 1.5 rim widths of centre. No outcome inference. Never recover assists or rebounds.

New fixed challenge set before assessment. Mirrored diagonal pass, opponent transfer and different-size rim approach at 25, 50 and 60 ms cadences. For each, remove the second flight sample or set that step to 180 or 440 ms. Negative controls include contested transfer, explicitly out-of-view, backtracking, displaced flight, same owner, unknown receiver, two holes, long pause, frame skip, shallow arc, lateral exit and no descent. These are additional synthetic checks, not an unseen game.

## Result on the frozen design

**Synthetic gate passed.** 31 of 71 missing references (43.7%) became reviewable against a target of 15. Transfers contributed 10 passes and 5 turnover hypotheses. Rim flights contributed 16 shot attempts with UNKNOWN outcome. All 31 matched the specified actors and teams. No reference losses, extra reviews, wrong confirmed credits, or new known outcomes. The six incorrect MISSED reviews under offset remain unresolved. No improvement in automatic scoring.

The public runner reads newly generated synthetic Parquet. C.2M holds possession states fixed and uses manual release annotations in made, miss and assist only. The two rules receive only possession_rows from the three input tables plus fixed rim geometry. No annotation, reference, outcome, perturbation ID or prior event enters proposal generation. Overlapping existing event intervals veto additions after generation. We append only REVIEW and check queue membership and unchanged player, team and contribution rows. Score by C.2M ordered one-to-one same-type frame overlap. Four miss-scene shot reviews end at frame 5 instead of 4, so interval recovery does not imply exact timing.

Each cell gives baseline matches â†’ matches with review / references. A single count before the slash means unchanged. Matches include review.

|Arm|Pass|Shot|Turnover|Assist|Rebound|Total|
|---|---|---|---|---|---|---|
|Clean|2/2|4/4|1/1|1/1|1/1|9/9|
|Drop|5â†’9/13|14â†’22/26|0â†’2/4|0/9|0/7|19â†’33/59|
|Pause|5â†’11/11|14â†’22/22|0â†’3/3|0/8|0/6|19â†’36/50|
|Offset|4/8|19/19|2/2|2/6|3/5|30/40|
|Temporary|5/5|7/7|0/2|0/3|1/2|13/19|

Across perturbations, 39 confirmations stayed fixed, review matches rose from 42 to 73, and missing events fell from 87 to 56. Of the remaining 40 dropout/pause misses, 30 are downstream assists or rebounds and 10 are transfers or shots missing control-endpoint evidence.

### Gained IDs

Expand each listed index as scene-arm-index:reference. Example: pass-drop-1:R0. Lost IDs and extra review IDs are empty.

|Scene|Reference|Drop indices|Pause indices|
|---|---|---|---|
|pass|R0|1, 2|1, 2, 3|
|opponent|R0|1, 2|1, 2, 3|
|assist|R0|1, 2|1, 2, 3|
|assist|R1|5, 6|5, 6|
|made|R0|1, 2|1, 2|
|unverified|R0|1, 2|1, 2|
|miss|R0|1, 2|1, 2|

### Challenge cases and limits

For each of diagonal pass, opponent transfer and arc, baseline 0/9 became 9/9 in review. All 12 negatives stayed empty. These are designed geometries with known identities and a fixed rim. A missing sample cannot reveal what actually happened during that interval. Explicit out-of-view states block review, but an unlabeled disappearance could have the same cause. A real cut, wrong identity or camera motion could look like a plausible transfer. No unseen footage, missingness rates or real precision were assessed. Keep this diagnostic isolated.

## Reproduction

Use an unused ignored directory. The CLI recreates and checks the C.2M audit before evaluating candidates. Inspect comparison.json for exact per-case IDs, observed evidence and gap reasons. No provider cache required.

```powershell
python -m evaluation.review_survival runs/c2r/first
python -m pytest -q tests/test_review_survival.py tests/test_evidence_audit.py tests/test_basketball_events.py tests/test_event_replay.py
python -m pytest -q tests -rs --tb=short
```

C.2M reproduced SHA-256 `6a6724788ca680e6e244b187f2b861629dbb6afafd56af1b33e6cc356436637b`. Comparison SHA-256 `2fc31031ef5ca23913de7cd1ac8de2e24278ff9c128b22d69ec3901723a023af`.

37 targeted tests and 9 subtests passed. Full suite 591 passed and 244 subtests passed, with four training-environment skips.
