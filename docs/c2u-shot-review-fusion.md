# C.2U | Complementary shot-review candidates

## Frozen hypothesis

The prior synthetic event-resilience improvement does not address missing
real shooter evidence: in eight exhaustively reviewed attempts, only 30/72
accepted release-window ball positions and 47/72 end-window positions are
available. None of the eight had confirmed control or the source-labeled
named shooter near release. Therefore test **review coverage**, not outcome,
player points or automatic attribution.

The existing adaptive review and the [separate rim-arc pilot](shot-review.md)
use different evidence on the same previously exposed native five-minute
game interval. The pilot used the verified masked derivative and its frozen
camera calibration; the adaptive replay used the original cached perception.
The earlier source verification and pilot freeze link the native frame
clocks. This is an exposed, same-game comparison, not independent validation
or an isolated test of a learned model. No new detector or video processing.

Fixed fusion rule: retain every adaptive shot review interval unchanged.
A pilot proposal whose closed evidence interval overlaps at least one
adaptive interval is corroboration only. Add a pilot proposal only if
it is disjoint from every adaptive shot review interval. No proximity
threshold, padding, extension, or within-stream merging. If a pilot overlaps
two adaptive candidates, retain both unchanged and flag ambiguity. A
disjoint candidate can still duplicate the same real shot when the two
detectors observe different parts of its flight. Do not infer shot outcome
from overlap or a below-rim tail. All fused entries have REVIEW status,
UNKNOWN outcome, no player/team/recipient/points, and an empty credit ledger.
Original ledgers and their evidence, statistics and files are unchanged.
The fusion only generates a separate local review queue.

## Result

Using the existing ordered one-to-one closed-interval matcher, and the
already declared exhaustive shot windows:

| Candidate queue | Whole interval proposals | Exhaustive matches / proposals | Recall | Selected outside exhaustive: matches / proposals |
|---|---:|---:|---:|---:|
| Adaptive | 9 | 6/6 | 6/8 (75%) | 2/3 |
| Rim-arc pilot | 10 | 7/7 | 7/8 (87.5%) | 2/3 |
| Overlap-only union | 12 | 8/8 | 8/8 (100%) | 2/4 |

The 3 disjoint pilot additions yield 2 additional exhaustive matches;
no extra unmatched inside the reviewed windows, no boundary-crossing
proposals, and zero ambiguous overlap in this particular replay. The third
addition is outside exhaustive coverage; its disjoint earlier flight
evidence may duplicate an adaptive proposal for the same selected shot.
Two outside candidates match known selected references, two do not; outside
coverage is not exhaustive, so these are not two verified false positives.
No confirmed shot, points, rebound, or individual credit was generated.
The apparent 100% is descriptive selected-window review coverage on this
exposed game; neither generalization nor automatic scoring. Never apply it
as a production gate. A held-out game with exhaustive labels is needed
before any deployment discussion, including duplicate review rate and
candidate workload.

## Reproduce locally

Use the exact pre-existing adaptive ledger, pilot ledger and pilot summary
from their frozen native interval plus the latest previously verified scoped
reference. The respective input hashes and same-recording native clock
lineage must be previously verified separately. The tool reads only those
JSON records, checks their pins, checks the pilot's source/camera pins and
native interval, generates proposals *before* opening the reference, and
runs the current scoped evaluator. The explicit native-clock flag is a
reviewer assertion, not automatic proof of source equivalence. Do not use
an unrelated or excluded recording or alter any input file. Save the queue
locally under ignored storage; raw event IDs/times are not committed.

```powershell
python -m evaluation.shot_review_fusion --adaptive "$a" --adaptive-sha256 "$aPin" --pilot "$p" --pilot-sha256 "$pPin" --summary "$s" --summary-sha256 "$sPin" --reference "$ref" --reference-sha256 "$refPin" --masked-source-sha256 "$sourcePin" --camera-sha256 "$cameraPin" --first 5850 --last 14849 --same-native-clock-reviewed --out runs/c2u/union.json
python -m pytest -q tests/test_shot_review_fusion.py
```

Seven focused synthetic tests passed. Full offline CPU regression passed 657 tests and 244 subtests, with four training-environment skips. The local CLI reproduced the aggregate counts exactly and emitted a separate review queue with zero credits.
