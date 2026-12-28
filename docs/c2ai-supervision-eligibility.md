# C.2AI — supervision eligibility audit; plan only

The exact ball-v2 manifest retains 626 positive crops (580 visible, 46
partial) and four historical absence crops. Its pinned crop-review
sidecar records 40 quarantined suspected secondary-ball or ambiguous
frames and four historical negative checks; it provides no per-crop
positive completeness certification. Prior candidate screening is not
evidence that no other basketball exists. Existing sidecar and manifest
hashes match. The four absence rows remain in the original benchmark
but are excluded from proposed training until independently confirmed.

C.2AG explicitly confirmed 38 new visible-region boxes, 14 partial and
24 visible. This is positive-box confirmation, not an exhaustive
inventory of all physical balls in each image. C.2W independently
confirmed 35 exact ball-free patches. Preserve these separate roles;
do not propagate absence to a different crop or call an inactive ball
background. All three input artifacts are pinned. No model inference,
pixels decoded, training export, data or production change.

## Metadata plan and safe loss hypothesis

The whole-frame supervision gate remains CLOSED. A cheaper possible
alternative to exhaustive relabeling is a deliberately masked
objectness objective, still using the original unfused YOLOX assignment,
classification and box regression on known positive boxes. For a positive
crop with no exhaustive ball inventory, objectness supervision can be
permitted for assigned foreground cells only. Other anchors are unknown,
not zeros. On an explicitly verified ball-free patch, all anchors may
receive negative objectness supervision. A positive image without any
assigned foreground is an error to investigate, not a negative. The
synthetic Boolean helper in this PR validates this policy contract only;
it is **not** wired into YOLOX and has not been trained.

This is a deliberate deviation from upstream full objectness BCE,
with a serious drawback: unknown unassigned anchors receive no
background penalty in positive crops, and only 15–33 verified negative
patches train each fold. It can inflate false detections or distort
calibration. Do not assume masked supervision improves accuracy.
Before implementation, compare the cost of reviewing a small
source-balanced fully annotated pilot against a masked-loss pilot.
Specify normalization of positive and verified-background loss separately,
ensure zero gradients on ignored anchors, positive assignment and
foreground-only regression/classification, no false negative loss for
unlabeled objects, and measure finite loss/gradient/update on synthetic
positive, multi-ball and background batches. Freeze a matched control
and treatment with identical policy and only the new rows differing.
No code that changes training losses has been approved or executed.

## Actual source-group census (counts, not full training eligibility)

| Held game | Old positive train | New positive train (treatment only) | Verified negative train | Old positive evaluation | New positive evaluation | Verified negative evaluation | Old absence evaluation only |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 137 | 20 | 15 | 489 | 18 | 20 | 4 |
| 1 | 559 | 27 | 33 | 67 | 11 | 2 | 0 |
| 3 | 556 | 29 | 22 | 70 | 9 | 13 | 0 |

The metadata tool verifies three exact game folds, rejects duplicate
source timestamps/native array identities for positives, and uses the
pinned previous negative plan's explicitly verified excluded rows.
Image/clip validity and near-duplicate provenance were separately checked
when freezing those parent plans. No new duplicate-pixel search is
claimed. Source-separated held data never enters either training arm.
No independent new game is included. The report is PLAN_ONLY and
fit_authorized=false.

7 focused tests passed (eligibility policy and previous tight-box tests).
The actual local plan emitted the table above and remained local.

```
python -m evaluation.supervision_eligibility --manifest OLD_MANIFEST \
  --manifest-sha256 OLD_PIN --box-summary NEW_BOX_SUMMARY \
  --box-summary-sha256 NEW_PIN --negative-plan PRIOR_NEGATIVE_PLAN \
  --negative-plan-sha256 NEGATIVE_PIN --out NEW_LOCAL_REPORT
```

Next decision after review: either a truly fully annotated small pilot
(standard objectness), or a masked experimental loss with synthetic
contract tests and explicit new approval. The existing 35 verified
background patches and 60 reviewed partial positives are promising,
but cannot by themselves prove useful generalization.
