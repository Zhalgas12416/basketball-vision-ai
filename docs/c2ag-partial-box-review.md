# C.2AG — tight visible-ball box review

Preparation only; no inference, optimizer or training export.

C.2AF finished all 47 independent center/state annotations: 24 visible,
14 partially visible, 7 fully occluded, 2 absent, none unresolved. All
38 positives have diameters. A diameter is only an initial drawing hint,
not a verified rectangle. Keep the 9/11/18 positives for games 3/1/4 apart;
there is no new held-out game here. Do not interpret rejected proposals as
negative labels or automatically import boxes into the training dataset.

The local CLI accepts the exact completed C.2AF receipt and all three
annotation file SHA-256 values (game 3, game 1, game 4). It rechecks the
frozen target times, session identity, original clip metadata and exact
reference pixels before decoding only the 38 positive target timestamps.
Each output is a native 1920x1080 BGR array with its pixel digest, an
unverified diameter rectangle, source group, exact timestamp and state.
Queue, receipt and all arrays stay private under ignored runs.

```
python -m evaluation.partial_box_review prepare --folder LOCAL_C2AF_REVIEW \
  --receipt-sha256 ORIGINAL_RECEIPT --label-sha256 GAME3 GAME1 GAME4 \
  --out NEW_LOCAL_REVIEW
python -m evaluation.partial_box_review check --folder NEW_LOCAL_REVIEW \
  --receipt-sha256 NEW_RECEIPT
python -m evaluation.partial_box_review review --folder NEW_LOCAL_REVIEW \
  --receipt-sha256 NEW_RECEIPT
python -m evaluation.partial_box_review summarize --folder NEW_LOCAL_REVIEW \
  --receipt-sha256 NEW_RECEIPT --out NEW_LOCAL_SUMMARY
```

Review the rectangle around **only the visible ball pixels**, do not invent
hidden edges. Enter accepts; drag corners/inside or outside to draw; U marks
uncertain, R rejects, Z undoes, A/D browse, C resets, W/S resize. The same
Studio reviewer resumes from the first undecided proposal. Every decision
is explicit and stored in an independent ignored reviews.json. Summary
refuses missing, mismatched or invalid decisions; only accepted boxes are
listed, and there is no automatic training export. Keep one review window.

Validation: 11 focused tests passed across the new review, existing box
review and targeted-session files. All 38 real local image digests and
receipt checks passed; first/last actual Studio entry-point frames opened
read-only, no decision created. No production behavior changed.
