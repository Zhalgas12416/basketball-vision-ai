# C.2Y | Review hard negatives inside Annotation Studio

The C.2W queue remains immutable. This is an opt-in UI only: it does not
generate labels, modify the original Studio annotations, train, or change
production behavior. It reuses the C.2W `overlay` validator.

Open Annotation Studio and choose **Review hard-negative patches...**.
Select the folder containing the frozen `queue.json`, `receipt.json` and
unmarked native 640 x 640 PNG patches. Alternatively run:

    python -m evaluation.annotation_studio --hard-negative-queue <folder> --queue-sha256 <pin> --receipt-sha256 <pin>

The two explicit hashes are recommended when using a frozen experiment.
The program checks the queue receipt, complete patch inventory, PNG
dimensions/mode and every patch digest before display. It does not show
source, detector score, rankings, or prior model predictions. Do not
assume an orange object is absent: mark unsure when ambiguous.

- Enter a reviewer ID.
- A = no visible basketball anywhere in the patch.
- R = visible basketball; exclude from negatives.
- U = uncertain; exclude from negatives.
- Arrow keys browse; Z undoes the last decision in the current session.
- Each decision atomically saves `hard-negative-draft.json` in the queue
  folder. Reopen the same folder to resume. Do not use multiple windows.
- Complete review writes `hard-negative-review.json` only when every
  patch has an explicit decision. The final is read-only, and remains
  compatible with the prior review-only overlay evaluator.

No human labels were authored during implementation. On the frozen local
60-patch queue all hashes verified and the real UI opened read-only.
The synthetic review tests exercise resume, undo, reviewer consistency,
wrong/tampered pins, bad image geometry, stale drafts, incomplete review,
final read-only state, and the verified-absence-only overlay.

    python -m pytest -q tests/test_hard_negative_studio.py tests/test_hard_negative_queue.py

The desktop UI test skips only when a display is unavailable. Do not
commit private queue, images, or label files.

Spare or inactive basketballs still count as visible basketballs, not
training negatives. Distinguishing the live game ball is a separate
tracking/context problem.

Verified locally: 23 focused tests, including synthetic Tk round-trip,
existing Studio session and box review tests. Broader collection of
blind-Studio regression is blocked by Windows Application Control on
PyArrow's native Parquet DLL; no bypass. No full-suite claim.
