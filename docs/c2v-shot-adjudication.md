# C.2V | Independent human shot-outcome review

C.2U found a review-only complementarity signal on an exposed five-minute
development interval: 9 to 12 proposals, 6/8 to 8/8 matches in already
exhaustively reviewed windows. The extra 0.6 candidates/minute is a
candidate workload increment, not measured manual time saved. The outside
windows are non-exhaustive; one addition may duplicate an existing shot.
No automated score or actor credit was recovered. Freeze that union;
do not tune on its adjudication.

This viewer shows 12 opaque candidates in chronological queue order, each
with the original evidence interval plus up to 3 seconds of context before
and after, clipped to the frozen native interval. It omits source model,
prior reference outcomes, player identity and team. Clips are silent
native-size H.264 review derivatives, never training inputs. The source SHA
and queue raw-file SHA must match before rendering. Native PTS, output
frame counts, output PTS, dimensions and lack of audio are checked. The
panel and clip receipt bind all outputs. Keep everything under ignored
local storage.

For each candidate, explicitly decide unique shot made, unique shot missed,
unique shot outcome unknown, no shot, unresolved, or duplicate of another
unique reviewed attempt. A duplicate must link directly to a different
unique attempt; cycles, missing targets, and links to unresolved or
non-shot candidates fail. Do not count unknown as miss. The first/last
evidence frames are not necessarily release/contact. A single candidate can
show multiple real attempts; in that case review the given evidence and
mark unresolved if attribution is ambiguous. Optional self-reported review
seconds exclude breaks; do not equate a review session with a timing
comparison against full-game manual tally.

The reviewer can export drafts and restore them. Final requires a named
reviewer and all 12 decisions. The summary counts unique reviewed attempts
and separately counts duplicates, non-shots and unresolved proposals.
It creates **zero** team or player credits, points or automatic stats.
It is candidate adjudication, not an exhaustive shot recall benchmark.

    python -m evaluation.shot_adjudication prepare --queue <frozen-union> --queue-sha256 <pin> --source <approved-masked-source> --source-sha256 <pin> --first 5850 --last 14849 --out <new-local-dir>
    python -m evaluation.shot_adjudication summarize --panel <panel.json> --panel-sha256 <canonical-pin> --receipt-sha256 <file-pin> --review <final-review.json> --out <new-local-summary.json>
    python -m pytest -q tests/test_shot_adjudication.py

Local preparation: 12 clips, 2,295 frames (76.5 seconds of review footage),
exact 30 Hz timing, 1920×1080, no audio. Independent first/last-frame
RGB comparisons against the approved source: all 24 matched native
time, maximum mean absolute channel error 1.801/255. No human decisions
were created, and no original evidence, production files or held-out
protocol were edited. Synthetic tests cover scope, duplicate links,
uncertainty, invalid reference, receipt tampering and native clip timing.
