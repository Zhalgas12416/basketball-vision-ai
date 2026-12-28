# C.2AF | Targeted additional partial-ball Studio sessions

C.2AA–AC found all 46 approved partial positives missed at .35.
Original bbox oracle coverage was 35/46, but previous top-objectness
training selected positive anchors for just nine; adding 79 missing
anchors to the small head did not recover any, and prior deeper
training also recovered zero at normal confidence. The current
partial counts 29/14/3 are source-imbalanced. The existing exclusion
ledger has only three other partial rows (uncertain/secondary ball),
and 175 fully occluded rows are not positive labels. No new training
can be justified by relabeling occluded rows as visible.

Use annotations from the three approved development source sessions
to nominate **new, unlabeled native frame times**, not positives.
For previously certain partials choose offsets ±0.10 and ±0.25 s
where available on the native frame clock. For certain fully
occluded observations adjacent to a labeled visible/partial sample
within the same clip, nominate intermediate quarter/half/three-quarter
native frame positions. Exclude all existing annotation target
timestamps within that source and exact duplicates. Per source target
20, cap four per clip, minimum spacing 0.25 s, favor less-used clips
and partial-neighbor before transition, fixed SHA seed 5729.
Do not replace candidates after human labels.

| Development game | Candidate pool | Selected | Partial-neighbor | Transition | Clips |
|---|---:|---:|---:|---:|---:|
| 4 | 572 | 20 | 18 | 2 | 20 |
| 1 | 60 | 15 | 14 | 1 | 5 |
| 3 | 58 | 12 | 5 | 7 | 3 |

Source2 and source3 fall short under spacing/caps; do not rebalance
after reviewing outcomes. 47 unlabeled candidates, not 47 partials.
These are training-development candidate sessions, not fresh independent
game validation. All 28 referenced original clip identities verified
through native timestamp and pixel digest of a prior cached labeled
sample. Local links point to the exact original existing silent clips,
avoiding multi-gigabyte media copies. New separate sessions have no
labels; original annotations are untouched. User can play nearby
frames in Studio and mark the active game ball visible/partial,
occluded, absent or unresolved; any spare ball is not the active target.
A partial center/diameter is not an exact reviewed bounding box; a
separate box review would be required before incorporating positives
in any future training dataset.

The optional local launcher verifies the receipt and opens least
represented unfinished development game3 (12), then game1 (15), then
game4 (20) on subsequent launch. Complete one session, close, reopen
the launcher. No predictions are shown. No label or new inference
created by the developer. All 3 entry points opened read-only and
sample counts verified, six targeted tests passed.

    python -m evaluation.partial_transition_sessions prepare --manifest <manifest> --manifest-sha256 <pin> --labels <labels.csv> --studio <original-studio-folder> --out <new local folder>
    python -m evaluation.partial_transition_sessions summarize --folder <local-folder> --receipt-sha256 <pin> --out <new-local-summary>

Keep links, native timestamps and annotation JSON local, no source
media, labels, or weights committed. New dataset merge or model
training requires separate approval; frozen held-out protocol unchanged.
