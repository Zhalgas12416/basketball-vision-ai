# C.2AM — one quarter-weight compromise, approved, no sweep

C2AL verified endpoints on exact identical 300 batches: mask 237/489 old
hits, 47.02% P, four partial; full 178/489 hits,86.83% P, no partials.
User explicitly approved one intermediate fit, same checkpoint and
complete training-only data, same schedule hash, same optimizer,
init scale16, seed, fixed .35/.42. Choose **0.25** of extra complete-positive
negative objectness term before fit: prefer the recall side while
retaining some background supervision. No other change. Exact linear
synthetic gradient equality required; both endpoint GPU gates passed.
One 300-update arm, 10-minute hard cap, sequential GPU and memory
guards, no other weight/threshold trials. Hold game4, no new video.
Exploratory exposed-development gate: >=200/489 old TP, >=80% precision
on old positives+20 verified backgrounds, >=4/29 original partial TP,
<=1/20 verified background alarms, and no deployment absent fresh games.
Stop regardless of outcome. No production change or private uploads.

## Completed single approved fit — no-go for joint gate

Five targeted tests passed. Initial schedule check failed before any fit
because Python tuples and JSON lists compare differently; canonical JSON
comparison fixed without changing samples or the pinned schedule.
Exact gradient interpolation check and exact parent schedule passed.
The one actual arm completed 300 updates in 35.844s, held evaluation
15.266s, peak reserved514MiB. No additional weights fitted.

| Fixed .35 evaluation, held Game 4 | Mask 0 | Quarter 0.25 | Full 1 |
|---|---:|---:|---:|
| Old hits out of 489 | 237 | 184 | 178 |
| Old visible hits /460 | 233 | 184 | 178 |
| Old partial hits /29 | 4 | 0 | 0 |
| FP on old + verified negative | 267 | 43 | 27 |
| Precision | 47.02% | 81.06% | 86.83% |
| Verified background alarms /20 | 15 | 0 | 1 |

Quarter recall37.63%, +57 old hits vs original native127/489;
six more correct than full but 16 more false positives, no partials.
At .42, 174 hits/36 FP (82.86% precision), zero verified background
alarms, zero partials. New held positives2/18, new partial0/6.
Precision and absence gates pass; >=200 hit and partial gate fail.
**No adoption, no more weighting or threshold sweeps on this cohort.**
The weight interpolation is a small trade-off, not the missing partial-ball
solution. Further work needs independent source evidence and better
complete-positive partial coverage. Source-separated test Game4 is
exposed development, not a fresh game.

Local report SHA
`013718d32ce542191ae682b256e4f5f337dbd3a412627abe1b7fe66d7d4aea8e`.
Weights and images remain local; main unchanged.
