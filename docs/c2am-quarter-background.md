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
