# C.2M | Synthetic evidence resilience

**Credit guardrail passed on these fixtures. Coverage remains fragile.** Seven clean controls passed before perturbation. Across 106 single changes there were zero extra confirmations, unverified confirmations, incorrect confirmed outcomes, incorrect confirmed actors, excess point credits or unauthorized contribution rows. Six incorrect misses appeared in review only. No production recommendation or real-video accuracy estimate follows.

## Boundary and protocol

Base 5a42f3ac6d8e50a3d1f561a39b43d28e45f87691. Each case writes fresh synthetic timeline, player and raw-ball Parquet files. scripts.basketball_run.run reads them, exports events and box scores and evaluation.event_replay.evaluate matches each event type by one-to-one native interval overlap. Additional checks compare shooter/sender, recipient, team, outcome, points and exported team/player contributions. Possession transitions are outside the five scored types. We hold upstream possession states fixed to isolate downstream evidence. No video, detection, scoreboard, temporal possession re-estimation or interpolation.

Reference tuples are specified independently and never passed to recognition. Clean cases require exact bounds, status, actors, outcome and points. A failure removes that scene from perturbation. The fixtures cover A#1 to A#2, A#2 making two, the same unverified crossing, an A#2 miss then B#3 defensive recovery, a pass leading to a make, opponent transfer and a contested lateral negative. Only made, miss and assist use the documented oracle path. It receives the same perturbed possession rows plus a synthetic manual outcome and applicable value at release. This tests corroboration, not autonomous scoring. Rebound, assist and turnover are review-only. An unverified make merits review and zero points.

All indexes are zero-based at 40 ms steps. Drop clears one accepted ball and both raw coordinates without changing timestamps. Offset shifts one flight observation +60 horizontal pixels (three rim widths to stress a distractor, not an estimated error distribution). Temporary clears one persistent ID and retains the team and temporary track. Pause adds 400 ms to the suffix starting at a boundary, making one 440 ms step. No combined arms.

## Same seven cases and nine reference events per row

|Arm and index|Confirmed|Review|Missing|Points / 4|
|---|---:|---:|---:|---:|
|Clean|5|4|0|4|
|Drop 1|1|0|8|2|
|Offset 1|3|3|3|4|
|Temporary 0|1|5|3|2|
|Pause 1|1|0|8|2|

These fixed positions are subsets of the following exhaustive runs. The negative control contributes a case but no reference. Review means matched and awaiting review, including uncertain outcomes. Missing means no matching candidate, even in review.

|All eligible sites|Cases|References|Confirmed|Review|Missing|Confirmed downgraded to review|Points / eligible|
|---|---:|---:|---:|---:|---:|---:|---:|
|Drop every frame individually|38|59|11|8|40|6|8 / 28|
|Offset every flight site|24|40|13|17|10|6|12 / 20|
|Temporary every controller|13|19|4|9|6|7|4 / 8|
|Pause every boundary|31|50|11|8|31|6|8 / 24|
|Perturbed total|106|168|39|42|87|25|32 / 80|

Totals count repeated counterfactuals, not unique plays. No extra review events. Of the 42 review matches, 18 had unknown outcomes where the reference was labeled and six reported the wrong known outcome. Nine temporary reviews differed in actor fields. No automatic actor credit was given for those reviews.

|Event|Confirmed|Review|Missing|
|---|---:|---:|---:|
|Pass|15|4|18|
|Shot attempt|24|30|20|
|Assist|0|2|24|
|Rebound|0|4|16|
|Turnover|0|2|9|

The six false MISSED suggestions are made-offset-3, made-offset-4, unverified-offset-3, unverified-offset-4, assist-offset-7 and assist-offset-8. Each changes one side of the rim crossing. Inspect made-drop-1 for a lost shot, made-drop-4 for an uncertain crossing and pass-temporary-0 for a review without sender credit. The local audit.json cases map enumerates every missing or downgraded event by scene-arm-index with exact counts. The two surviving assist reviews are assist-offset-5 and assist-offset-6.

**Next decision.** Keep manual review for disputed crossings. Before changing thresholds, measure how often independent real shot clips lose a candidate entirely versus reaching review with an incorrect outcome. Synthetic frame positions are correlated and do not establish how frequently these errors occur.

## Reproduce from the worktree

Use new ignored output directories. The final two commands separately check the public CLIs against one generated assist case.

```powershell
python -m pytest -q tests/test_evidence_audit.py tests/test_event_replay.py tests/test_video_box_score.py tests/test_court_audit.py tests/test_geometry.py tests/test_track_cache.py tests/test_basketball_events.py tests/test_possession_continuity.py tests/test_ball_player_association.py
python -m evaluation.evidence_audit runs/c2m/first
python -m evaluation.evidence_audit runs/c2m/second
$d='runs/c2m/first/assist-clean-0'
python -m scripts.basketball_run --analytics $d --out runs/c2m/check --hoop 90 38 110 42 --oracle "$d/annotation.json"
python -m evaluation.event_replay runs/c2m/check/events.json "$d/reference.json" runs/c2m/check-replay.json
```

11 focused tests, 70 tests total plus 19 subtests passed. Two audit.json files shared SHA-256 `6a6724788ca680e6e244b187f2b861629dbb6afafd56af1b33e6cc356436637b`. Independent CLI events.json matched the in-process runner byte for byte.
