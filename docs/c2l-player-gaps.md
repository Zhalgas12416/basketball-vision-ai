# C.2L | Five-sample player gaps

**Pass for offline interpolation on this masked cohort only. No production adoption.** The p95 error was 0.02641 m against withheld provider coordinates, below the 0.50 m gate. There were 72,914 disjoint windows (minimum 100), zero illegal bridges and zero reused player observations. Only 40 of 3,247 actual extrapolated runs had both the necessary short duration and running detected brackets.

## Frozen design

Use only [C.2K](c2k-court-audit.md) SkillCorner game 114243, input SHA-256 `1ab26abf1a557105283d24b06a089c3baed64433a97275e695691c726371c32f`. No ball test because zero ball samples were flagged detected. No event tables or inference.

Sort by player ID then frame, no randomization. Require seven finite detected xy observations on the same ID, team and period, all clock running with consecutive frames and 40 ms elapsed steps. Start at each segment's first sample, step seven and discard incomplete tails. Different players can share timestamps. The five interior samples span five missing ticks (0.20 s), with endpoints 0.24 s apart. Exclude gaps in actual records. An absent ID gives no evidence for inventing a player.

Both methods cover all 364,570 hidden positions. Causal hold uses only the left coordinate. Offline linear uses left + (right − left) × elapsed / endpoint duration, requiring up to 200 ms lookahead. This batches the linear position formula from geometry.trajectory, checked against reconstruct on irregular synthetic timestamps. No hidden coordinates enter predictions. Endpoint displacement divided by elapsed time defines speed bins for reporting only. No method choice or tuning by speed.

Of 770,230 player rows, exclude 133,644 extrapolated, 120,609 stopped detected and zero additional nonfinite running detections. The remaining 515,977 samples formed 1,868 segments and 504,928 possible overlapping starts. The disjoint selection used 510,398 samples including endpoints, leaving 5,579 tails.

## Euclidean errors in metres

|Unit|Method|Mean|Median|p90|p95|Max|Within 0.5 m|
|---|---|---:|---:|---:|---:|---:|---:|
|Position|Hold|0.23226|0.16296|0.53645|0.68671|1.89706|88.328%|
|Position|Linear|0.01026|0.00801|0.02094|0.02641|0.87599|99.9986%|
|Window mean|Hold|0.23226|0.18970|0.48438|0.56340|1.29522|91.074%|
|Window mean|Linear|0.01026|0.00843|0.02019|0.02492|0.54938|99.9986%|
|Window maximum|Hold|0.38670|0.31588|0.80691|0.93886|1.89706|70.670%|
|Window maximum|Linear|0.01372|0.01121|0.02683|0.03311|0.87599|99.9973%|

Linear minus hold on identical positions changes median by −0.15495 m and p95 by −0.66030 m. Taking differences first, paired error changes have median −0.15227 m and p95 −0.01437 m. Five positions in two windows exceeded 0.50 m under linear.

|Group|Windows|Hold p95 m|Linear p95 m|
|---|---:|---:|---:|
|Q1|18,304|0.6991|0.0272|
|Q2|18,777|0.6820|0.0266|
|Q3|17,654|0.7060|0.0252|
|Q4|18,179|0.6584|0.0265|
|Below 1 m/s|22,473|0.1621|0.0240|
|1 to below 3 m/s|34,808|0.4688|0.0278|
|At least 3 m/s|15,633|0.9502|0.0259|

Across 24 players (365–5,011 windows each), p95 ranged from 0.6241–0.7202 m for hold and 0.0228–0.0300 m for linear. Each player's p95 fell by 0.5990–0.6951 m. Local JSON reports all metrics per player, period and bin. These ranges describe within-game variability. Correlated teammates and one game cannot establish game-level uncertainty.

## Real provider runs

Count maximal consecutive extrapolated sequences for one ID/team/period with consecutive frames and 40 ms steps, including stopped play. Never split at a stop to manufacture shorter runs. Lengths in frames were median 23, p90 99, p95 131 and maximum 2,132. Of 3,247 runs, 180 lasted at most five frames, 1,012 of any length had finite running context with immediate detected endpoints and **40 met both conditions (1.23%)**. They represent 178 of 133,644 extrapolated samples (0.133%). No extrapolated sample was scored as truth.

Masked detected trajectories may already be smoothed by the provider. Real occlusion, identity confusion and missing records differ from controlled masking. Centimetre agreement cannot establish physical accuracy or the fraction of our detector misses recoverable.

## Reproduction

From the separate worktree with the verified sibling cache, choose unused output paths. Outputs are exclusive-create and ignored.

```powershell
python -m evaluation.player_gaps ../c2k/runs/c2k/audit-64my352m/court.parquet runs/c2l/first.json
python -m evaluation.player_gaps ../c2k/runs/c2k/audit-64my352m/court.parquet runs/c2l/second.json
python -m pytest -q tests/test_player_gaps.py tests/test_trajectory.py tests/test_court_audit.py tests/test_geometry.py tests/test_track_cache.py tests/test_basketball_events.py tests/test_possession_continuity.py tests/test_ball_player_association.py
```

Both outputs SHA-256 `415e2ecf1e9d4da7be128bc67a33261d9364d7480f7ed99cf71ef2a35c507d07`. 13 focused tests, 71 total passed plus 19 subtests.
