# C.2K | One-game court-coordinate feasibility check

**Decision.** Use this game for clock, missing-data and scoring checks. It cannot independently validate ball detection or event recognition. No provider events were used as predictions, no thresholds were fitted and no production code ran.

## Reproduce locally

Credit to [SkillCorner Open Data Basketball](https://github.com/SkillCorner/opendata-basketball/tree/4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66), MIT, copyright 2026 SkillCorner. Public, ungated. The pinned README lists the first game selected in advance, ACB 2025–26 game 114243. See the same revision's LICENSE, docs/PRIMER.md and docs/data_dictionary/{game_data,tracking_data,shots,free_throws}.md. No video or raw data is redistributed.

Place only the three files from data/matches/114243 in ignored runs/c2k with their original 114243_ prefixes. Use the actual 33,707,974-byte LFS object for tracking. SHA-256 pins in evaluation/court_audit.py are checked before parsing and emitted in summary.json.

```powershell
python -m evaluation.court_audit runs/c2k
python -m pytest -q tests/test_court_audit.py tests/test_geometry.py tests/test_track_cache.py tests/test_basketball_events.py tests/test_possession_continuity.py tests/test_ball_player_association.py
```

Python 3.12.14 and PyArrow 26.0.1 tested. Each run creates a new audit-* folder. Only use completed folders with summary.json. The reader streams gzip in 1,024-frame batches into court.parquet. Events stay separate except for checking frame links. All event table sizes are reported. Tests use synthetic records and existing non-inference fixtures.

## Measured on the publisher files

|Period|Rows|Empty|With ten players and ball|
|---|---:|---:|---:|
|1|31,856|13,134|18,722|
|2|35,346|16,115|19,231|
|3|40,874|21,636|19,238|
|4|38,794|18,962|19,832|
|Total|146,870|69,847|77,023|

- 0 through 149,537 inclusive minus 2,668 missing indices equals 146,870 Parquet rows. Period breaks skip 592, 2 and 2,074 indices respectively. No inserted rows. Every wallClock equals 40 ms times frameIdx at 25 Hz. Use elapsed differences, never array offsets. Countdown gameClock resets three times and never increases within periods. 86,878 stopped rows, 90,182 null shot clocks. Even 888 running rows have empty tracking. Empty lists and null balls provide no possession evidence.
- 770,230 player rows equal 636,586 detected plus 133,644 extrapolated. All 24 distinct IDs agree with team rosters and jersey strings. IDs are scoped to this game. Resolve publisher aliases separately before cross-game linkage. Duplicate frame participants and unknown IDs fail closed.
- All 77,023 available ball flags are 0.0 (extrapolated per dictionary), independently checked in the compressed text. Zero detected. Longest uninterrupted extrapolated stretch is 2,492 samples. This describes the delivered flag, not what a camera actually saw. Ball z ranges from −1.8203 to 5.8398 m with 3,453 negative samples despite the primer's positive-height description. Preserve them. Player z is always zero.
- Convert feet to metres and ft/s to m/s by multiplying by 0.3048. Mean provider predError in metres is 0.278 for detected players, 1.411 for extrapolated players and 0.563 for extrapolated balls. These are estimates, not measured residuals. Keep the source centre origin, x right and y up per tracking dictionary. The primer describes event offense toward negative x. Do not equate event and tracking axes without verifying attack direction. No rotation or projection applied.

## Score reconciliation

|Side|Shot rows|Missed fouled excluded|FGA|2PM|3PM|FTM/FTA|Computed|Published|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|BAXI Manresa (home)|77|7|70|22|8|15/19|83|83|
|Coviran Granada (away)|82|5|77|19|6|12/17|68|68|

Count 2 × 2PM + 3 × 3PM + FTM, retaining made fouled attempts. All 159 shot starts, 159 ends and 36 free throws linked by frame with matching period and elapsed milliseconds. The published score is used only after summing. Agreement checks arithmetic and joins on provider-derived events. It gives no estimate of event precision or recall.

## Interface boundary and one future test

adapters/track_cache.py holds image observations without court xyz or provider error fields. pipeline.player_positions projects bounding-box feet via geometry/court_homography.py. events/possession.py uses chest proximity and pixel box heights. events/basketball_events.py depends on image-space ball and hoop evidence and controller history. This court cache supplies none of those image measurements. Never invent pixels, project airborne z onto the floor, or infer possession from empty frames.

Future test only. Withhold five consecutive detected player samples inside contiguous same-ID, same-period running segments bracketed by detections. Compare timestamp-linear interpolation to withheld xy. Require at least 100 disjoint windows, p95 Euclidean error ≤0.50 m and zero bridges across breaks or missing IDs. This measures agreement with provider tracks only. The ball cannot support this test here.

## Regression evidence

51 tests passed with 19 subtests. Two independent CLI invocations produced byte-identical outputs in the tested environment. SHA-256 digests below are environment-specific.

- court.parquet `1ab26abf1a557105283d24b06a089c3baed64433a97275e695691c726371c32f`
- summary.json `3738629805ab8d7ff923a5c2cf171bf9950e6af3e9b6181a61ecdaf783d2541e`
