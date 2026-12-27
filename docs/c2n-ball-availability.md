# C.2N | Observed-ball availability

**No-go. Stop here.** The failure is shared by the three checked games. Including [C.2K](c2k-court-audit.md) game 114243 (0/77,023), zero of 232,040 supplied ball locations carried a detected flag. This cannot establish a release-wide cause or characterize the seven unchecked games.

Source and credit: [SkillCorner Open Data Basketball](https://github.com/SkillCorner/opendata-basketball/tree/4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66), MIT, copyright 2026 SkillCorner. Public data/matches/{id}/{id}_game_data.json and tracking_data.jsonl.gz with the same ID prefix. Exact metadata and LFS SHA-256 pins in evaluation/ball_availability.py. The two preselected Liga ACB games are reverse fixtures between Casademont Zaragoza and Leche Rio Breogan. No events or video. Tracking downloads totaled 67,595,952 bytes.

|Metric|114234, 2025-10-18|191313, 2026-05-29|
|---|---:|---:|
|LFS bytes|31,697,559|35,898,393|
|Supplied frames|158,923|143,045|
|Ball empty|86,791|60,160|
|Ball present, all extrapolated|72,132|82,885|
|Observed / malformed flags|0 / 0|0 / 0|
|Negative ball z retained|3,280|6,408|
|Extrapolated runs|103|132|
|Length median / p95 / max in frames|512 / 1931.5 / 2979|444 / 1670.35 / 2831|
|Player detected / total|596,990 / 721,320|657,126 / 828,850|
|Clock stopped rows|98,922|81,031|
|Period changes / frame gaps / elapsed gaps|3 / 3 / 3|3 / 3 / 3|
|Missing indices / elapsed mismatch vs 40 ms per index|2,651 / 0|11 / 0|

Per docs/data_dictionary/tracking_data.md, numeric isDetected 1 means detected and 0 means extrapolated. Empty ball objects are missing records, never verified visual absence. The C.2K parser checks finite xyz and roster IDs. Runs break on flag change, empty or malformed records, period changes, skipped indices or elapsed steps other than 40 ms. Run census includes stopped clocks. Neither game has observed runs, so their length percentiles are undefined. Neither has an extrapolated run with immediate detected endpoints and continuous running clock.

Frozen eligibility per game requires at least 200 finite detected locations and 100 disjoint seven-detection windows (two endpoints and five interior samples) with continuous running clocks. Both games have zero qualifying windows even allowing overlap. No masking or interpolation performed. Even eligibility would establish only provider proxy support.

## Offline reproduction

Use unused output paths in the ignored local directory.

```powershell
python -m pytest -q tests/test_ball_availability.py tests/test_court_audit.py tests/test_player_gaps.py tests/test_evidence_audit.py
python -m evaluation.ball_availability runs/c2n runs/c2n/first.json
python -m evaluation.ball_availability runs/c2n runs/c2n/second.json
```

41 tests passed including nine focused tests. Both JSON outputs SHA-256 `13b1e5e7bcf5b033e3d7ab5bd8872593ffe17b8eaa22b56c505514b23a008089`.
