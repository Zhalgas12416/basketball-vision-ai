# Game-specific team discovery

Run from the project root with the existing Python 3.12 environment. Each output directory must be new.

```powershell
& .\.venv\Scripts\python.exe -m scripts.team_run runs/game_eval/team_frames.csv --labels runs/game_eval/team_labels.csv --out runs/teams_replay --benchmark --render
& .\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

For another game provide a CSV with clip_id,frame_id,timestamp_s,image,calibration.
Images are native RGB sources relative to the manifest. Flag initial representative samples with 1, later frames with 0.
Use presentation times in seconds, chronological frame numbers and distinct clip IDs for new games.
Pass --tracks PATH for existing tracker Parquet observations. Otherwise each image requires its .proposals.json tiles cache.
Labels are optional. Supply clip_id,frame_id,x1,y1,x2,y2,truth and optional subject,visibility,orientation,lighting,blur,uncertainty.
Keep manifests, labels and all outputs private under runs/. Label teams consistently across the recording.
No labels are used for prediction. Evaluation matches players first, then known nonplayers, one to one at IoU 0.5.

Without --benchmark only the requested policy runs. Use --baseline for the original retrospective HSV clustering,
--policy region=skin for skin exclusion, or --policy histogram_BC for histogram distance. The main identification and tracking defaults remain unchanged.
The opt-in candidate uses adaptive native crops, circular HSV, one median per calibration track and a diagonal Gaussian mixture.
A is anchored to the darker kit for this clip. This convention cannot infer a club name.
Relative distance gives a score for A of dB/(dA+dB). Evidence decays using timestamps and expires after gaps.
Low margins abstain. The active-player gate runs independently before team fitting. Optional refresh requires
support on both sides and aligns new centres to prevent swaps. Review configs/team_classification.py for settings.

## Local replay findings

52 cached frames across two recordings, 1,003 proposals after association, 118 of 126 later player references matched.
Prototypes use flagged frames only. Calibration ends at 50 s and 11.867 s. Early replay and calibration outputs
are retrospective. A single first sample per game gave 107 correct combined versus 108 with full calibration.
This does not establish a safe minimum initialization time. The legacy method uses the whole clip.

| Policy | Correct / 118 | Wrong | Abstain | Known nonplayers assigned / 84 |
|---|---:|---:|---:|---:|
| Legacy fixed names | 23 | 47 | 48 | 35 |
| Legacy best global swap per clip, evaluation only | 68 | 2 | 48 | 35 |
| Adaptive candidate | 108 | 6 | 4 | 20 |
| Skin exclusion with fixed torso | 115 | 2 | 1 | 17 |
| Histogram with Bhattacharyya distance | 106 | 0 | 12 | 8 |

The candidate got 78/88 on the broadcast and 30/30 on the original. All six wrong calls were B classified as A.
Raw observations had two short-gap switches and seven errors. Decay reduced these to zero and six.
Refresh gave no additional correct calls. Removing the active gate gained one correct call while assigning
all 84 known nonplayers. Eligible clean torso observations fell from 407 ungated to 196 gated. Actual OCR savings are unmeasured.
The separate manual-box oracle uses reference identities where available and bypasses the gate.
It got 109/126 versus 49/126 legacy. The sample composition and fitted centres change, so this is no formal ceiling.

Skin exclusion led on correct count. Histogram distance abstained more and admitted fewer nonplayers.
Validate both on new games before choosing a default. The two alternatives were selected after comparing 39 policies.
Lighting, players and camera conditions overlap within each temporal split. Partial labels leave many detections unscored.
The candidate's person bootstrap covers only 76 observations of 16 identified people (93.4%, 95% interval 85.1–100%).
It cannot estimate uncertainty across games. Scores are uncalibrated (candidate ECE 0.153).
Synthetic near-identical kits triggered abstention. Hue shift reduced correct calls to 44/64.
A mascot in team colours still fooled the classifier. Synthetic outcomes do not establish real performance.

The video holds each sampled frame for one second. Diagnostic plots include all phases.
Use team_metrics.json for later-only results, initialization, synthetic and oracle measurements.
The comparison frontier uses accuracy, coverage and single-run feature plus classification time without shared preprocessing.
Timings can vary. The 19.8 s CPU replay including rendering peaked at 317 MiB process RAM.
No GPU model ran. Mask extraction accepts existing RLE masks but these caches lacked them.
SAM cost, learned embeddings, unseen games, full-rate continuous video and actual VLM calls remain unvalidated.

## Referee gates on detector proposals

Run the cache and replay commands from the repository root. Use the local E-BARD detection archive, the original E-BARD crop cohort JSON, and the two frozen role policies. The original cohort JSON supplies the eight development games and excludes their labeled calibration frames. The cache defines the 16 calibration and 36 final games using the same split as the annotated-box experiment.

```powershell
	$p = '.\.venv\Scripts\python.exe'
	& $p -B -m evaluation.role_detector_cache infer $archive --cohort $cohort --out $cache
	& $p -B -m evaluation.role_detector_cache features $archive --cohort $cohort --out $cache --splits development calibration
	& $p -B -m evaluation.role_detector_replay select --development "$cache/development.jsonl" --calibration "$cache/calibration.jsonl" --policy $policy --guard $guard --out $selection
	& $p -B -m evaluation.role_detector_cache features $archive --cohort $cohort --out $cache --splits final
	& $p -B -m evaluation.role_detector_replay replay --final "$cache/final.jsonl" --policy $policy --guard $guard --frozen "$selection/frozen.json" --out $results
```

Use new output directories. Point `$guard` at the annotated-box guard and `$policy` at the same policy without that guard. Use the pinned OpenCV Zoo weights from `main.py fetch-yolox` if the weights are missing. The cache records detector settings and file checksums.

YOLOX runs on the native frame through the repository's full-frame adapter. The evaluator matches proposals to independent player and referee boxes one to one at an IoU of at least 0.50. The matching maximizes the number of matches first and total IoU second. Unmatched proposals have unknown roles. Annotated people with missed detections count against recall. The replay reports role eligibility before team assignment. Sparse frames provide no continuous motion or calibrated court coordinates.

Selection uses leave-one-game-out scores on the eight development games and full development fits on calibration. A candidate must retain every player accepted by the incumbent in both cohorts with a score margin of 0.02 and reject at least one more referee in calibration. Among eligible candidates, the script ranks calibration rejection first and development rejection second. It records the model and threshold before final replay. Read `changed_rows.json` for each changed proposal and `result.json` for the confusion counts and per-game results.

When the texture forest clears the final player-retention check and removes extra referees, the replay writes an opt-in `guarded_policy.json`. Use it with `scripts/team_policy_run.py MANIFEST --policy POLICY --out DIRECTORY`. The forest runs after team prototype fitting and temporal voting. It can withhold a team label using role features and crop texture. Keep the experimental policy file and replay outputs local.

## Off-court role ablation

Use the five local development games to select an independent post-assignment veto for bench, spectator, and other off-court roles. The historical validation and test splits are read only by the replay command. Pair labels and the audit pass use AI visual review. Keep their counts distinct from human-verified labels.

```powershell
	& .\.venv\Scripts\python.exe -B -m evaluation.role_offcourt_select --policy $policy --out $selection
	& .\.venv\Scripts\python.exe -B -m evaluation.role_offcourt_replay --policy $policy --detector-policy $detectorGuard --frozen "$selection/frozen.json" --out $results
```

The selector preserves every team-assigned player observation on development, with role scores computed on games excluded from each fit. The replay applies the frozen candidate after the detector-trained referee guard. It records player and nonplayer counts by role, exact changed rows, fixed and aligned team-label losses, and second-pass label agreement. This is an evaluation command. It does not enable the additional veto in the team policy.

## Delayed team calibration

Set `retry_calibration` to `true` in the policy object to opt in on a role-gated `supported_pair` policy. The retry only runs when the original fit fails. It checks at most four later frame timestamps using the same role eligibility rule and one median per track. It requires sufficiently separated prototypes with at least two supporting tracks for each prototype in a common frame. It preserves the output through the fitting frame and initializes fresh temporal team evidence on later frames.

Replay the frozen calibration experiment with the previously validated detector referee guard. Use the local frozen selection JSON and a new output directory.

```powershell
	& .\.venv\Scripts\python.exe -B -m evaluation.team_calibration_retry --policy $detectorGuard --frozen $frozenCalibration --out $results
```

The replay exports the opt-in policy, exact changed rows, and per-game counts for both historical splits. Use the exported policy with `scripts/team_policy_run.py`. Check the first assignment time in seconds alongside coverage. Four sampled timestamps can span many seconds in a sparse replay. The existing initialization path still uses the flagged calibration observations offline when that fit succeeds.

## Team and role evaluation on the same E-BARD detector boxes

Use the frozen YOLOX feature cache, the two E-BARD archives, and the validated detector referee policy.

```powershell
	& .\.venv\Scripts\python.exe -B -m evaluation.team_detector_replay $archive $teamCrops "$cache/final.jsonl" $detectorGuard $results
```

The evaluator verifies each cached native annotation, then sorts by numeric source frame within game. It uses the first two numbered cached frames for team calibration and scores later frames. IDs are local to each frame, and timestamps are ordinal indices. This evaluates frame ordering and team grouping. It cannot measure track continuity or recovery time in seconds.

Publisher team crop labels join to player boxes by RGB similarity and crop dimensions. The join excludes uncertain or duplicate candidates and runs independently of detector and team predictions. A proposal inherits a reference label only through the existing one-to-one detector match. Unmatched proposals retain unknown roles. The report includes publisher-named and game-aligned correctness, missed detections, assigned players, assigned referees, and exact proposal changes for the forest and calibration retry.

## Supplemental detections and fixed team prototypes

The expansion benchmark compares lower-confidence full-frame proposals and two overlapping half-frame views. Both append boxes to the cached detector output. The benchmark suppresses duplicate supplements and keeps the original detector boxes and predictions. It fits team prototypes on the original proposals and scores supplements against those prototypes. All proposals are matched one to one to the same independent references. Recovered boxes can remain unassigned when role or team evidence is weak.

Run the expansion cache and paired replay on development and calibration, passing each split's verified feature cache. Use fresh directories.

```powershell
	& .\.venv\Scripts\python.exe -B -m evaluation.role_detector_expansion "$cache/development.jsonl" $archive $developmentExpansion
	& .\.venv\Scripts\python.exe -B -m evaluation.role_detector_expansion "$cache/calibration.jsonl" $archive $calibrationExpansion
	& .\.venv\Scripts\python.exe -B -m evaluation.team_detector_rescue replay $archive $teamCrops "$cache/development.jsonl" $developmentExpansion $detectorGuard $development
	& .\.venv\Scripts\python.exe -B -m evaluation.team_detector_rescue replay $archive $teamCrops "$cache/calibration.jsonl" $calibrationExpansion $detectorGuard $calibration
	& .\.venv\Scripts\python.exe -B -m evaluation.team_detector_rescue choose "$development/trials.json" "$calibration/trials.json" $frozen
```

Use `--mode lower_score` with `choose` to freeze the competing full-frame result under the same constraints. If selection emits a frozen file, use its `candidate.mode` for the final expansion cache. Pass the frozen file on final replay.

```powershell
	& .\.venv\Scripts\python.exe -B -m evaluation.role_detector_expansion "$cache/final.jsonl" $archive $finalExpansion --modes $expansionMode
	& .\.venv\Scripts\python.exe -B -m evaluation.team_detector_rescue replay $archive $teamCrops "$cache/final.jsonl" $finalExpansion $detectorGuard $final --frozen $frozen
```

Selection requires a positive correct-assignment gain on calibration. Across development and calibration it protects each matched and assigned player observation and each correct player assignment, and allows zero new referee team labels. The replay reports raw detector matches separately from new team labels. Labels on unmatched proposals have unknown roles. This experiment evaluates supplemental detections offline and does not change runtime detection settings.

## Weak detector boxes on continuous footage

Use the annotated local interval to compare full-frame detections, weak boxes allowed only to continue existing track IDs, and weak boxes allowed to start tracks. All conditions use the same cached forward pass, native coordinates, and video presentation times.

```powershell
	& .\.venv\Scripts\python.exe -B -m evaluation.continuous_detector_replay cache $video 580 710 $proposals
	& .\.venv\Scripts\python.exe -B -m evaluation.continuous_detector_replay replay $video $proposals data/annotations/recovery_people.csv $results
```

The replay records observation matches, changes in track ID across matched observations, track IDs shared by labeled subjects, and the number of tracks emitted. Values are for the annotated players in the requested interval. The references do not cover every visible person, so the number of unmatched tracks cannot establish false-positive or referee-rejection rates.

## Frozen role gates on continuous tracks

Use the original quality replay and its original identity mapping for the track-ID-based referee intervals. The evaluator independently matches visible and partially visible player boxes to the same tracks. It replays the role gates once with measured motion and once with the motion cue withheld. The score excludes other unlabeled tracks from player and referee counts.

```powershell
	& .\.venv\Scripts\python.exe -B -m evaluation.continuous_role_replay $video runs/quality_replay_01 data/annotations/court_02_roles.csv data/annotations/recovery_people.csv $detectorGuard 416 1015 $results
```

The referee intervals label observations on the original tracks. They do not count referees missing from the tracker. The experiment measures role eligibility on a continuous historical recording and leaves team and identity decisions out of the replay.

### Public SHOT player retention pilot

The [SHOT dataset card](https://huggingface.co/datasets/muyu111/basketball) documents the video, keyframe, and XML layout. Use the pinned dataset revision recorded in the cohort manifest. Download each selected MP4 and its `keyframes` and `labels` folders. Verify the keyframes before scoring.

```powershell
	& .\.venv\Scripts\python.exe -B -m evaluation.shot_keyframe_labels $sample $verified
	& .\.venv\Scripts\python.exe -B -m evaluation.continuous_detector_replay cache $video 0 $lastFrame $proposals
	& .\.venv\Scripts\python.exe -B -m evaluation.continuous_detector_replay replay $video $proposals "$verified/references.csv" $results
```

The exporter checks each keyframe against the decoded video and clips boxes that extend beyond the image. The XML labels identify offensive and defensive players on selected frames. They do not identify referees, spectators, or bench personnel. Use the pilot for held-out player retention evidence and treat the number of emitted track IDs as workload evidence.

### Team assignment with SHOT tracking alternatives

Place each verified reference export in a `verified-final` folder inside its SHOT sample directory. Put the frozen full-frame and weak proposal cache at `proposals.json` in the same sample. Pass the parent directory with the cohort's `frozen.json`.

```powershell
	& .\.venv\Scripts\python.exe -B -m evaluation.shot_team_replay $shotCohort $detectorGuard $results
```

Two annotated frame indices select calibration, using strong detections only. Their labels are excluded from scoring. The replay uses the baseline's per-clip A/B alignment to compare exact gained and lost assignments. It reports both prototypes fitted on each tracker output and prototypes held fixed to the full-frame tracker. The append-only diagnostic keeps every original row and uses the weak continuation replay to score only additional boxes. It is a per-frame evaluation condition. Its track IDs are not a unified timeline.

### Retrying the full-frame calibration

The SHOT team replay also applies the existing frozen calibration retry to full-frame proposals. It records the first assignment time and requires every original observation and decision to survive in initialized games. The combined diagnostic uses the retry only when full-frame calibration fails. When the original fit succeeds it uses the original decisions plus weak continuations. These are evaluation conditions and do not change the production policy.

## External COCO role check

The [public basketball COCO export](https://huggingface.co/datasets/koppolusameer/basketball-coco-20260416) contains a test split of frame images and a COCO annotation file. Use revision `92dea3042e1ec707be5b0d4f7ac474a2b3142934`. Pass the local test directory containing `_annotations.coco.json` and the original images.

```powershell
	& .\.venv\Scripts\python.exe -B -m evaluation.coco_role_replay $cocoTest $detectorGuard $results
```

Player action categories count as players. The evaluator matches YOLOX proposals to independent boxes and applies the frozen role gates, with no motion cue on still frames. It records all misses and leaves unmatched proposals with unknown roles. Images from the same named game are correlated, even across the publisher's assigned partitions.

## Continuous experimental pipeline and identity handoff

Use the locally generated `team-role-calibration-retry.json` from the detector guard and calibration replay as the policy file. The runner uses one CPU full-frame detector pass and one frame-local feature extraction pass. It emits native tracks and a separate team timeline. Existing production commands keep their defaults.

```powershell
	& .\.venv\Scripts\python.exe -B -m scripts.experimental_pipeline $video $policy $results --start 7 --end 12 --calibration-seconds 0.8 --jerseys --render
```

Use a new result directory. The calibration window is measured from the first selected frame. The exported team labels in that window are calibration evidence. They can use the whole calibration window. The MP4 preview uses a constant frame rate based on the median frame interval. The Parquet files retain the original presentation times.

`tracks.parquet` preserves detector observations and temporary track IDs. `frames.parquet` stores frame indices, presentation times and native dimensions. `team_timeline.parquet` carries team decisions, prototype evidence and abstention reasons on the same track rows. With `--jerseys`, the existing CPU template reader and conflict-aware resolver add jersey evidence, a forward vote result in `live_id`, and the separate retrospective `player_id`. Unknown or unsupported identities retain their temporary track IDs. The selected team labels are preserved when adding identity fields. Read `summary.json` for the vote and conflict audit. The CPU reader targets readable bright digits on dark kits, so low identity coverage is expected on unfamiliar uniforms.

### Offline jersey votes across a short gap

Add `--jerseys --bridge-jersey-gaps` to the experimental pipeline to test the offline vote bridge. Two fragments must share a temporary track ID, agree on independently sampled jersey reads and team evidence, and satisfy the existing motion gate. A plausible competing track blocks the join unless both fragments are observed separately from it and it stays continuous through the gap. The resolver retains its normal vote minimum. The bridge only supplements unresolved offline identities on rows with a matching assigned team. Every original live identity stays intact.

This option is experimental. The existing short local case tests one 0.25-second gap. It does not establish cross-game identity accuracy or safe recovery at longer gaps.
