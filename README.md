# basketball-vision-ai

Review basketball clips from a fixed camera. The pipeline tracks people and the ball, projects feet onto a calibrated floor plane and estimates team colours and player control. An optional offline pass reads jerseys and links player IDs within a clip. Cross-game identities, shot outcomes and verified box scores are future work.

## Reproduce the multi-game benchmark

From the repository root with dependencies installed, run

```powershell
python main.py evaluate
```

The default experiment uses `configs/multigame.json`. If the private archive
moved, copy this config locally, edit the root and output paths and pass
`--config path/to/copy.json`. The archive, policy and YOLOX weights must
already exist locally. The command checks input hashes before inference.

This regression replays frozen E-BARD proposals and reruns YOLOX on COCO
images with the same pinned policy artifact. It excludes the first two
E-BARD frames per game from scoring and checks that the development,
calibration and final game lists are disjoint. Both datasets have been
inspected before. COCO games overlap the publisher's training or validation
splits. These samples cannot establish unseen-game performance or ID continuity.

Each run creates a fresh folder under `runs/multigame/`. Read `metrics.json`
for pooled counts, `per_game.csv` for individual games and `environment.json`
for revision and package versions. Only runs with `complete.json` passed.
The regression compares the selected detector guard's per-game counts against
the archived 36-game E-BARD and three-game COCO evaluations. A mismatch
returns a nonzero exit code and leaves both reports available for inspection.
Keep the original lock unchanged when investigating differences.

Aligned scores allow swapping team A and B per game using the scored labels.
They measure grouping quality. Fixed recall uses literal labels. Matched
player retention excludes detector misses while player recall includes them.
Referee rejection is measured only on matched officials.

Standalone runners moved to `scripts/`. For example, use
`python -m scripts.team_run` in place of `python team_run.py`.
The existing video CLI remains available.

## Run the offline demo

Use Python 3.12. From the repository root in Windows PowerShell, create an environment once, then run the tests and demo.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m unittest discover
& $python main.py demo --out runs/demo-01
```

On Linux or macOS, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` in place of `& $python`. Open `runs/demo-01/review.html` locally. It contains a synthetic court with moving patches and known ball boxes. Use a fresh output directory for each experiment.

## Calibrate a fixed view

1. Put the video in `data/raw_clips/`. The [recording notes](data/README.md) describe the first trial.
2. Extract a full-resolution reference. The command records the actual frame ID, time and dimensions alongside the PNG.

```powershell
$video = "data/raw_clips/training recording 2.mov"
& $python main.py reference $video --at 7 --out runs/reference-01
```

3. Open [mark_court.html](visualization/mark_court.html) from disk. Load the PNG. Enter a clip ID, the frame ID and timestamp from `reference.json`. Choose a floor coordinate system and dimensions. Pixel coordinates start at the upper left. The inset draws positive X right and positive Y up.
4. Mark at least four well-spaced floor intersections with known coordinates. For the minimal four, no three should lie on a line. Reserve independent check points when possible. A four-point fit can have zero training error even if the marks are inaccurate.
5. Save the landmarks JSON in `data/annotations/`. For manual initialization, switch to player boxes and export a separate seeds JSON. Use the actual downloaded filenames below.

```powershell
$marks = "data/annotations/court_02_landmarks.json"
$seeds = "data/annotations/court_02_seeds.json"
& $python main.py calibrate runs/reference-01/reference.png $marks --out runs/fit-01
```

Inspect the projected lines in `overlay.png`. The optional `region` field records the rectangle covered by the marks within a larger map. Outside positions are extrapolated. In our recording the key spans one lane width and one lane depth on a normalized grid. These units cannot establish physical speed or shot distance. Recalibrate after camera movement.

## Compare trackers on the same interval

Each command starts at the landmark frame and stops before the specified end time. The CPU options use OpenCV locally. The explicit download fetches [OpenCV Zoo YOLOX-S](https://huggingface.co/opencv/object_detection_yolox) and checks the pinned SHA-256 before loading. No footage is uploaded.

```powershell
& $python main.py track $video $marks $seeds --tracker template --min-score 0.58 --end 17 --out runs/template-01
& $python main.py track $video $marks $seeds --tracker flow --end 17 --out runs/flow-01
& $python main.py fetch-yolox
& $python main.py track $video $marks --tracker yolox --end 17 --out runs/automatic-01
```

| Tracker | Input | Limits |
|---|---|---|
| template | First-frame boxes | Matches fixed patches. A failed match retires the ID. |
| flow | First-frame boxes, at least 12 pixels per side | Tracks torso features and uses jersey colour to limit drift. Keep every frame. Feet can drift when scale changes. |
| yolox | Local COCO weights | Associates person detections in two confidence passes. Officials and spectators may be included. Sports-ball predictions require review. |
| sam | Local SAM 3.1 checkpoint and GPU dependencies | Runs person, basketball and basketball hoop prompts sequentially. Player association links temporary IDs across chunks. |

### Review player continuity

The tracking CLI assigns temporary D IDs. For each active track, it moves a filtered box by velocity times elapsed presentation time. It gates pairs by travel, size and prediction error. The rectangular Hungarian algorithm then minimizes the sum of matching costs across the frame. A track can also pay a fixed cost to remain unmatched. The ordinary cost is `1 - IoU + centre_error / height + 0.5 * abs(log(height_ratio)) + 0.5 * elapsed_seconds`. A plausible match with the same chunk-local SAM ID gets zero cost. Filtered states are for association only. Output boxes and masks stay at the measured coordinates.

YOLOX uses `--person-score` (default 0.5) to start tracks. Detections down to 0.2 can continue unmatched tracks with at least 0.25 predicted IoU within 0.2 s. Weak detections cannot renew a track indefinitely. Both trackers expire IDs after `--player-gap` seconds since a strong detection (default 0.4). Missing players produce no synthetic observations. This short-term association can still swap IDs when players overlap, especially in similar uniforms.

Reassign IDs from an existing YOLOX or SAM run without loading weights or decoding footage.

```powershell
& $python main.py retrack runs/automatic-01 --player-gap 0.4 --out runs/retrack-01
& $python main.py retrack runs/automatic-01 --appearance --out runs/appearance-01
```

The replay holds stored detections fixed, including weak boxes already accepted. It cannot recover discarded candidates or reconstruct SAM's original chunk IDs after reassignment. Recheck any ID-based exclusions after changing tracks. In `review.html`, choose an ID under **Focus** to jump to its first preview and inspect its one-second foot trail. A gap in preview samples breaks the trail. Track counts alone cannot establish identity accuracy.

#### Optional jersey matching

Add `--appearance` to `track` with YOLOX or SAM to use every processed RGB frame. With `retrack`, only the saved JPEG previews provide colour. Original pixel boxes and masks are mapped onto each preview. The other frames use the ordinary motion and SAM costs. This runs on CPU and needs no extra weights.

1. Sample the central torso inside the SAM mask when available. Skip tiny, blurry or heavily overlapping crops. Each track retains its last seven clean samples from strong detections.
2. Compute the component medians of `(S cos(2πH), S sin(2πH), V)` for normalized HSV pixels. Multiply the first two medians by the third to reduce hue noise on dark kits. Once a track has two samples, compare the new vector with the component median of its history using Euclidean distance `d`.
3. Before Hungarian assignment, add `1.70 × clip((d − 0.12) / (0.40 − 0.12), 0, 1)` to geometrically plausible pairs, including a repeated SAM ID. A large conflict can exceed the 1.65 miss cost and start a new track. Matching colours cannot override the motion gates.

The `PLAYER_KIT_*` settings in `configs/config.py` are provisional. Check `settings.association.appearance` in `summary.json` for image coverage and clean samples. `rejected_pairs` counts candidate matches pushed above the miss threshold. A single detection may have several candidates. Check crossings visually, especially after a lighting change or between teammates in matching uniforms.

An optional `--ball-model weights/ball.onnx` runs a specialist on frames without an accepted ball. Use a raw YOLOv8 detection export with one output of shape `(1, 4+C, N)`, no built-in NMS, an RGB square input and strides 8, 16 and 32. Set `--ball-size` and `--ball-class` to match the export. The defaults are 640 and 0. Missing observations have null boxes. The ball stays in image space.

For a fixed view you can also use `--ball-roi U1 V1 U2 V2` to run YOLOX-S on a smaller area when no ball was accepted. Pick a rectangle in original pixel coordinates. This preserves more small-object detail inside the crop. Anything beyond its edges is invisible to this pass. Use `--ball-threshold` to change the default 0.35 gate. A returned box is a candidate until inspected.

### Fixed-camera ball fallback and measurement

For a dark orange ball at a fairly constant apparent size, try the CPU color filter. It needs no weights. Adjust the rectangle and diameter to the original video resolution. This example uses a 640 by 640 crop and a 32-pixel ball.

```powershell
& $python main.py track $video $marks $seeds --tracker flow --end 17 --ball-color-roi 1130 252 1770 892 --ball-diameter 32 --out runs/color-01
& $python main.py evaluate-ball runs/color-01/tracks.parquet data/annotations/court_02_ball.csv --tolerance-px 16
```

The filter rescales the crop to a 16-pixel ball. It scores each location by the mean orange response in a disk minus 0.8 times the mean in a surrounding ring. A new location requires at least 0.56. For up to 60 ms after a detection, a nearby peak can pass at 0.35. The search radius in ball diameters is 0.5 + 24 times the elapsed seconds. Raising `--ball-threshold` also raises the minimum for acquisition. These scores measure color contrast. They are uncalibrated and differ from model confidence scores. See `configs/config.py` for the defaults.

The detector leaves gaps when evidence is weak. Motion blur, hands, similar clothing, lighting changes and crop boundaries can all cause errors. A returned box uses the configured diameter. Never infer possession solely from these boxes.

The [basketball-trained YOLOX-M export](https://huggingface.co/ortizeg/basketball-yolox-m-640) runs on CPU. The download command pins the revision and verifies its SHA-256. Use `--specialist-roi` alone to run it on primary gaps. Add `--ball-color-roi` to try the color filter first. The network runs only on remaining gaps. It accepts class 0 (ball), using objectness times class score. The separate ball-in-basket class is excluded. The highest qualifying box is mapped back from the padded 640 × 640 input to the original frame. Both fallbacks use the same Parquet source tag. The summary records specialist calls and boxes separately.

```powershell
$labels = "data/annotations/court_02_ball.csv"
& $python main.py fetch-basketball
& $python main.py track $video $marks $seeds --tracker flow --end 17 --ball-color-roi 1130 252 1770 892 --specialist-roi 1130 252 1770 892 --ball-labels $labels --tolerance-px 16 --out runs/color-specialist-01
```

To compare two runs, label the same original frame IDs in a private CSV. Record the centre in full-resolution pixels. Leave both coordinates empty only for confirmed absence. Omit ambiguous frames entirely. Example with invented data:

```csv
clip_id,frame_id,u,v
example,416,1200,780
example,428,,
```

The evaluator checks one cached ball row per label, including explicit gaps. A hit has Euclidean centre error at or below the tolerance. Visible labels with no box are missing. Larger errors are misplaced. Median error includes all boxes on visible labels. Only confirmed absences count towards false alarms. Frame coverage alone cannot measure localization quality. Keep a separate interval for evaluation after tuning.

### Dynamic ball cropping

Add `--dynamic-ball` to make the initial rectangle follow accepted ball detections. Keep the flag off for the fixed baseline. Use the same starting rectangle for all enabled crop detectors. The color filter and basketball YOLOX-M both follow the window. SAM uses it only for the basketball prompt. A SAM run with `--specialist-roi` alone can use that rectangle to initialize both detectors. Generic `--ball-roi` and `--ball-model` are incompatible with dynamic mode.

```powershell
& $python main.py track $video $marks $seeds --tracker flow --end 17 --dynamic-ball --ball-color-roi 1130 252 1770 892 --specialist-roi 1130 252 1770 892 --ball-labels $labels --out runs/moving-01
```

All coordinates are original pixel edges. The last two accepted box centres give velocity in pixels per second, using the difference between presentation timestamps. The forecast adds velocity times elapsed time to the last centre. The default speed cap is 1600 px/s and the forecast stops at 0.2 s or one third of the crop span per axis. The controller holds the window while the forecast stays inside its central half, then recentres and clips the origin to preserve the input size. Tune the motion settings in `configs/config.py` for your resolution.

CPU detectors update every frame. SAM forecasts one window per frame from information available before each chunk. Shorter chunks provide faster feedback and more ID resets. After 0.75 s without a measurement, search alternates between the initial rectangle and overlapping tiles, one per CPU frame or SAM chunk. A long gap resets velocity on reacquisition. Forecasts never produce ball boxes. A wrong detection can steer the next search away from the play.

For a fixed camera, dynamic SAM checks each basketball candidate against the same pixel rectangle in the first source frame. It rejects candidates with a mean absolute RGB difference below 8 intensity levels before ranking them. This keeps a painted ball on a wall from blocking a lower-scoring candidate or the specialist fallback. The first frame passes through without a comparison. A ball held at its starting location can also be rejected, and camera motion or lighting changes can defeat the check. The reference occupies one RGB image in host memory. The GPU report records rejected candidates in `static_ball_rejections`.

With only one recent measurement, a multi-frame chunk holds its current window unless the centre lies within 12.5% of an edge. A second measurement enables the velocity forecast. Both settings are in `configs/config.py`. These checks leave the fixed baseline unchanged.

Inspect the dashed yellow rectangle in `review.html` and the full timeline in `ball_crops.csv`. A separate cached experiment uses 50 private lossless stills from the development clip. The search is restricted to the original-pixel rectangle (650, 100, 2150, 1250) covered by those stills. It writes a replay, trace and Parquet cache for each dynamic run.

```powershell
& $python -m scripts.benchmark_stills --dynamic-ball --out runs/dynamic-default
& $python -m scripts.benchmark_stills --dynamic-ball --seed-roi 1120 580 1760 1220 --out runs/dynamic-center
```

For the disconnected GPU experiment, use the SAM environment below and add `--sam`. Each moving SAM window has its own YOLOX-M fallback on misses. Compare to a fixed SAM run with the same initial window and frame IDs. The cached SAM benchmark checks that Windows reports no active network connection. After inference, `coverage.visible_inside` counts labeled centres inside the actual windows and `coverage.outside_frame_ids` lists the remaining visible labels. Coverage helps separate crop drift from detector misses. It does not measure detection accuracy.

### Offline ball recovery

Run this CPU pass on a completed dynamic SAM stills benchmark, keeping the original output folder intact. It needs the same private native PNGs, crop trace, preview and labels as the benchmark. No SAM, video decoding or downloads are required.

```powershell
& $python -m scripts.recover_stills runs/dynamic_sam_02 --out runs/ball_recovery_01 --mask-check
```

The search uses the original saved crop for each missing frame. For two nearby detections at times (t_0,t_1), the search centre is `p0 + (p1 - p0) * (t - t0) / (t1 - t0)` in source pixels. For gaps up to 0.5 s it searches within 1.5 expected diameters of that point. Only a local peak of the dark-orange disk response can supply a box. A blank crop stays missing. Near the beginning or end, the search radius grows with time from the closest detection. Two adjacent peaks must move consistently before either is accepted. Recovered boxes never anchor another search.

The settings in `configs/config.py` target a dark orange, roughly 32 px ball on this 5 Hz development sample. Other lighting, sampling rates and ball sizes need validation. This offline step can use future observations. It leaves the online crop trajectory unchanged.

- `recovered.parquet` keeps original detections and records new image measurements as fallback rows. Their confidence is a color score, not a probability.
- `recovered.csv` and `recovered.html` distinguish `bridge` and `edge_pair` measurements from original detections. `decisions.json` records search centres, scores and rejected gaps.
- `summary.json` scores before and after recovery. With `--mask-check`, each original detection is hidden in turn, keeping all other detections and the crop trace fixed. This tests recovery on the same clip. It cannot establish performance on a new recording.

### Optional SAM 3.1 experiment

Use a separate Python 3.12 environment for the [pinned Meta revision](https://github.com/facebookresearch/sam3/tree/a922b94a49a24e442a452361d1cc661bd969d2f4). These commands target Windows on a BF16-capable NVIDIA GPU. On systems with short path limits, use a short checkout path and a short temporary directory for pip.

```powershell
py -3.12 -m venv .venv-sam
$sam = ".\.venv-sam\Scripts\python.exe"
& $sam -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
& $sam -m pip install -r requirements-sam.txt
& $sam -m pip check
```

Obtain `sam3.1_multiplex.pt` through your approved [Hugging Face account](https://huggingface.co/facebook/sam3.1) and place it under `weights/`. The official filename triggers size and SHA-256 checks against revision `daa63191845a41281374e725f4c9e51c7a824460`. The runtime check tests CUDA operations and imports. Confirm that `checkpoint_present` is true before tracking.

```powershell
$env:HF_HUB_OFFLINE = "1"
& $sam main.py sam-check
$common = @("track", $video, $marks, "--tracker", "sam", "--checkpoint", "weights/sam3.1_multiplex.pt", "--chunk-size", "4")
& $sam main.py @common --end 8 --every 12 --out runs/sam-three-01
```

The adapter shares one model across prompts. Each chunk starts new sessions, keeps input frames on CPU and processes one prompt at a time. Only the basketball session uses `--sam-ball-roi`. Its masks and boxes return to the original pixel coordinates before caching. The person prompt can include spectators and officials. Smaller chunks reduce temporal context and reset native IDs more frequently. The tracking CLI associates players after the adapter yields each frame.

For a paired comparison, use identical sampling and labels. The stride below matches the sparse development labels for this recording. It skips intervening motion, so these runs cannot evaluate continuous possession. Fetch the specialist weights first if using that option.

```powershell
$trial = @("--end", "17", "--every", "12", "--sam-targets", "basketball", "--ball-labels", $labels, "--tolerance-px", "16", "--specialist-roi", "1130", "252", "1770", "892")
& $sam main.py @common @trial --out runs/sam-full-01
& $sam main.py @common @trial --sam-ball-roi 1130 252 1770 892 --out runs/sam-crop-01
```

Compare `ball_evaluation.primary` for the two SAM runs and `ball_evaluation.combined` for the effect of filling gaps. In `summary.json`, `settings.gpu` records model load time, synchronized wall time per prompt (including preprocessing and mask encoding), and peak PyTorch allocated and reserved memory in MiB. These peaks include model loading and exclude memory held by other processes. A successful import or synthetic run cannot establish the memory required by a full game.

## Identify teammates across tracking gaps

Run `identify` on a tracking or retracking folder after the detector exits. It reads the cached observations and uses the preview timeline to select sharp, isolated torsos. Two kit clusters are required. Team A has the darker average kit. The letters are local to this clip.

### CPU reader with labelled examples

Save tight PNG crops of the entire printed number with a small border in `data/jerseys/<team>/<number>/<frame_id>.png`. For example, use `data/jerseys/B/04/320.png` for a shirt printed **04**. Keep leading zeros. Include competing numbers in each kit and different poses where possible. All template frame IDs are excluded from voting. The reader can only recognize numbers represented for that team. Unseen numbers may still look like known ones.

```powershell
& $python main.py identify runs/appearance-01 --templates data/jerseys --out runs/identified-01
& $python main.py analyze runs/identified-01 --out runs/analysis-01
```

By default OCR uses the JPEG previews. For clearer numbers, add `--native data/stills --region 650 100 2150 1250` to the first command, replacing the example edges with your crop's original pixel coordinates. Each native `f<frame_id>.png` must cover that exact rectangle. The right and bottom edges are exclusive. Only matching preview IDs with available PNGs are sampled. The code checks dimensions and compares each downsampled still against the preview. It skips a torso cut off by the region.

The CPU reader slides each scaled number over the upper body and computes normalized correlation after subtracting each patch's mean. A candidate must score at least 0.78 and beat the next distinct number by 0.08. Correlations are similarity scores, not probabilities.

### Optional local SmolVLM2 reader

Use a separate Python 3.12 environment with the base requirements, CUDA PyTorch, matching torchvision, `transformers==4.57.1`, `accelerate` and `bitsandbytes`. Supply a complete local [SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) directory including the processor, chat template and safetensors. Keep the device disconnected during trained inference.

```powershell
& $python main.py identify runs/appearance-01 --smolvlm weights/SmolVLM2 --out runs/identified-vlm
```

The adapter loads local files only, uses 4-bit weights with FP16 computation and batches two crops. It decodes the generated suffix and accepts only one or two digits. Both readers use the same voting and motion checks.

### Paired jersey benchmark

Use the VLM environment alone after ending SAM. The Windows setup used Python 3.12, torch 2.10.0+cu128, torchvision 0.25.0+cu128, transformers 4.57.1, tokenizers 0.22.2 and accelerate 1.16.0. No Triton installation is needed. The offline requirements file pins only the three additional archives. Use a local directory containing the two wheels and docopt source tarball, with setuptools and wheel already available.

```powershell
$python = ".\.venv-vlm\Scripts\python.exe"
& $python -m pip install --no-index --no-deps --no-build-isolation --require-hashes --find-links "$HOME\Downloads" -r requirements-vlm-offline.txt
& $python -m pip check
```

Create a template identification run with native stills first. Keep its tracks, calibration, template PNGs and native region unchanged. Label shuffled central jerseys without seeing predictions, cross-check independently, and omit unclear cases. Save a private CSV with header `frame_id,temp_track_id,team,number`. Use the kit's A/B mapping and preserve leading zeros. The scorer assumes each team and number pair uniquely identifies one player in the clip. Never include template frames.

Disconnect the machine before trained inference. The offline environment flags alone cannot prevent system telemetry.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:DO_NOT_TRACK = "1"
& $python -m scripts.benchmark_jerseys --run runs/appearance-01 --reference runs/identified-01 --templates data/jerseys --native runs/native --weights weights/SmolVLM2 --out runs/paired-01 --labels data/annotations/jersey_truth.csv
```

The benchmark replays the reference sampling, segmentation and team assignments, verifies template predictions, and feeds both readers the same native RGB crops. A separate stress test halves both input dimensions before VLM preprocessing. Each VLM run uses a single 512-pixel tile. Pass `--single-tile` to `main.py identify --smolvlm` to reproduce the native default-prompt batch-two configuration. Normal tracking and reader defaults stay unchanged.

Latency includes preprocessing and decoding after one warm-up batch, excluding crop extraction, model loading, half-size image preparation, voting and disk I/O. CUDA is synchronized before and after timing. Peaks are PyTorch allocated and reserved memory, separate from load and other applications. Output includes per-crop CSVs, timings and a summary. Add `--rescore` for the same inputs and saved predictions to evaluate more labels without CUDA.

Accuracy counts exact digit matches over all labelled crops. Coverage counts accepted predictions over that denominator. Precision uses accepted predictions only. Votes use distinct frames per segment, 75% agreement and a competing-number veto at the tested vote minimum. Wrong assignments count labelled sightings with a conflicting team or number after stitching. Switches count changes of the full output ID, including suffixes and temporary IDs, between consecutive labelled observations of the same player. Sparse labels can miss switches. These measurements do not establish accuracy on unreadable crops or unseen games.

The exploratory `template_then_vlm` result keeps every accepted template read. For abstentions it accepts a native batch-two VLM answer only if that kit has a template for the number. This uses cached predictions, so the hybrid has no separately measured runtime. This rule cannot discover unseen jersey numbers and is only used in the benchmark.

### Optional jersey readability filter

Add `--quality-filter` to `main.py identify` for either reader. With templates plus `--fallback-smolvlm weights/SmolVLM2 --single-tile --quality-filter`, all template matches are retained. Only misses go through the filter, and the VLM must return a known number for the same kit. Omit it for the existing behavior. Use native stills at the calibrated scale. The preview team filter still runs first. Only candidates reaching the filter appear on its sheets. Rejected observations consume the normal sampling interval to preserve the comparison timeline. They contribute no OCR votes. Inspect local `quality_*.png` sheets in the output folder. Yellow outlines the torso. Green or red marks the area measured for acceptance or rejection. The displayed value is a detail score, not a probability.

For an RGB patch of height H and width W, convert to grayscale float32. Subtract a Gaussian blur with sigma max(1, H/24) and average the absolute residual over the middle half of the width and middle two thirds of the height. This emphasizes strokes and reduces the influence of arms and background. Texture can pass this test, and faint digits can fail. The configured threshold is specific to the development clip.

For an offline comparison, use the same native template reference as the paired benchmark. Run the following in a disconnected VLM environment. The three readers are templates, native single-tile SmolVLM2 and a template-first fallback restricted to that kit's template numbers. The hybrid is experimental. The measured filtered hybrid gates both readers. The fallback-only replay restores native template hits and reuses the same VLM requests. Its wall time was not measured separately. No additional model is needed for the GrabCut foreground estimate. It is a proxy for box-only data.

```powershell
$shared = @("--run","runs/appearance-01","--reference","runs/identified-01","--templates","data/jerseys","--native","runs/native","--weights","weights/SmolVLM2","--out","runs/quality-01","--split","728")
& $python -m scripts.measure_jersey_quality @shared
& $python -m scripts.score_jersey_quality @shared --visibility data/annotations/jersey_visibility.csv --labels data/annotations/jersey_truth.csv --cached runs/paired-01
```

Label shuffled crops before checking predictions. The visibility CSV needs `frame_id,temp_track_id,visibility` with one of `readable`, `partial`, `unreadable`, `number-not-visible` per crop. Only complete, certain reads get a digit label. Partial means a fragment is legible. Unreadable means print is visible without a legible digit. The last class includes side views and people without numerals. Digit errors are undefined on unlabelled crops. The report counts emitted answers and tens separately.

Set the split before analysis. Earlier frames calibrate each feature by maximum F1. Later frames alone supply OCR votes and identity links. Use a separate output folder per run. Without a timing file the scorer reports cached replays only. The temporal comparison retains up to three highest-detail crops per segment. Timing starts with extracted RGB crops and includes transformation, filtering, CPU template matching where applicable, batching, inference and decoding. It excludes I/O, tracking, diagnostics and model loading. GPU memory measures the PyTorch allocator. The crop-to-scored-ID estimate adds timed CPU voting for both vote minima, stitching and scoring to the measured reader time. Batch membership changes can alter generated answers. Cached selection and fresh inference are labelled separately.

#### Development check

One clip, 109 calibration and 112 later evaluation observations. The same players and camera recur across periods. Team clusters and templates use same-clip information, including template frames from the later period. Template source frames are excluded from scoring. The later period is held out for threshold calibration only. The labels are visual AI annotations, with an independent blind reading and conservative digit agreement. No human adjudication. Treat fallback-only selection as exploratory because it followed inspection of the results.

| Strategy | Exact digits / 37 | Correct identities / 37 | Switches | VLM inputs |
| --- | ---: | ---: | ---: | ---: |
| Templates | 13 | 18 | 1 | 0 |
| VLM | 28 | 12 | 3 | 112 |
| Hybrid | 26 | 30 | 1 | 96 |
| Filter both hybrid readers | 21 | 28 | 2 | 46 |
| Filter hybrid fallback only, replay | 24 | 30 | 1 | 46 |

No wrong identities were observed on those labelled sightings. Neither direct read counts nor switch counts include an identity ground truth for ambiguous images. At the frozen 9.725 cutoff, the filter retained 25 of 37 readable crops and passed 31 of 75 others. Its F1 fell from 0.918 to 0.538. Keep it optional. Selecting the three most detailed crops per segment yielded 25 correct hybrid assignments and three switches. Adaptive cropping, estimated masks, bicubic upscaling, sharpening and CLAHE individually yielded 25, 20, 30, 15 and 30 correct hybrid assignments. None improved on native crops.

### Temporal routing and revalidation

The default `--routing off` preserves the previous identification paths. Select a routing mode with native stills, team templates and a local fallback model. Use the separate offline VLM environment and end the SAM process first.

```powershell
& $python main.py identify runs/appearance-01 --templates data/jerseys --native runs/native --region 650 100 2150 1250 --fallback-smolvlm weights/SmolVLM2 --single-tile --routing adaptive --out runs/routed-01
```

Replace the example region with the exact source bounds of the native cache. All three opt-in policies apply the detail threshold to template misses. Add `--quality-filter` to include contact sheets. The local `routing.jsonl` records per-sample segment, time, template evidence, detail, check and action, VLM batch and output, accepted number, confirmation event and final identity.

* **fixed** keeps checking the template on each sample. A confirmed number suppresses fallback requests for 0.8 seconds after supporting evidence.
* **adaptive** increases this interval with supporting votes in the most recent six accepted observations, up to 1.6 seconds. Template matches are fresh evidence even during a pause. Neither policy permanently locks an ID. Gaps over 0.55 seconds, intervening box overlaps above the team IoU threshold and expiry reopen sampling. Contradictions to an established winner invalidate the disputed prefix and require fresh votes. A new segment begins with no evidence. An interruption clears the live confirmation, while uncontradicted historical votes remain available for offline stitching.
* **top3** ranks all samples in each segment by native detail, breaking ties by frame. Template matches are always preserved. Only eligible misses within the best three may reach the VLM. This is retrospective and requires the segment to end.

The optional path stores native torso patches in host memory for the clip. Model execution stays batch-limited. Keep runs clip-sized. Routing values and sweep grids live in `configs/config.py`.

#### Reproduce the paired comparison

Use the same native reference, templates, cached native batch-two outputs and independent labels as the paired benchmark above. Run each policy in its own process while disconnected. Use a new output directory for a new measurement. Exclude template source frames from both periods. Choose the split before inspecting evaluation results.

```powershell
$params = @("--run","runs/appearance-01","--reference","runs/identified-01","--templates","data/jerseys","--native","runs/native","--weights","weights/SmolVLM2","--out","runs/routing-01","--split","728")
foreach ($mode in "template","vlm","hybrid","filtered","fixed","adaptive","tighter","adaptive_tighter","top3") {
    & $python -m scripts.run_jersey_routing @params --policy $mode
    if ($LASTEXITCODE -ne 0) { throw "Failed policy $mode" }
}
& $python -m scripts.score_jersey_routing @params --labels data/annotations/jersey_truth.csv --cached runs/paired-01
```

Use `--cached-only` on the scoring command to run the parameter sweeps without CUDA. Each period has its own state. Correlation, margin, detail and weak-match floor sweeps use one changed threshold at a time. The native VLM run supplies cached predictions for requests, so replay cannot measure latency or capture changes from rebatching. Compare the fresh and cached decision differences in `comparison.csv` and the per-policy logs. The JSON report contains the complete sweeps and Pareto sets.

Times cover Layer 2 from reading the frozen tracks, sample manifest, stills and templates through crop extraction, model load, routing, final votes and stitching. They exclude Python process startup, upstream team clustering, tracking and report writes. VLM time includes processor and decode, with CUDA synchronization. Final voting and VLM time are subsets of routing time. Warm time subtracts model loading from that same run and is an estimate. Memory peaks include model load and refer to the PyTorch allocator. A crop input and a batched model invocation are counted separately.

Accuracy is exact digits per readable observation. Precision uses only emitted digits on those observations. Coverage includes all named sightings, with wrong assignments reported separately. Switches include changes of temporary ID. Fragmentation counts named runs after an intervening unassigned sighting of a labelled player. Confirmation delay is video time from segment entry to a vote supporting a correct final assignment, including batch wait and segment-end wait for top-three selection. Medians exclude unconfirmed segments. The offline stitched mapping can backfill earlier frames. Pareto sets maximize correct named sightings and minimize seconds. Check errors, switches and confirmation delay separately.

Intervals resample whole team-number histories in 5,000 paired bootstrap draws. Shared game, team clusters, camera, templates and recurring players limit independence. The later period was previously used for crop-quality experiments. Interpret these intervals as within-clip sensitivity, especially when every sampled player has the same difference. Neither a zero observed difference nor a narrow interval demonstrates equivalence on other games.

#### Native routing results on the development clip

Of 221 sampled observations, the first 109 were used for calibration. The later 112 included 37 readable sightings of six players. Each policy ran once in a separate process. The 4-bit VLM used one tile and batches of at most two. Fresh decisions matched cached answers and sampled identities for every policy.

| Policy | Exact digits / 37 | Correct named sightings / 37 | Switches | VLM inputs / batches | Seconds including load | Median vote delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Template | 13 | 18 | 1 | 0 / 0 | 1.69 | 0.40 |
| VLM | 28 | 12 | 3 | 112 / 56 | 27.40 | 0.20 |
| Hybrid | 26 | 30 | 1 | 96 / 48 | 27.08 | 0.30 |
| Filter misses | 24 | 30 | 1 | 46 / 23 | 17.94 | 0.40 |
| Fixed pause | 22 | 30 | 1 | 42 / 23 | 20.80 | 0.20 |
| Adaptive pause | 22 | 30 | 1 | 42 / 23 | 17.27 | 0.20 |
| Detail cutoff 11 | 22 | 27 | 1 | 34 / 17 | 16.04 | 0.40 |
| Adaptive with cutoff 11 | 21 | 27 | 1 | 31 / 19 | 15.58 | 0.30 |
| Top three | 22 | 30 | 1 | 26 / 13 | 13.99 | 1.62 |

Templates and top-three selection form the measured speed versus correct-identity frontier. Top-three is the offline recommendation when waiting for segment completion is acceptable. Adaptive checks are the alternative for earlier decisions. The latter confirmed seven of nine labelled segments online versus eight for the unrestricted hybrid. No wrong assignments or interrupted named runs were observed on the labelled sightings. The player-resampled 95% interval for top-three correct coverage was 41.7% to 100%. Do not interpret single-run timing gaps as repeatable speed differences.

### Audit identity decisions

1. A jump or gap splits a temporary ID into segments. A brief outlier followed by a return is left unlabelled. Each segment needs at least two matching readings, at least 75% agreement and no competing number with two votes. Samples are at least 0.15 seconds apart.
2. Only equal team and number pairs can join. Compare image-centre travel and constant-velocity prediction error in player heights. Both must stay within `0.25 + 2 × elapsed_seconds` over at most 1.5 seconds. Size changes over a factor of two block a join. These gates assume a fixed camera.
3. A short overlap can be trimmed at a detection gap if the trailing portion has no supporting readings and the remaining motion is plausible. Other overlaps with the same team and number withhold both assignments. A suffix such as `B#4-2` marks a separate, unlinked segment.

Use **Focus** in `review.html` to follow the new IDs. Inspect `identities.csv` for the original ID, segment, kit, sampling status, individual reads and final ID. Blank reads indicate no accepted evidence on that frame. Unconfirmed rows keep their original IDs. The new Parquet and position files use the resulting IDs and preserve measured coordinates. The input run is unchanged. `summary.json` reports links, conflicts and coverage. Evaluate accuracy on separately labelled footage before relying on these identities for statistics.

## Estimate team colours and player control

Run this stage on a saved trial. It reads existing preview images and track caches locally, without decoding the source video or loading a model. Use short clips because this stage holds the sampled review in memory.

```powershell
& $python main.py analyze runs/demo-01 --out runs/demo-analysis
& $python main.py analyze runs/automatic-01 --ball-run runs/color-01 --out runs/game-analysis
```

The first folder supplies people and previews. By default it also supplies the ball. If specified, `--ball-run` replaces the entire ball stream, including gaps. Only combine runs from the same recording. The command checks clip ID, original dimensions, frame IDs and timestamps. Inspect the IDs first. Use `--exclude-tracks D3 D8` with your own list of officials, spectators or mixed tracks. Each exclusion applies to that entire track.

1. At each sampled preview, reject overlapping boxes and low Laplacian variance. Use the central torso, restricted to the segmentation mask when available. Embed hue on the circle as (S cos H, S sin H, V) with H in radians. Take a median over pixels and then over samples per track.
2. Fit two centroids with equal weight per eligible track. A is the darker cluster. Vote across samples and abstain on insufficient separation, fewer than three samples or agreement below 80%. A and B are local kit labels. Review uniforms and mixed IDs before interpreting them.
3. On every tracked frame, measure image distance from ball centre to chest divided by person height. Require five consecutive unambiguous samples to lock control. A brief lost player box can resume only on the same ID with fresh evidence. No owner is assigned during the gap. A missing ball breaks the sequence.
4. Mark a possible transfer only after observed flight and a new sustained controller with known team labels and the sender still visible. Same-team transfers are pass candidates. Opponent changes need review for the cause. A missed shot or an ID switch can also produce a transfer.

Open the new `review.html` to jump to a control start. The preview can be later than the event. `possession.csv` contains the full frame timeline. `moments.json` lists control starts and transfer candidates. `teams.json` records usable samples and agreement. `summary.json` records state counts and thresholds. One play can have multiple control starts when tracking is interrupted.

## Inspect and reuse results

| File | Contents |
|---|---|
| `review.html` | Offline preview sampled at up to 10 Hz with boxes, track IDs and a floor map |
| `overlay.png` | Full-resolution reference with landmarks and residuals |
| `tracks.parquet` | Frame IDs, presentation times, temporary IDs, source, confidence, half-open pixel boxes and optional column-major mask runs |
| `positions.csv` | Estimated foot pixels, projected X and Y, units and calibration-region flag |
| `calibration.json` | Forward and inverse homographies, input points and fit/check errors |
| `summary.json` | Coverage and source counts with the run settings |

To change the floor marks for the same reference frame, edit the landmark JSON and replay the saved boxes without re-running detection.

```powershell
& $python main.py reproject runs/flow-01/tracks.parquet $marks --out runs/reproject-01
```

Keep all footage, annotations and preview files private under `data/` or `runs/`. Weight files belong under `weights/`. Only source, documentation and tests belong in Git.

## Day 1 study materials

The [NumPy exercise](practice/day_01.py) reproduces the projection in [the lecture note](docs/day-1-lecture-note.tex). Run it with `& $python practice/day_01.py` to check all three stages.

## Unified timeline and trajectory review

Run from the project root with Python 3.12+ and requirements.txt. This CPU pass
reads local caches. No perception or jersey model is loaded. Choose a new output
directory for each run.

```powershell
python -m scripts.timeline_run --players runs/quality_replay_01 --ball runs/court_02_cascade --compare runs/court_02_color --labels data/annotations/court_02_timeline.csv --roles data/annotations/court_02_roles.csv --split 588 --method gap_ca --out runs/unified_review --video 'data/raw_clips/training recording 2.mov'
```

Use --method raw for the bypass. Omit --video to skip the annotated movie and
four diagnostic plots. Local labels have clip_id,frame_id,u,v,state,scene.
Use blank pixel pairs for occlusions and UNKNOWN for unscorable control.
CONTROL indicates a player, FREE and OFFICIAL indicate no player control.
Optional roles have clip_id,temp_track_id,first,last,role with inclusive
referee intervals. Keep media, annotations and runs out of Git.

Join timeline.parquet and ball_trajectory.parquet one-to-one by clip_id and
frame_id, checking timestamp_s. Join players.parquet one-to-many on those keys.
unified_timeline.csv repeats frame fields for each player. A player_id can
still be a temporary ID. Only persistent_id indicates a resolved jersey label.
Track gaps and identity label changes are audit flags, not verified ID switches.
The foot estimate is the bottom centre of each image box. Use --landmarks
with a calibration reference JSON for the same source frame to set court_size,
units, region and correspondences. Reserve independent points with check=true.
The existing four lane corners exactly determine a homography. There are no
independent check points or verified metric dimensions. Treat coordinates
outside the reference region as extrapolations.

Ball coordinates are native pixels with v increasing down. Derivatives use
pixels per second and pixels per second squared. Covariance is in squared pixels.
gap_ca reports original centres for accepted measurements, CA state derivatives,
and short forecasts limited by time and covariance. Rejected measurements remain
in raw_u/raw_v. DETECTED uses sensor variance, PREDICTED uses propagated variance.
CONTROL_GRACE can briefly retain a visible, previously confirmed owner and never
establishes a new one. Only accepted measurements advance the possession FSM.

### Reading the comparison

trajectory_metrics.json describes the full export and split evaluation.
reconstruction_comparison.csv scores each stream separately. Noise and gating
are swept on the pre-split interval with RTS and shared across Kalman methods.
Evaluation restarts the state at the split. Errors are conditional on coverage.
Hits count all labelled centres within 16 pixels. Blank rates lack a denominator.
Intervals resample one-second blocks of paired errors where possible. The gap1,
gap3 and gap6 columns hide consecutive measured frames in separate replays.
Natural gaps and synthetic trajectories are scored separately. Timings in the
CSV are median reconstruction times over five runs. Export timing includes
cache reads, reconstruction, control and table writes, excluding tuning, method
comparisons, video rendering and upstream inference.

On this single 60 Hz interval the identity cache inherited missing ball rows.
The separate colour and cascade caches contained 357 and 396 measurements.
The cascade gave 148 hits on 217 visible evaluation frames. Linear interpolation
gave 152, gap_ca gave 156 with one misplaced estimate. gap_ca was introduced
after inspecting CA results and is exploratory. Linear recovered 64/66 hidden
six-frame observations versus 22/66 for gap_ca. Calibration also favoured
linear on hits (33 vs 31). No absent-ball negative set supports a false-alarm
estimate. The visual annotations are estimates from footage, without independent
human adjudication. Shared camera, players, repeated images and earlier sparse
development labels limit generalization. Binary player control was confirmed
on only 14 of 60 positive frames. Do not infer reliable event timing from this trial.

## Possession review

Use the unified export plus the original player and ball caches. This is a
separate CPU analysis pass. It checks the original FSM against the saved
timeline, leaves upstream caches alone and produces no game events.

```powershell
python -m scripts.possession_run --run runs/unified_03 --players runs/quality_replay_01 --ball runs/court_02_cascade --roles data/annotations/court_02_roles.csv --labels data/annotations/court_02_possession.csv --split 588 --policy flow --feature chest --video 'data/raw_clips/training recording 2.mov' --out runs/possession_review
```

Select a new output folder. Use --policy baseline for original decisions,
time for timestamp hysteresis, flow for experimental optical retention.
See configs/possession.py for choices. Omitting video skips visual experiments.
The local reference CSV extends the timeline labels with subject, team, cx,
cy, height, visibility and uncertainty. Reference cx and cy are approximate
upper torso points in native pixels. Mark ambiguous frames UNKNOWN. No labels
enter the association rule. Manual referee intervals are shared by all runs.

The frame table carries decisions, reasons, state age, time since measurement,
reference disagreements, and ranked IDs and costs. The candidate table contains
only frames with a ball position. Join on clip_id and frame_id. Cost is lower
for closer matches. Segmentation uses a small GrabCut ROI near the ball. The
lateral edges of the torso band are crude wrist proxies. No pose network or
saved segmentation masks were available. The visual comparisons use the same
threshold across features and are exploratory.

Only accepted observations establish PLAYER_CONTROL. A 33 ms lock needs
consistent observations. CONTROL_GRACE is a prior owner retained under a
time bound. Optical support requires surviving forward/backward Lucas-Kanade
points from ball and torso patches within 0.42 body heights. It expires by
0.65 s and cannot initiate a new assignment. Texture drift remains possible.
CONTESTED indicates spatial ambiguity. EXCLUDED flags an official nearby.
UNASSIGNED makes no claim about flight or loose-ball status.

On the evaluation portion of this one clip, correct physical track confirmations
rose from 14 to 16 of 60 positives. Including tentative retention gives 16
versus 41. The last correct frame was 652. No persistent jersey was resolved
for the controller. Immediate locking confirmed 18 but failed a simulated
single-frame spike. The wrist proxy caused nine wrong confirmations. Flow is
an optional continuity experiment. Keep tentative rows distinct in analysis.

The comparison separates pre-split calibration, evaluation, partial reference
oracles and simulations. Oracle player input replaces or adds the visually
marked owner box only on positive frames. It leaks presence by design and
does not replace other player tracks. The experiments lack independent footage
and human adjudication. Seven development positives and one evaluation control
interval cannot support reliable model selection, interval confidence limits
or a release-delay estimate. Several images repeat. The flow policy was added
after inspecting failures on this clip. Revalidate on new possessions.

Exact track scoring links annotated torso positions to nearby compatible boxes
and carries the last link only for grace. Jersey accuracy is separate. Binary
metrics count only PLAYER_CONTROL as positive. A missing negative therefore
counts as a binary true negative. See the full state confusion matrix alongside
precision. ECE uses five bins of heuristic control evidence. These scores are
not calibrated probabilities. The Pareto flag compares correct confirmations,
wrong assignments including grace, total correct including grace and estimated
per-frame cost. Timing compares median decision replay plus amortized optional
visual work, excluding shared decode and feature preparation. Baseline timing
uses a fresh full-clip FSM run amortized over frames. Export timing includes
all local visual experiments and excludes benchmark sweeps and video rendering.

## Experimental continuous team and identity pipeline

Run the CPU pipeline on a native video interval with a local, frozen team and
referee policy. Use a fresh output directory.

```powershell
& $python -m scripts.experimental_pipeline $video $policy $out --start 7 --end 12 --jerseys --bridge-jersey-gaps --jersey-read-spacing 0.06 --guarded-jersey-readers --render
```

The guarded readers try the light-uniform reader after a dark-reader
abstention. A single-digit number supported by any dark read requires one
additional independent vote. Two independent reads of a longer number can
invalidate a partial single-digit identity in the retrospective timeline.
The team timeline records `reader_method` when
the guarded readers are enabled. The preview uses causal `live_id` labels.
Use `player_id` for the retrospective result. Both stay clip-local.
The guarded combination was checked on two intervals of one recording.
Set `--light-jersey-read-spacing 0.03` to sample the light reader at a
separate interval. Keep `--jersey-read-spacing 0.06` to preserve the dark
reader's cadence in that comparison. If both are scheduled on one frame,
a successful dark read takes precedence. This profile trades additional
light-reader work for improved coverage on the tested recording.

Add `--jersey-reentry` for retrospective re-identification on a longer
interval, such as `--end 17.1`. A returning track must independently confirm
the same complete two-digit number, have compatible torso colors, and have
no competing track claim in the interval. Re-entry is limited to six seconds
after the last box on the original track. It augments `player_id` and
preserves `live_id` and the original temporary tracks.

Export the opt-in player timeline through the existing court, ball and
possession analysis using the complete interval from an aligned ball cache.
Supply the ball cache from the same video. The experimental run may cover
additional frames beyond the ball interval.

```powershell
& $python -m scripts.timeline_run --experimental-players $out --ball $ballCache --labels $ballLabels --split 588 --method gap_ca --out $analytics
```

The export uses retrospective IDs when available and retains temporary IDs
otherwise. A row marked `NONPLAYER` can veto a nearby possession claim and
is excluded from the player export. The integrated role policy still missed
a referee on the continuous test, so its possession output remains experimental.
For footage where officials wear dark full-length trousers, test the
optional `--dark-lower-leg-veto --video $video` profile. It screens possession
using recent lower-leg pixels, preserves the projected player rows and
marks exclusions in `possession_role_veto`. This profile has been checked on
one continuous recording. In the external still-image screen the lower-leg
criterion also fired on 426 of 6,612 previously accepted E-BARD player
boxes and 28 of 633 accepted COCO player boxes. These counts measure the
visual cue on individual frames. The temporal profile stays opt-in.

For annotation-assisted possession, pass `--roles $officials --role-reference
$referenceCache` with `--experimental-players`. The reference cache must hold
the native boxes and IDs used by the role intervals. The join transfers a
referee only on a unique, high-overlap native box at the matching frame
and timestamp. It preserves projected players and records applied exclusions
in `reference_role_veto`.

## Optional cross-window offline identity

For a returning player who confirms after the primary interval ends, run
the experimental player pipeline on an overlapping later interval using
the same video and policy. Then reconcile both caches.

```powershell
& $python -m scripts.identity_merge $primary $extension $video $merged
```

This replays jersey reading densely on the primary cache and adds an
offline ID only when an independent primary anchor agrees with a separately
confirmed return. The return must have later votes and a unique native-box
match throughout its overlap. Existing named rows, live IDs, frame timing
and detector tracks stay intact. The merged cache can feed the existing
experimental court and possession timeline. The audited result covers one
recording.

## One-command fixed-camera box score

Use a local video, its native court landmark reference and the frozen
team/role policy. Give a native rim box for shot proposals. Omit the end time
to process through the end of the recording.

```powershell
& $python -m scripts.video_box_score $video $landmarks $policy $result --end $end --hoop $left $top $right $bottom --render
```

The command creates perception, analytics and event folders without
ball-control or event ground-truth labels. The supplied landmark image
dimensions, source frame number and timestamp must agree with the video.
Full-frame CPU YOLOX supplies the ball by default. When the camera and a
known ball search region are fixed, `--ball-roi` selects the cached CPU
color/specialist cascade. Models must already be installed locally.

For an event or review replay, add `--perception-cache $existingRun/perception`
and use a fresh output directory. Keep the same video, policy, court
landmarks, and end time. Omit ball detection options when reusing a cache.

Review and confirmed statistics stay separate. Runs with manual adjudication
report event status and credited team counts by event input mode in the
event summary, and the video identifies reviewed events. The command does not infer
court geometry or a shot point value from an uncalibrated video.

### Opt-in moving-camera geometry

For a stationary camera position that pans, prepare a JSON object with
`registration_regions` (normalized rectangles on static venue features,
excluding broadcast overlays), and `anchors`. Each anchor contains a unique
`id`, a `court` landmark object in the fixed-camera format, and an optional
native-pixel `rim` rectangle. Use the same physical court coordinates in all
anchors. Include reference shots of both baskets and intermediate views.

```powershell
& $python -m geometry.moving_camera $video $anchors $geometry --start $start --end $end
& $python -m scripts.video_box_score $video $landmarks $policy $result --end $end --camera-timeline $geometry --sparse-rim-review --render
& $python -m evaluation.verify_video_run $result --video $video
```

The run landmark reference must be the first native frame of the exported
geometry interval. The timeline is bound to the original video and aligned
to native frame IDs and timestamps. Moving-camera runs use full-frame ball
search. Add `--rim-ball-fallback` to run the existing CPU specialist on a
640-pixel window following the registered rim when the primary detector
has no observation. It works with a saved perception cache and records
added candidates separately. A failed registration leaves floor positions unavailable on that
frame. Rims come from calibrated anchor views. Geometric shot review uses
continuous evidence from one anchor at a time and keeps native evidence
coordinates in the event ledger.

To compare event rules on completed moving-camera analytics without running
perception again, replay the saved geometry with the event CLI.

```powershell
& $python -m scripts.basketball_run --analytics $result/analytics --out $newEvents --moving-camera --sparse-rim-review
& $python -m evaluation.verify_video_run $result --event-export $newEvents
```

To request additional native ball observations in short gaps around a moving
rim, add `--rim-foreground-video $video` to the event replay or
`--rim-foreground-recovery` to the integrated run. Use this with
`--sparse-rim-review` and moving-camera geometry. The replay checks the video
against the saved source hash and writes the exact requests and observations
to `rim_foreground.json`. The recovered positions can support additional
shot review candidates. The possession timeline and statistical credit use
their existing evidence requirements.
Add `--rim-backfill` to look back at most 0.48 seconds from an observed
descent below the rim. It requires foreground recovery and a stable view.
This can produce a shot review candidate when the earlier ball detections
are missing. Scoreboard corroboration is a separate step.

Recordings with a consistent score overlay can opt into team scoring with
`--scoreboard-profile $profile` in `scripts/video_box_score.py`, or
`--scoreboard $video $profile` in a moving-camera event replay. A shot must
have rim evidence and a unique compatible score increase within four seconds.
The team receives the points. The shooter stays unresolved in the review
queue and the scoreboard samples and updates are saved in `scoreboard.json`.

The local profile maps `rows` to teams `A` and `B`. Each row supplies
`box` as four native pixel edges, an ink `threshold`, a `dark_ink` flag,
`components` as minimum and maximum width, minimum and maximum height,
and minimum area, and `digit_count` as minimum and maximum glyph count.
List digit calibration `examples` with native `frame_id` and a `score`
mapping for both teams. Use examples covering all ten digits. The optional
`every` sets the native frame sampling stride. The default is eight.
Compile the profile once to reuse its digit masks with the same overlay.
Add `--shot-attribution-blue-team A` or `B` when one team wears light
jerseys with blue digits. This experimental option requires a scoreboard,
and credits the player only when an observed release is tied to a single
track with consistent identity evidence. The event keeps the native
release and jersey frames. Its team credit is preserved when the shooter
remains in review.

Add `--shot-attribution-dark-zero-team A` or `B` for a dark kit with bright
jersey print. This option reads only an isolated zero. It can use later
native crops from the same uninterrupted release track and requires
agreement across multiple frames. The event verifier can reproduce the
stored glyph measurements from the source video.

Add `--shot-launch-recovery` with moving-camera geometry to search empty
frames up to 0.55 seconds before the first observed flight of a confirmed
shot, or inside a short gap bracketed by observations around the apex.
A trajectory forecast locates the search crop. Only foreground
measurements participate in release attribution. A supported track can
appear in the review queue while the jersey identity remains unresolved.

Add `--outside-rim-review-perception $perceptionCache` to a moving-camera
event replay with `--rim-foreground-video` to review observed descents that
stay outside the rim. With `scripts/video_box_score.py`, use `--outside-rim-review`
with `--rim-foreground-recovery`. The experiment searches short gaps after
an outside descent and replays possession with frozen player and nonplayer
boxes. A recovered rebound can carry a temporary track and team. The
review candidates stay outside confirmed box-score totals.
Add `--rim-lateral-recovery` with rim foreground recovery to search for a
dark ball on empty native frames between two observed positions. The
first observation must be above the rim and the second below and to one
side. Brief camera-registration gaps are allowed between the anchors, and
only frames with valid camera geometry contribute new measurements.
When a team wears light jerseys with blue print, add
`--rebound-attribution-blue-team A` or `B` to either command to check jersey
consensus before the rebound on the same uninterrupted track.

```powershell
& $python -m adapters.scoreboard $calibrationVideo $profile $compiledProfile
& $python -m scripts.basketball_run --analytics $result/analytics --out $newEvents --moving-camera --sparse-rim-review --rim-foreground-video $video --scoreboard $video $compiledProfile
```

The registration assumes that the camera mainly rotates in place. It uses
static image correspondences, so translation, parallax, occlusion, cuts,
or a poorly measured court anchor can prevent accurate projection. Treat
the court map as experimental until it passes held-out floor landmark
checks. The fixed-camera command continues to use its original geometry.

## Experimental basketball events and box score

Export an event log and preliminary player and team totals from a saved
court and possession timeline. Supply the rim rectangle in native pixels
for shot review and the original video for the annotated overlay.

```powershell
& $python -m scripts.basketball_run --analytics $analytics --out $events --hoop $left $top $right $bottom --video $video
```

The possession CSV distinguishes fresh control with a persistent or temporary
ID, contested states, unknown states and no control. Only accepted raw ball
observations contribute event evidence. The event log includes native frame
IDs, timestamps, the actor when available, and supporting ball coordinates.
Each event includes `evidence_playback` with start and end seconds relative
to the exported clip, covering the event and all its supporting observations.
One-camera shot hypotheses go to review. An observed release from a
temporary controller includes the shooter track for review. Opt in with
`--sparse-rim-review` to surface brief gaps around rim height when accepted
ball observations show a descent on both sides. The queue records an unknown
outcome, and the candidate contributes no statistics without adjudication.

Compare an event ledger with an independent native-frame reference using
`python -m evaluation.event_replay EVENTS REFERENCE REPORT`. Run the
comparison separately for automatic and review-assisted ledgers. When the
reference exhaustively labels makes but lacks misses, declare
`"event_types": ["SHOT_ATTEMPT"]` and `"shot_outcome": "MADE"`. The report
then measures recognition of made shots, including false made-shot
predictions. Omit the outcome filter only when the reference covers all shot
attempts. If you include reference box-score totals in an outcome-filtered
comparison, supply only totals for the selected outcome.
Each attribution field reports coverage across all reference events with
that label and accuracy among matched events that supplied a value.

Confirmed pass counts require a
continuous observed same-team transfer. A transfer that meets the same
observation requirements but includes a temporary identity goes to review
with the source track IDs and any available persistent player identity.
Possession acquisition and release
require observed ball positions across a transition and two consecutive frames
of named control. These events carry evidence and contribute no box-score counts.
Points require a confirmed make
with an explicit point value.

Use `--oracle` to replay an independent JSON frame list with the same
frame_id and timestamp_s as the native timeline. Each row supplies state,
controller, controller_team, ball_u and ball_v. Supply shot_outcome and,
when known, point_value on the release frame. Unknown values can be null.
Review events do not contribute to the box score. Uncertainty and evidence
coverage are reported alongside the counts.

The event evaluator can also compare confirmed box-score credit against
independently labeled totals for the same interval. Add an optional
`box_score` object to the reference JSON with `teams` and `players` lists.
Each entry supplies `team`, a `player_id` for player entries, and the
nonnegative counts independently verified for that entity. Declare every
event type that contributes to those counts in `event_types`. For example,
declaring `SHOT_ATTEMPT` and `TURNOVER` covers block and steal credit when
those credits are recorded on the parent events. Reports give signed and
absolute error for each supplied total, retain unavailable values as null,
and list confirmed events excluded because they cross the reference boundary.

After local visual review, supply `--reviewed-events $shotReviews`. Each JSON
entry identifies the existing review candidate by candidate_start_frame_id,
or sets that field to null for a visually verified shot missed by detection.
A new shot requires the start frame, an interior evidence frame, and the end
frame, and cannot overlap an existing shot. Each entry
provides the enclosing start_frame_id and end_frame_id, and records team,
outcome, source, and evidence_frames including both endpoints. An optional
player_id can attribute the attempt when the jersey is verified. An optional
point_value can score a verified make. An optional shot_value classifies a reviewed
attempt as a free throw (1), two-point field goal (2), or three-point field
goal (3), including misses. Known point values classify made shots. Shot
splits count only classified attempts and use null when no classified
attempt supports that split. Reviewed events retain their own
provenance. An unresolved shooter can contribute to team totals without
contributing to an individual box score.

To add a visually verified pass missing from the automatic log, give it
`event_type: PASS`, its team and source, and native start, flight evidence,
and receipt frames in the same review format. Include `player_id` and
`recipient_id` wherever the actors can be verified. Confirmed team totals
include the transfer, while individual credit requires a verified identity
for that actor. Unresolved attribution remains in the review queue.

To adjudicate a generated assist or rebound, add an entry to the review JSON
with event_type, event_id, decision (CONFIRMED or REJECTED), source, and
evidence_frames containing the candidate's start and end frames. Use IDs
from a replay with the same input configuration and shot reviews. Confirming
requires a resolved player. Rejected candidates remain in the event log.
Unreviewed candidates stay out of the totals.

## Optional player recovery and identity audit

This pass consumes the original timeline, native-pixel player boxes and cached
person proposals. It never overwrites the original runs. Keep recordings,
reference CSVs, weights and results local. Use a new output directory.

```powershell
python -m scripts.recovery_run --video 'data/raw_clips/training recording 2.mov' --run runs/unified_03 --out runs/recovery_review --proposals runs/player_proposals --labels data/annotations/recovery_people.csv --size 2880 1800 --review 610 669 --subject 'A#2'
```

The review interval and subject select scoring and rendering only. The local
reference columns are frame_id,subject,team,number,x1,y1,x2,y2,visibility,uncertainty.
The run uses the existing role exclusion intervals and control annotations.
Use --mode baseline to bypass recovery. The proposal folder contains region.json
and optionally full.json. Both map frame numbers to lists of native x1,y1,x2,y2,
score rows. The regional detector centers a square on the median player location.
The player_proposals module takes video, player cache, output folder, mode
(region or full), first frame and last frame. Only use local model runs in an
isolated offline environment. The optional scripts/recovery_gpu.py commands sam and vlm
run in separate environments. See --help for arguments. Use --sam to include
cached SAM proposals and --vlm to compare cached VLM readings. These GPU paths
have mock tests only.

Use player_tracks_improved.parquet for physical positions. Keep provenance
when consuming DETECTED, RECOVERED, PROPAGATED or PREDICTED rows. Only the
first two supply new jersey evidence. Existing resolved identities are kept.
The added font reader targets bright print on the dark team. Its four votes
must be separated in time and differ in appearance. Contrast and correlation
are heuristic filters. The identity confidence is a vote share, not a calibrated
probability. live_id uses evidence available to the new reader so far, while
player_id allows retrospective assignment. Upstream cached team and identity
labels can themselves contain future evidence. This is an offline evaluation.

### Fixed-clip findings

The original Windows cache matched the target in 20 of 60 frames. Regional
redetection supplied 40 boxes. Four usable votes at frames 658, 663, 666 and
669 resolved the identity on the last frame. Offline stitching labelled all 60.
A separate full-view CPU detector replay in a different environment showed a
score drop below the strong gate at frame 631. Changing suppression there did
not solve the dropout. The Windows comparison used cached regional proposals
for frames 580 through 710. It excludes the uncompleted Windows full-view rerun.

Across 590 marked player frames, coverage rose from 446 to 560 and correct
offline identities from 157 to 318. The original control FSM confirmed the
correct track on 14 of 60 positive frames and the improved replay on 19. The
improved run also made one false control assignment. Keep this path optional.
Results are exploratory. References were visually keyed with interpolation
and high-uncertainty boxes excluded. The later subset shares the same camera
and some players. It overlaps the end of the review sequence. There is no
independent game validation or exhaustive ground truth for global HOTA, MOTA,
IDF1 or precision. Review the two videos, per-frame audit, identity evidence,
tracking comparison and possession impact before deciding on defaults.
