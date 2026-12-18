# basketball-vision-ai

Review basketball clips from a fixed camera. The pipeline tracks people and the ball, projects feet onto a calibrated floor plane and estimates team colours and player control. Temporary IDs can change during play. Jersey recognition, persistent identities, shot outcomes and verified box scores are future work.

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
| yolox | Local COCO weights | Associates person detections using predicted box overlap and motion. Officials and spectators may be included. Sports-ball predictions require review. |
| sam | Local SAM 3.1 checkpoint and optional GPU dependencies | Person prompt with RLE masks. IDs restart per chunk. Tested with a simulated predictor only. |

An optional `--ball-model weights/ball.onnx` runs a specialist on frames without an accepted ball. Use a raw YOLOv8 detection export with one output of shape `(1, 4+C, N)`, no built-in NMS, an RGB square input and strides 8, 16 and 32. Set `--ball-size` and `--ball-class` to match the export. The defaults are 640 and 0. Missing observations have null boxes. The ball stays in image space.

For a fixed view you can also use `--ball-roi U1 V1 U2 V2` to run YOLOX on a smaller area when no ball was accepted. Pick a rectangle in original pixel coordinates. This preserves more small-object detail inside the crop. Anything beyond its edges is invisible to this pass. Choose one fallback per experiment. Use `--ball-threshold` to change the default 0.35 gate. A returned box is a candidate until inspected.

### Fixed-camera ball fallback and measurement

For a dark orange ball at a fairly constant apparent size, try the CPU color filter. It needs no weights. Adjust the rectangle and diameter to the original video resolution. This example uses a 640 by 640 crop and a 32-pixel ball.

```powershell
& $python main.py track $video $marks $seeds --tracker flow --end 17 --ball-color-roi 1130 252 1770 892 --ball-diameter 32 --out runs/color-01
& $python main.py evaluate-ball runs/color-01/tracks.parquet data/annotations/court_02_ball.csv --tolerance-px 16
```

The filter rescales the crop to a 16-pixel ball. It scores each location by the mean orange response in a disk minus 0.8 times the mean in a surrounding ring. A new location requires at least 0.56. For up to 60 ms after a detection, a nearby peak can pass at 0.35. The search radius in ball diameters is 0.5 + 24 times the elapsed seconds. Raising `--ball-threshold` also raises the minimum for acquisition. These scores measure color contrast. They are uncalibrated and differ from model confidence scores. See `configs/config.py` for the defaults.

The detector leaves gaps when evidence is weak. Motion blur, hands, similar clothing, lighting changes and crop boundaries can all cause errors. A returned box uses the configured diameter. Never infer possession solely from these boxes.

To compare two runs, label the same original frame IDs in a private CSV. Record the centre in full-resolution pixels. Leave both coordinates empty only for confirmed absence. Omit ambiguous frames entirely. Example with invented data:

```csv
clip_id,frame_id,u,v
example,416,1200,780
example,428,,
```

The evaluator checks one cached ball row per label, including explicit gaps. A hit has Euclidean centre error at or below the tolerance. Visible labels with no box are missing. Larger errors are misplaced. Median error includes all boxes on visible labels. Only confirmed absences count towards false alarms. Frame coverage alone cannot measure localization quality. Keep a separate interval for evaluation after tuning.

### Optional SAM 3.1 experiment

Install CUDA PyTorch and the [tested API revision of Meta SAM](https://github.com/facebookresearch/sam3/tree/a922b94a49a24e442a452361d1cc661bd969d2f4) separately. Obtain the [access-controlled checkpoint](https://huggingface.co/facebook/sam3.1) through your own account. The local adapter requires BF16-capable CUDA and a local file. It offloads frames to CPU and processes bounded chunks. Peak memory on an 8 GB GPU remains unverified.

```powershell
& $python main.py track $video $marks --tracker sam --checkpoint weights/sam3.1_multiplex.pt --chunk-size 8 --end 8 --out runs/sam-01
```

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
