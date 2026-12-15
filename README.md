# basketball-vision-ai

Turn basketball footage into timestamped events and player box scores. The planned pipeline separates object tracking, player identity and basketball rules so that each stage can be checked independently.

## Day 1 · Reference frame

The first milestone is to reproduce a full-resolution frame from a stable view of the court. Calibration and inference come later. The [recording notes](data/README.md) explain how to extract the frame and check its coordinates.

## Set up a working copy

Use Git, Python 3.12 and FFmpeg. Run the commands from the repository root. This step requires no Python packages or GPU.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -V
New-Item -ItemType Directory -Force -Path data/raw_clips,data/reference,data/cache
ffmpeg -version
```

### macOS or Linux

```sh
python3.12 -m venv .venv
.venv/bin/python -V
mkdir -p data/raw_clips data/reference data/cache
ffmpeg -version
```

## Day 1 practice

Open [the projection exercise](practice/day_01.py) next to Exercise 7.3 in
the [lecture note](docs/day-1-lecture-note.tex). The two court positions
have the same X coordinate. Predict whether their horizontal pixel
coordinates will match. Fill in one expression, save and run again.

Use Python 3.12 with NumPy. For a fresh virtual environment, install
NumPy with its own interpreter before the first run.

```powershell
.\.venv\Scripts\python.exe -m pip install numpy
.\.venv\Scripts\python.exe .\practice\day_01.py
```

On macOS or Linux use `.venv/bin/python` and `practice/day_01.py`.
The examples use a synthetic homography and need no footage.

## What belongs in Git

Commit source files, tests, configuration without secrets and short experiment notes. Keep recordings, frames, annotations, model weights and generated results on your machine. The ignore rules exclude the contents of `data/` except for its README.

For each change, review `git status --short`, stage the specific files, inspect `git diff --cached` and run the relevant checks. Commit one working change at a time. Push to GitHub and confirm the new commit is visible there.
