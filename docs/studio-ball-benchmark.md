# Blind Studio ball benchmark

Use local paths outside Git. Create a split.json mapping each full recording
SHA-256 from Studio to dev, validation or test. Keep all sessions of a game
together. Different encodings of one game need manual grouping.

    python -m evaluation.studio_frames runs/studio split.json PRIVATE_ARRAYS
    python -m evaluation.studio_detect PRIVATE_ARRAYS PRIVATE_PREDS --cuda
    python -m evaluation.studio_sweep PRIVATE_ARRAYS PRIVATE_PREDS --cuda
    python -m evaluation.studio_sweep PRIVATE_ARRAYS PRIVATE_PREDS --cuda --final

Use new folders. Allow 6.22 MB per frame for BGR arrays. CUDA requires GPU
ONNX Runtime and matching libraries. Remove --cuda throughout for CPU.
The last command checks the frozen selection and writes test.json once.
Preserve split.json, labels.csv, complete.json, raw.jsonl and selection.json.
All raw data, labels and review images stay local.

## Initial run

Five sessions, four games, 65 clips. Development 975 observations (one
unresolved), validation 200 and test 460. No exact images shared across
games. 13 repeated negatives within one test clip had no effect on the
selected and baseline F1 when removed. Center-only evaluation, original
labels retained. Diameter estimates showed inconsistent scaling. No weight
training. Sparse samples cannot establish continuous trajectory quality.

Evaluated 18 cutoffs per policy using mean per-game development F1 within
16 native pixels. Wrong locations count as both a false detection and a miss.
Validation picked two wide views at 0.05 (F1 0.648). Test results below.

| Policy | Precision | Recall | F1 | Mean detector ms |
|---|---:|---:|---:|---:|
| Full 0.35 | .821 | .123 | .213 | 17.7 |
| Wide 0.35 | .785 | .238 | .365 | 35.9 |
| Selected wide 0.05 | .643 | .345 | .449 | 35.9 |
| Six tiles 0.35 | .695 | .402 | .510 | 107.5 |
| Six tiles 0.05 | .480 | .517 | .498 | 107.5 |

Times sum measured crop calls and exclude loading and video decoding.
Paired clip bootstrap 95% interval for selected minus six tiles at 0.35
was [-0.191, 0.058]. Only one final game. Keep the reference unchanged.
Post-test diagnostic using labels to choose among nine top crop candidates
at 0.05 found a match in 166/261 positive frames. Review missing candidates
and ambiguous labels before another trial. Reserve new games for future
confirmation. No production tracking changes.
