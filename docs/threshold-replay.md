# Repeat a fixed-grid threshold experiment

Use this benchmark only for the B.1 basketball specialist on the six fixed tiles.
It does not alter the tracker, detector, events or production defaults. Run from
the repository root with the private data layout in ball-search-pilot.md.
Use a local path outside Git. CUDA requires the same ONNX Runtime, CUDA and cuDNN
environment as the original B.1 benchmark. Omit --cuda for a separate CPU cache.

    python -m evaluation.threshold_replay PRIVATE_ROOT PRIVATE_CACHE.npz --cuda --thresholds 0.15 0.35 0.50
    python -m evaluation.verify_threshold_replay PRIVATE_ROOT PRIVATE_CACHE.npz --cuda --thresholds 0.15 0.35 0.50

Run the first command once to build the file and again to reuse it. The second
command runs fresh inference for each threshold, including unchanged frames,
and fails on any score or selected point disagreement. It reports validation,
model warmup, replay and fresh execution separately. Use an external wall clock
for process startup. A repeated sweep has a different cost from a first run.

## Validity

The specialist already returns only the highest-scoring valid candidate per
tile above 0.05. Raising the cutoff cannot expose a higher candidate in that
same tile. We can therefore apply a new cutoff to the maximum of six stored
scores. Ties retain the first tile. No temporal features or future frames
participate in this selection. Rows must be contiguous per clip and ordered
by frame and timestamp. Labels enter only the scorer and are read again on
every run. Keep the annotation revision and train/test split with the report.

The manifest hashes frames, model, detector and replay source. It also includes
the backend, software versions, timestamps, layout and confidence floor. The
loader checks the content checksum and refuses mismatches. Use a new file
when dependencies change. A GPU driver or hardware change requires a fresh
verification. Never reuse this representation for different crops, motion
policies, class selection, preprocessing, lower thresholds or tracking changes.
Recompute those observations. An input change during capture aborts the build.

The pre-existing B.1 pilot already shares identical crops inside a run.
Comparing twelve independent inference passes with one cached sweep measures
the cost of rerunning a detector for each configuration. It does not measure
a speedup over every existing benchmark, a new video or the full application.
