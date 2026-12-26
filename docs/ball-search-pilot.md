# Causal ball search pilot

Run from the repository root with local detector weights. Supply an empty output path.
The CUDA option needs ONNX Runtime GPU with matching CUDA and cuDNN libraries on PATH.
Only the basketball specialist uses CUDA. The general detector stays on OpenCV CPU.

    python -m evaluation.ball_search_pilot PRIVATE_ROOT NEW_OUTPUT --cuda
    python -m evaluation.ball_search_score PRIVATE_ROOT NEW_OUTPUT
    python -m unittest discover -s tests -p test_ball_search_pilot.py

Keep both directories outside version control. Under PRIVATE_ROOT, labels.csv has
clip, game, frame, pts, action, state, u, v, diameter and uncertain columns.
Each clip is a separate sequence with unique increasing frame IDs and presentation
timestamps in seconds. Store 1080 by 1920 by 3 uint8 BGR arrays as CLIP/FRAME.npy.
Mark visible and partial examples with native pixel coordinates and positive diameter.
Leave the coordinates blank for occluded, absent and unresolved examples.
The scorer skips unresolved examples and includes uncertain estimates in the main results.

Search resets at each clip. The oracle uses the reference center and must be reported
separately. Other modes receive only pixels, time and detector responses. Identical
regions share inference within each frame. The ms field sums measured detector costs
for requested regions. elapsed_ms includes cache hits, so benchmark policies in
isolation to measure latency. The crops log contains the top decoded candidate at
a 0.05 floor for each crop. The change variant filters low pixel change around a
candidate and can reject true stationary balls. The camera variant estimates
translation only. No variant changes production tracking.

The scorer reports 8, 16 and 32 pixel tolerances. A wrong location counts as both
a missed ball and a false detection. Error percentiles include incorrect localizations.
Gap and false-run lengths count consecutive sampled frames within each clip.
The failures table uses 16 pixels. Cross-game comparisons require independently
reviewed sequences and enough distinct plays to support generalization claims.
