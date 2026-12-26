# Basketball Vision Studio

Double-click **Annotation Studio.cmd** on the configured Windows machine.
Alternatively run `python -m evaluation.annotation_studio` with Tk, Pillow and
PyAV (including libx264rgb) installed. No server or GPU is required.

1. Choose a local recording. Select a number of non-overlapping random clips,
   duration per clip in seconds and frame step. Step 1 labels every frame.
   Sampling covers the entire video, including stoppages and replays.
2. Click **Create random clips**. The app hashes the original and creates
   silent, native-size MP4 clips lossless with respect to decoded RGB. Leave
   space for large files. Start with five 3-second clips at step 6.
3. Click the ball centre to label and advance. For an estimated diameter
   drag from centre to edge by at least three original pixels. Press P first
   for partial visibility. A simple click leaves diameter null.
4. Use O for fully occluded, N for absent, U for unresolved. These store
   no coordinates. D skips without labeling, A goes back. Z undoes the last
   edit in this session. Mouse wheel changes the magnifier.
5. Space previews the clip from the current target. Playback is for context
   and may be slower than real time. Brackets inspect adjacent frames.
   Escape or Target returns to the selected sample. Only targets can be labeled.
6. Each edit atomically replaces annotations.json inside runs/studio/<session>.
   Use Show JSON folder to locate it. Resume latest or open the JSON file to
   continue. Keep the clips beside the JSON. Only edit from one window at once.

## Reading saved work

The manifest includes a game filename, SHA-256, native dimensions, random
seed, time base, clip PTS arrays, sampling indices and a labels object keyed
by zero-based sample ordinal. An omitted sample has no annotation.
Labels contain zero-based clip and clip_frame, original source_pts ticks,
pts in seconds, state, u and v in native pixels from the upper left and
optional diameter. Elapsed game-video time is (source_pts - origin_pts)
times the rational time base. Join by source hash and source_pts. Clip frame
is not a global game frame number. Read time in presentation order.

This is a blind ball dataset, not the older pilot CSV. Before scoring,
handle null diameters separately for diameter-normalized errors. Do not
compute continuous gap lengths across skipped frames. Split by game before
tuning. Keep the original recording, sessions and any exports private.
