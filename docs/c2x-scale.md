# C.2X-scale | Fixed nine-tile WASB diagnostic

**No-go.** Tiling recovered one hit over full WASB and none over native. Only three predictions across 74 targets. Two were correct at 16 px (3.33% recall, 66.67% precision). Gates required 33/60 hits, 80% precision and at most one alarm on 14 confirmed absences. Only the alarm gate passed. End this WASB investigation. No production change.

Same two exposed development sources, 74 ordered triplets and 222 verified timestamps as [C.2X](c2x-wasb.md). Replayed pinned native and full controls from 23e680e without another full-view inference. The prior cache is order-dependent, bound by its digest and checked against each source group, visibility and native prediction. Same pinned model/config, first output, RGB, sigmoid >0.5 and weighted connected components. Nine 960x540 windows at x=0/480/960 and y=0/270/540, each mapped to 512x288. Native point = origin + 1.875 times centroid. Largest component mass wins, first component in first row-major tile on ties. No tuning. Context, edge effects and competing peaks also change with tiling, so scale alone cannot be isolated.

| Radius | Native TP/FP/FN | Full TP/FP/FN | Tiled TP/FP/FN | Gained/lost vs native | vs full |
|---|---|---|---|---|---|
|8|22/7/38|0/2/60|0/3/60|0/22|0/0|
|16|27/2/33|1/1/59|2/1/58|0/25|1/0|
|32|27/2/33|2/0/58|2/1/58|0/25|0/0|

Wrong locations count both FP and FN. At 16 px each method made one localization error. Native had one additional absence alarm on source B. Neither WASB arm fired on confirmed absences (A 0/2, B 0/12).

| 16 px subset | Native hits | Full hits | Tiled hits | Tiled wrong | Gained/lost vs native | vs full |
|---|---|---|---|---|---|---|
|A, 30 positives|11|0|1|1|0/10|1/0|
|B, 30 positives|16|1|1|0|0/15|0/0|
|Visible, 53|27|1|2|1|0/25|1/0|
|Partial, 7|0|0|0|0|0/0|0/0|

One RTX 5060 Laptop run, sequential batches of two. Same 74 targets, different view counts. No fresh native timing. Torch peak allocated/reserved 523.30/742 MiB in both WASB runs.

| Seconds | Prior full, 37 batches | Tiled, 333 batches |
|---|---:|---:|
|Preparation and control checks|7.097|8.696|
|Setup|2.241|2.232|
|Normalization and upload|0.241|2.039|
|Cold forward|14.369|15.113|
|Remaining forwards|1.623|16.617|
|Postprocessing and transfer|0.689|0.393|
|Wall inside runner|26.270|45.099|

Tiled GPU stage including setup 36.401 s, CLI 45.794 s. Even free forward passes leave 13.369 s at unchanged serial costs (3.37x ceiling for forward-only optimization, vs 0.451 s needed for 100x). Single runs include cold-start variability.

Use the local C.2X inputs and original ignored predictions.json from PR 16. No new downloads.

    python -m unittest discover -s tests -p "test_wasb*.py"
    python -m evaluation.wasb_scale --runs <local-project-runs-directory>
