# C2BJ raw proposal headroom

Can the frozen C2AY detector produce enough geometrically useful player boxes to justify a separate acceptance study?

## Protocol

Use only the existing C2AY indoor TeamTrack source and 25 pinned frames at 6242 by 1080. Check the video, labels, original plan, cached specialist outputs and ONNX file by SHA-256. Use the existing six overlapping views, presentation timestamps and per-frame RGB hashes. Run the original C2AY tile loader on CPU. It resizes to 640 by 540, reverses RGB to BGR, pads the bottom with 114 and uses a float32 blob. Stop at 150 forwards or a 180-second capture timeout. The output directory must be new.

Copy every decoded model tensor before filtering. Write the compressed local cache and its hash before matching. Require exact reproduction of the old per-tile predictions through the original decoder. All scoring uses the reloaded cache. Ground truth never selects proposals for retention or ranking.

Discard invalid geometry and padding centers as in C2AY. Transform clipped boxes to native coordinates. No score cut, tile seam filter or suppression applies to the raw ceilings. Sort each target within each tile by objectness times target probability, breaking ties by original row order. Compare the first 20, 100, 300 and all eligible rows.

* Winner mode preserves C2AX semantics. The highest of the ten class scores must be a player action class 3 through 7 for players, or class 0 for the ball.
* Specific mode ranks every geometrically valid row by its best player action probability or its class 0 probability, regardless of the winning class. Its all-row result tests geometry alone. This secondary analysis cannot change the decision.

After pooling the six lists, count maximum one-to-one player matches at IoU at least 0.5. Count ball locations with any box center within 16 native pixels. Published ball visibility is unknown. These ceilings ignore false positives and cannot measure precision. The same exposed camera and frames do not establish generalization.

Proceed only to consideration of a separate acceptance study if winner mode matches at least 235 of 250 players using all eligible proposals and at least 225 using the first 100 per tile. Otherwise stop. No model adoption, training or threshold changes.

## Reproduction

Run from the C2BJ checkout with the existing C2AY and basketball-vision-ai sibling paths. Keep the original environment and local files.

```powershell
python -m pytest -q tests/test_c2bj.py tests/test_c2ay.py tests/test_c2ax.py tests/test_c2ba.py tests/test_c2bh.py
python -m evaluation.c2bj
python -m evaluation.c2bj --replay
```

The second command performs the one-time capture and scores it. Once the cache exists use only the last command. It checks the frozen inputs, seal and per-frame report without executing the detector.
