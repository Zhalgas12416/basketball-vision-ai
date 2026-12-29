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

## Frozen result

The gate passed on this indoor sample. The first 100 class-winning player rows per tile could match 243 of 250 player references. The complete class-winning pool could match 250. Both exceed the prespecified minima of 225 and 235. This supports a separate acceptance study only.

| Rows per target per tile | Winner players / 250 | Specific players / 250 | Winner ball locations / 25 | Specific ball locations / 25 |
|---|---:|---:|---:|---:|
| 20 | 168 | 168 | 13 | 15 |
| 100 | 243 | 243 | 16 | 19 |
| 300 | 247 | 247 | 20 | 22 |
| All admissible | 250 | 250 | 22 | 25 |

The exact original per-tile outputs reproduced on all 150 views. The earlier player ceiling was 225 after the original confidence cuts and tile suppression, 224 after seam filtering and 222 after final suppression. The original output had 466 player detections and four ball location hits. The first 100 winner rows yielded 21 more potential player matches than the final ceiling across 15 frames. Ten frames tied. None decreased in count. This does not establish retention of individual players or isolate the effect of any single filter.

The top-100 pool alone contains 15,000 player proposals, 600 per frame. A policy achieving 225 true positives at 90% precision could retain at most 25 false positives. The uncapped winner pools contain 669,208 player rows and 144,006 ball rows. The specific all-row pool uses the same 1,029,278 geometrically valid rows for each target. Dense geometry can cover a ball position by chance. No operational precision, ball visibility, new camera result or deployment gain follows.

One CPU run used 150 forwards, 40.61 seconds in the original tile loop, 54.48 seconds through cache hashing and 56.59 seconds through scoring. The 23 focused tests passed. Cache-only replay reproduced every result. A separate local check used a subset-based matcher and lexicographic ranks to confirm all 200 frame, mode and budget combinations.

| Local artifact | SHA-256 |
|---|---|
| Frozen plan | `99192809ed84eb401372d2bb573f579117ebcb3dbce3496c69a0dc704f7f17eb` |
| Raw compressed tensors | `83086303d1eb2cae0c9d8e5072acaf64fc5a40c70eb1cccb9257b86760352465` |
| Report | `bc16472c42659172dab2dd59dad283e06e095478c6a798e7801b8f6556dc8f9a` |

The capture used commit `af6c908` with Python 3.12.14, OpenCV 4.14.0, NumPy 2.3.5 and PyAV 19.1.0. The seal checks the exact source bytes and dependency versions. This Windows capture had one CRLF at the last line ending of `evaluation/c2bj.py`. Git normalizes it to LF. For a fresh checkout replaying **this original local seal only**, restore that final line ending after checking the Git blob. This leaves the source semantics and seal unchanged.

```powershell
python -c "from pathlib import Path; import hashlib; p=Path('evaluation/c2bj.py'); b=p.read_bytes(); assert hashlib.sha256(b).hexdigest()=='8c2b5c2b5a3264f0a76421c9ccaa8e99a983fa1d7520c73906692779538076e6'; p.write_bytes(b[:-1]+b'\r\n')"
python -m evaluation.c2bj --replay
```
