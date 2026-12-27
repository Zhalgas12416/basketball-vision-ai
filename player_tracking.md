# Player detection and temporary tracking

Existing YOLOX runs retain the full-frame detector and original matcher by default.
Append these options to a track command using --tracker yolox.

| Option | Behaviour |
| --- | --- |
| `--player-views halves` | Full image plus two overlapping strips |
| `--player-views tiles` | Full image plus three smaller overlapping views |
| `--player-views supported` | Same views, but require corroboration or a strong tile score |
| `--player-height .12 .38` | Keep boxes between 12% and 38% of frame height, calibrated for one camera |
| `--rejoin-players` | Reuse a recent ID when motion, size and uniqueness support it |
| `--appearance` | Include the existing clean torso comparison in association |

Start with tiles on a new camera and measure the cost of extra nonplayers.
Choose height limits only from separate calibration frames. Avoid a fixed range
when the camera zooms or the near and far players differ substantially in size.
The optional rejoin pass preserves measured boxes. It does not fill missing
frames or confirm a jersey. Gaps above 0.8 seconds cannot rejoin by default.
Pan compensation remains experimental in the Python API.

## Reproduce a local comparison

Use a short sequence folder with native RGB PNGs named by integer frame ID
and times.json mapping each ID to presentation seconds. For example,
`{"0":0.0,"12":0.2}`. Supply per-frame CSV columns
`frame_id,x1,y1,x2,y2,role,subject`. Use player, other, or ignore for role.
Give each person a unique subject within the annotated sequence. Leave
subject empty for independent stills. Split disjoint intervals or give them
distinct subjects. Keep inputs and outputs under ignored runs/.

```powershell
python -m scripts.player_benchmark runs/sample runs/sample/labels.csv --height .12 .38
python -m scripts.player_benchmark runs/sample runs/sample/labels.csv --height .12 .38 --cached
```

The first command saves proposal JSON next to each image. The second reuses
those files. Regenerate after any image, detector or weight changes.
The benchmark holds the sequence in memory and compares modes on the same frames.
Player boxes match one-to-one at IoU >= 0.5 before counting remaining matches
to labelled nonplayers. Incomplete labels cannot establish global precision.
A stable link requires the same predicted ID on both successive annotations.
A switch compares successive matched IDs even across misses. A fragment counts
a return after missing one or more labelled observations. These are partial
reference counts and do not measure full-game IDF1 or HOTA.
