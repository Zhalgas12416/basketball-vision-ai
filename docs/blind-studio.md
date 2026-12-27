# C.2J | Blind Studio

This is a local Tk utility for the [frozen C.2I draw](prospective.md).
It never opens predictions, existing label sets or detector weights. It does
not choose frames from detector results. Only the operator's own draft is
restored. Use one window per session.

## Prepare and launch

Use Python 3.12 with the project's evaluation dependencies and Tk. On the
Windows project laptop the launcher also recognizes the adjacent original
checkout's packages. From the C.2J worktree use PowerShell.

1. Start with a private copy of [the template](../configs/prospective.empty.json)
   under `runs/c2j/manifest.json`. Keep all local files in ignored storage.
   Follow [the source and history checklist](prospective.md#local-setup-and-manifest-schema).
   Verify the recording IDs, canonical fixtures, history and independence
   evidence manually. Declare the seed and frame counts before viewing samples.
   Leave label paths and hashes blank. Missing full-video and reviewed-history
   hashes are computed locally. Existing pins must match.
2. If selection.json already exists, **skip the freeze command**. Otherwise
   freeze once using C.2I's official sampler. It refuses an existing draw.
   Keep the original selection file immutable. Open the manifest, not the
   selection file. Use a consistent private annotator ID to resume.

```powershell
& ".\Blind Studio.cmd" --freeze runs/c2j/manifest.json
& ".\Blind Studio.cmd" runs/c2j/manifest.json
```

Double-click **Blind Studio.cmd** to use the file picker. The module equivalent
is `python -m evaluation.blind_studio runs/c2j/manifest.json`.
Use `& ".\Blind Studio.cmd" --check` to check Tk startup without data.

First open verifies the full recordings, original IDs, source PTS and time
base and caches only selected 1920 × 1080 frames as lossless PNGs. Allow space
for a few GB for hundreds of real frames. Resume verifies the source hashes
again and checks each cached image before display. An invalid cache stops
review. Keep the original videos and drafts intact. Never draw another sample
to replace a difficult frame.

## Annotate

| Control | Action |
|---|---|
| Click or V then click | Visible center in ball mode |
| P then click | Partial center |
| N / O / U | Confirmed absent / hidden / unresolved |
| Mouse wheel / 0 | Zoom around cursor up to 8× / fit |
| 1–5 then drag | Player, referee, bench, spectator, ambiguous |
| Right-click | Select a box, repeat to cycle overlaps |
| I / B | Toggle inbound / boundary for the selected player |
| R then drag / C / Delete | Redraw / cycle role / remove selected box |
| E | Confirm all people reviewed and advance if ball marked |
| Left / Right / Tab | Back / next / next unfinished |
| Ctrl+Z | Undo up to 100 edits in this open session |
| Progress | Check missing labels and quotas for all games |

Use N only when the ball is confirmed outside the view. Occlusion, an
uncertain center and navigation never count as absence. The tool stays
on required player frames after ball entry. Label every person according to
C.2I and mark inbounders and boundary players. Drawing selects the new box.
Every box edit clears exhaustive review. Navigation leaves omissions pending.

## Export and verify

Draft changes and cursor are saved locally under `blind-<selection hash>`.
The manifest stays unchanged until you explicitly confirm **Export**.
Export requires complete rows and manual exhaustive reviews. It writes a
new directory with labels and a pre-export manifest snapshot, then atomically
replaces only the chosen manifest with updated paths and hashes. Existing
label sets are refused. The official preflight separately checks pooled
quotas and assets. Passing export alone does not establish eligibility.

```powershell
python main.py evaluate --diagnostic prospective --stage preflight --config runs/c2j/manifest.json
python -m pytest -q tests/test_blind_studio.py tests/test_prospective.py
```

Minimum three independent games, 40–50 role frames each, 1,000 reviewed
players, 200 visible or partial balls and 100 confirmed absences pooled.
Aim for 30 partials. If short, preserve this draw and stop before inference.
Use separate continuous clips for temporal validation.

Synthetic checks use mocked source clocks and manual test fixtures.
The export test runs C.2I's real preflight validators with the historical
registry and asset lookup mocked. It does not establish real independence,
operator speed, label quality or detection accuracy.
