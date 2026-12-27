# C.2 review and readiness

**Ready for code review and blind data preparation only. Hold production adoption.** No merge, inference, optimization or new data collection in this audit.

## Review in order

Eight open draft PRs, one commit each. GitHub base/head pairs and changed-file counts matched local Git. Each row builds directly on the preceding head, starting at `evaluation/c2-failure-audit` (`e688c9b3022ea4f7d4ac2b0d74ced99a5282203f`). Links on hashes show exact commit file lists. All branch names below have the `evaluation/` prefix.

|PR|Branch|Head|Files|Review focus and prior evidence|
|---|---|---|---:|---|
|[#1](https://github.com/Zhalgas12416/basketball-vision-ai/pull/1)|c2a-cached-role-selection|[1bf40881](https://github.com/Zhalgas12416/basketball-vision-ai/commit/1bf408817139d121007c5bd55cf71bab6327b824)|7|Cached role selection. 80.11% recall at 78.31% precision on exposed calibration. One game lost 51 matches.|
|[#2](https://github.com/Zhalgas12416/basketball-vision-ai/pull/2)|c2-dot-dec27-review|[fbcc457e](https://github.com/Zhalgas12416/basketball-vision-ai/commit/fbcc457e7aa0d9c50ad06703ed39e3a2ea2c7b96)|16|Archive only. Two reports, 13 inert .py.txt snapshots and one live protocol JSON.|
|[#3](https://github.com/Zhalgas12416/basketball-vision-ai/pull/3)|c2i-prospective|[9aa3f05d](https://github.com/Zhalgas12416/basketball-vision-ai/commit/9aa3f05d930537b6c4c5e4d7bd92e66227ce87ec)|6|Prospective CLI, empty manifest, capture and scoring. Real cohort blocked.|
|[#4](https://github.com/Zhalgas12416/basketball-vision-ai/pull/4)|c2j-blind-studio|[e6968e27](https://github.com/Zhalgas12416/basketball-vision-ai/commit/e6968e2701356458262a1a97fa29cca06ee828a4)|5|Blind Studio, launcher and atomic export. Synthetic checks only.|
|[#5](https://github.com/Zhalgas12416/basketball-vision-ai/pull/5)|c2k-court-audit|[cdf97952](https://github.com/Zhalgas12416/basketball-vision-ai/commit/cdf979521cae64ee57b6921b1440146e30dc0105)|3|Court audit. 83–68 from supplied events checks arithmetic only.|
|[#6](https://github.com/Zhalgas12416/basketball-vision-ai/pull/6)|c2l-player-gaps|[5a42f3ac](https://github.com/Zhalgas12416/basketball-vision-ai/commit/5a42f3ac6d8e50a3d1f561a39b43d28e45f87691)|3|Masked five-frame linear p95 0.02641 m. Only 40/3,247 provider runs met short-gap conditions.|
|[#7](https://github.com/Zhalgas12416/basketball-vision-ai/pull/7)|c2m-evidence-audit|[9d763890](https://github.com/Zhalgas12416/basketball-vision-ai/commit/9d763890ab18a8e5e7f682ce4402b9b93960dca3)|3|Synthetic event stress. Zero false confirmations, 87/168 missing events.|
|[#8](https://github.com/Zhalgas12416/basketball-vision-ai/pull/8)|c2n-ball-availability|[32a41231](https://github.com/Zhalgas12416/basketball-vision-ai/commit/32a412316db710dc8de1409d2fac1dbb2c87414d)|3|Flag census. Across three checked games 0/232,040 balls flagged detected. Stop here.|

Net 45 paths (44 additions, only main.py modified). The shared CLI adds opt-in c2-selection and prospective dispatch plus a prospective-only stage option. Default detector, identity, tracking and event paths are unchanged by inspection. Review diffs against each parent, never treat the tip as an independent change.

**Archive dependency.** Keep #2 snapshots inert, including partial C.2B. No Python imports of snapshots found. #3 reads and verifies [validation_protocol.json](../evaluation/c2_dot_dec27/validation_protocol.json) from #2. Preserve that file and lock if separating the archive. Never rename snapshots into executable modules.

[Player calibration](../evaluation/C2_PHASE2A.md) missed 85%. The [retrospective rescue](../evaluation/c2_dot_dec27/C2_DOT_DEC27_REPORT.md) reached 85.29% recall at 67.73% precision on 16 exposed games. Native-first ball fallback yielded 11 hits and 3 false positives on validation (78.6% precision), below 80%, and exceeded the development absence guardrail. Neither result demonstrates generalization. [K](c2k-court-audit.md), [L](c2l-player-gaps.md), [M](c2m-evidence-audit.md) and [N](c2n-ball-availability.md) test separate data or synthetic properties.

## Current regression and storage audit

At `32a412316db710dc8de1409d2fac1dbb2c87414d`, Python 3.12.14, 101 test modules screened for network, downloads, GPU, subprocess and media use. Model interfaces use mocks and local media fixtures are synthetic. No manual exclusions. **557 passed, 4 skipped, 244 subtests passed** in 23.98 s. Subtests are nested. The historical #1 count of 479 passes is superseded. Both torch and onnx were absent. Built-in skips were test_ball_fit.py lines 19 and 30 and test_ball_gates.py lines 9 and 34.

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
python -m pytest -q tests -rs --tb=short
python main.py evaluate --diagnostic prospective --stage preflight --config configs/prospective.empty.json
```

The last command correctly rejected the empty template with “Need at least three independent games”. No real assets or independent labels were validated here.

Git ignore checks covered runs/, weights/ and data/ samples. No tracked runs or weights. #1 checks snapshot and policy hashes. #3 checks protocol, history, selection, labels, assets and cache identity including revision and software. #4 checks source and cached frame hashes. #5 and #8 pin publisher inputs, #6 pins Parquet, #7 generates synthetic fixtures without an external input pin. No private hashes were recomputed. Ignore rules are location-dependent. Keep caller-chosen output paths under runs/ even where the CLI does not enforce it. Keep one revision and environment from collection through scoring.

## Minimum handoff

1. Use a fresh ignored runs/c2j directory. Copy configs/prospective.empty.json to runs/c2j/manifest.json. Register at least three new independent full native 1920×1080 games with increasing PTS. Follow [source and asset checklist](prospective.md) for stable game and recording IDs, provenance, complete history including re-encodes, old indexes, model and policy paths. Fix seed and counts before seeing predictions.
2. Freeze once. Skip the first command if selection.json exists. Use [Blind Studio](blind-studio.md) without proposals. Mark ball state on every selected frame and exhaustive roles on the 40–50 designated frames per game. Explicitly export. Require positive player and ball labels per game and pooled 1,000 players, 200 visible/partial balls and 100 confirmed absences. Aim for 30 partials. Never count occluded or unresolved as absent.

```powershell
& ".\Blind Studio.cmd" --freeze runs/c2j/manifest.json
& ".\Blind Studio.cmd" runs/c2j/manifest.json
python main.py evaluate --diagnostic prospective --stage preflight --config runs/c2j/manifest.json
```

3. Stop on any failure or shortfall. Preserve the draw. Only after successful preflight run the following once on the same revision. The frozen collector uses sequential OpenCV CPU inference. No GPU is required and VRAM was not measured. Do not retune on these games.

```powershell
python main.py evaluate --diagnostic prospective --stage collect --config runs/c2j/manifest.json
python main.py evaluate --diagnostic prospective --stage score --config runs/c2j/manifest.json
```
