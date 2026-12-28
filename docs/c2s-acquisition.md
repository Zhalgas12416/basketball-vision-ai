# C.2S | Temporary control evidence

## Fixed plan before scoring

Replay only one frozen moving-camera cache. Leave the five-frame FSM and all credits untouched. Reuse ball_evidence (chest radius 0.32, unique margin 0.06) over all role boxes, treating inactive/nonplayer boxes as exclusion evidence. Use raw centres only when accepted, finite and DETECTED. A rejected raw observation is a barrier. A prediction with no raw measurement counts only as a missing tick, never as a support. Never read its estimated xy.

At the current measured support, emit REVIEW for three consecutive supports or for two separated by exactly one or two missing ticks. Same temporary track, active role and known team throughout, with matching analytics player, strictly increasing time, total span at most 120 ms, consecutive native frame IDs, same clip, same nonempty camera anchor and overlapping adjacent owner boxes. Reject explicit cuts, contradiction or uncertainty. Suppress output on already assigned rows. No name, team credit, interpolation or state change.

Synthetic positives: three ticks at 25/40/60 ms, one missing at 40 ms and two missing at 40 ms. Hard negatives: isolated or only two adjacent observations, owner, role or team change, ambiguous team, official, contest, free ball, missing player, rejected raw measurement, long gap, skipped frame, reversed time, camera or clip break, box jump, predictions only, assigned endpoint. Require all synthetic checks, at least one of three exposed pending rows, zero loose proposals and unchanged baseline. No additional sweep.

## Exposed cache results

**Narrow diagnostic gate passed.** Read-only scan of 9,000 aligned ticks yielded 19 provisional rows (11 consecutive, 8 across missing ticks), all originally pending. These rows can overlap. They are not 19 independent possessions. Only one intersects the selected checks. Precision on the other 18 is unknown.

|Selected reference group|Samples|Frozen controller|Provisional review|
|---|---:|---:|---:|
|Positive, pending|3|0|1|
|Positive, missing|6|0|0|
|Positive, unassigned|3|0|0|
|Loose negatives|4|0|0|

The qualifying pair had two same-track raw measurements 100 ms apart with two missing ticks. The cached team agreed with the reference. There was no persistent name, so correct individual attribution is unverified. One pending row had only one support. The other had three direct supports but no eligible team. Across all 16 samples, raw evidence was NEAR on three, missing on six and FREE on seven. No threshold changes.

The frozen controller rows (one PLAYER_CONTROL and one CONTROL_GRACE) remain unchanged. The diagnostic compares the timeline in memory before and after the scan, suppresses already assigned windows and never invokes scoring or writes credits. It does not independently recompute a box score. The original state uses filtered centres on accepted observations. This side check uses only accepted raw measurements and never feeds them back. The camera table supplies registration anchors, not an exhaustive cut annotation. Unmarked cuts, misclassified officials, detector errors and same-team ID swaps remain possible. These previously inspected, correlated checks cannot estimate real recall or establish a safe deployment threshold.

## Reproduce locally

Use the frozen integration manifest and selected control JSON with their independently retained SHA-256 values. The two directory arguments refer to the original pinned analytics and perception directories. Keep all inputs private. Do not derive expected digests from untrusted replacements.

```powershell
python -m evaluation.acquisition_audit --manifest "$manifest" --manifest-sha256 "$manifestPin" --analytics "$analytics" --perception "$perception" --references "$references" --references-sha256 "$referencePin"
python -m pytest -q tests/test_acquisition_audit.py
python -m pytest -q tests -rs --tb=short
```

The CLI verifies exact path, byte count and hash for the timeline, players, ball trajectory, team timeline and camera geometry Parquets. It checks joins on native clocks and temporary IDs. Only after candidate generation does it load the scored reference rows. Output is aggregate JSON on stdout. No footage, pixels, weights, training or inference required.

All 28 focused synthetic tests passed. The offline suite passed 619 tests plus 244 subtests with four training-environment skips.
