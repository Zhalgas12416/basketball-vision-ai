# Validation and consolidation

The `v3-integration-baseline-3e48605` tag pins the experimental integration baseline. The `validation/v3-frozen-benchmark` branch holds the validation protocol. Keep source footage, annotations, fitted camera data, benchmark manifests and unpublished results in the private local workspace. Preserve the existing experimental branch and require explicit approval before merging into production.

## Evaluation modes

| Mode | Inputs allowed during inference | How to report it |
| --- | --- | --- |
| Autonomous baseline | Native video, camera setup, frozen perception and default event rules | Report confirmed and review-inclusive metrics with separate denominators. |
| Autonomous adaptive | Baseline inputs plus bounded, source-backed recovery | Compare with the autonomous baseline on identical native frames. |
| Scoreboard-assisted | Automatic inputs plus a configured score overlay reader | Report separately with scoreboard provenance. |
| Manually reviewed | Automatic outputs plus human decisions | Separate reviewed contributions from automatic contributions. |
| Oracle | Independently labeled intermediate states | Use for failure isolation and downstream logic checks. |

When building an independent reference, inspect continuous source before reading the ledger. Record native frames and presentation times for positives, visibility limitations and examined intervals where no event occurred. Mark unexamined intervals unknown. Retain separate fields for attempt, outcome, shooter and value so a visible attempt can be labeled even if its outcome or identity is uncertain. Keep scoreboard readings out of the primary reference and use them as a separate discrepancy check. A source with a visible overlay can support a scoreboard-excluded replay, while a verified overlay-free source and cache are needed to test visual leakage.

Set `--require-autonomous` on `evaluation.verify_video_run` for autonomous benchmark claims. The verifier inspects the event summary, sidecars and event provenance, including older assisted ledgers that use an automatic label. Verification of score masking and the perception inputs remains a separate source check.

Use `coverage_intervals` in the event replay reference to declare exhaustive frame intervals separately for each event type. Each interval is a closed pair of native frame IDs. Explicitly labeled events outside those intervals can measure recovery of selected positives. Precision and F1 are available only for exhaustive intervals. The report exposes predictions crossing a coverage boundary and signed boundary errors on matched events.

Supply `scoped_box_score` with independently counted `teams` and `players` totals for those same event-specific windows. Each statistic requires coverage of its contributing event type. The report identifies included confirmed events and excluded boundary events, and preserves unavailable statistics. Use `box_score` for whole-interval totals.

## Specialized mechanisms

| Mechanism | Classification | Scope and promotion evidence |
| --- | --- | --- |
| Blue-team shot attribution | Recording-specific experimental diagnostic | Depends on light jerseys with blue print and a configured team. Compare against kit-independent readers across games while holding release evidence fixed. |
| Dark-zero-team shot attribution | Recording-specific experimental diagnostic | Restricted to an isolated zero on a dark jersey. Track continuity and opposing jersey controls are insufficient to generalize across numbers. |
| Blue-team rebound attribution | Recording-specific experimental diagnostic | Uses a configured blue-print kit. Verify identity continuity and duplicate claims across multiple players and games. |
| Dark lower-leg veto | Recording-specific experimental diagnostic | Leg appearance varies with uniform, viewpoint, lighting and occlusion. Require paired referee rejection and player retention on independent games before considering a shared role policy. |
| Rim backfill | Promising, insufficiently validated | Uses observed below-rim anchors. Measure coverage and false confirmations on independently labeled contact and non-shot windows. |
| Rim lateral recovery | Promising, insufficiently validated | Searches a bracketed gap using appearance and camera geometry. Measure unused or wrong recovered positions as well as net event changes across games. |
| Shot launch recovery | Promising, insufficiently validated | Bounded native-frame recovery around observed flight. Test shooter assignment and interference cases on scoreboard-free footage. |
| Outside-rim review | Promising, insufficiently validated | Produces evidence for uncertain misses and rebounds. Measure false attempts, possession errors and dead-ball confusion before crediting statistics automatically. |

Maintain these strategies as opt-in until evaluation supports promotion. Keep current CLI entry points during consolidation. A future versioned profile should resolve both entry points to one configuration and export the resolved configuration. Start shared recovery orchestration with request identifiers, native windows, search regions, provenance, deduplication and a non-recursive budget. Preserve the existing observation tables and event exports during the migration.

## Regression gates

- For changes outside the default path, require byte-identical baseline machine-readable data outputs on the frozen regression input, excluding explicitly versioned metadata changes.
- For new confirmation logic, retain every independently verified existing credit on the same input or document the exact corrected baseline error. Compare confirmed and review-inclusive results separately.
- Verify native timestamps, evidence linkage and box-score reconciliation. Report wall time, memory and request counts using the same inputs and instrumentation for each configuration.
- Final numerical reliability targets require an exhaustive independent baseline. Keep the initial made-shot subset, selected transfer plays and assisted runs available as diagnostics. Exclude them from estimates of complete event accuracy.

Use separate focused branches for validation, appearance policy, recovery orchestration and event logic. Introduce one change at a time against the frozen validation protocol, then use fresh recordings for generalization claims.

## Event failure isolation

For a source-verified missed attempt, replay the native interval on the frozen camera, player and ball data. Inspect both raw detector proposals and accepted observations. Mark any supplemental ball centers directly in the source and keep them in an oracle copy. Compare the unchanged rules on the frozen input, source centers on empty frames, source centers on rejected frames and the combined centers. If the source supports a release actor, supply that field separately and compare again. Keep any copied camera registration in a separate continuity diagnostic. Compare each provisional outcome with the visible ball exit, preserving uncertainty about deflections, the net and post-contact possession.

The frozen autonomous shot path emits hypotheses for review. Confirmed shot credits require a distinct evidence source in the current implementation. Record the absence of an autonomous confirmation rule separately from failures to detect an attempt. Measure contextual statistics the same way by separating event detection, player attribution and eligibility for statistical credit.

## Rim detector scheduling

Replay a verified dense autonomous run to compare fixed-stride probes with a single expansion around directly observed probe hits. The dense control must reproduce its original raw and accepted ball decisions and the event ledger. Each probe phase has a uniform comparison with the same call budget. The replay preserves primary detections and rebuilds ball reconstruction, possession and the event ledger on the retained proposals.

```powershell
python -m evaluation.rim_schedule_replay $denseRun $sourceReference $comparisonDirectory --stride 4 --radius 3
```

The report counts simulated detector calls. Use a fresh native run to measure processing time and confirm behavior on another recording. Review retention across all probe phases, and keep confirmation metrics separate from review proposals.

The opt-in lateral search prioritizes adjacent accepted brackets. It can also span intervening accepted observations when the same registered view contains an unresolved gap and an observed exterior exit. The search only adds observations in empty frames and its hypotheses remain in review.
