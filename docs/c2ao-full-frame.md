# C2AO | Prospective full-frame preparation only

From the repository root with Python 3.11+, NumPy, IANA time zone data and pytest:

    python -m evaluation.c2ao synthetic
    python -m pytest -q tests/test_c2ao.py
    python -m evaluation.c2ao collect

The last command must return 2. There is no file input, real collector, Torch import or model loading. The CLI checks one synthetic border detection and separately exercises scoring with fabricated paired records. No printed number measures a detector. This does not change C2Q or constitute a new holdout result.

## Freeze

The canonical LF UTF-8 JSON in evaluation/c2ao_protocol.json pins the supplied AJ treatment and AL complete SHA-256 identifiers. Actual checkpoint bytes have **not** been verified in this preparation step. No other arm, fallback, threshold search or union. The Python harness checks the protocol hash. It selects only named pure functions from the two hash-pinned local Python sources at PR 34 to avoid importing video, Parquet and inference dependencies. These functions reuse the existing date, source collision, manual label and ball evaluation semantics with C2AO's own cutoff. Changes to either helper source require review.

## Future handoff, requires separate authorization

1. Lock a new C2AO-only source registry and history receipt, including all prior exposures, alternate encodings and reserved fixtures. Do not use the synthetic history or consume C2Q holdouts. Require an independent reviewer to verify rights, full-game recording, source hash, canonical game and recording IDs, fixture, actual start and official result. Both actual tipoff and recording start must be strictly after 2026-12-29 15:22 HKT (07:22 UTC). Recording must cover tipoff. For prospective claims also require documented publication before the games. Unknown lineage disqualifies a game.
2. Before labels or predictions, fix at least three independent games, counts, source order and the selection receipt. Reuse the existing prospective sampler with seed 5729 and blind Studio workflow in a separate namespace. Pin native 1920×1080 BGR pixel hashes, decoded frame indices, exact source PTS and time base. Use the ball-only projection of the reviewed rows (frame, source_pts, state, u, v). Independently seal selection and label hashes. No prediction-assisted edits. Score every scheduled row. If pooled visible + partial <200 or confirmed absent <100, report insufficiency. No selective top-ups.
3. Verify real checkpoint bytes against the frozen identifiers **before** loading, then verify the one-class architecture, decoded tensor layout and BGR preprocessing against trainable_ball_trial. Run sequentially. Both arms see the identical eight native 640×640 tiles, y-major then x-major. No label coordinates enter tiling. Use all 8,400 rows per tile, finite float32, in-range probabilities, local center in [0,640), width and height in (0,640]. Allow border-crossing boxes. Return the original decoded center plus tile origin without clipping or recentering. Highest objectness × ball probability at least 0.35 wins. Exact ties retain the first tile then first raw row. Otherwise abstain.
4. Seal prediction cache separately before unblinding. Bind protocol, source order, verified frame pixels and timing, arm hashes, exact runtime and code revision. Keep independently trusted artifact hashes outside the mutable cache. Synthetic self-hashes only test plumbing. No private records in Git.
5. Report each game and pooled counts. Primary hits are within 16 native pixels inclusive. Also report 8 and 32 px. Wrong location adds FP and FN. Confirmed absence alarms add FP. Occluded and unresolved are outside accuracy denominators, with outputs reported separately. Report visible and partial recall, AL gains and losses against AJ on the same rows. Undefined rates remain null. Pooled gate per arm is precision ≥80%, recall ≥60%, absence alarm rate ≤5%. No post-holdout tuning or automatic deployment. Earlier guided-crop IoU scores are not comparable.
