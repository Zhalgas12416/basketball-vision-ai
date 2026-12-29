# C2AR | TrackID3x3 indoor preregistration

Preparation only. No data reader, detector invocation or performance result.

    python -m pytest -q tests/test_c2ar.py
    python -S -m evaluation.c2ar collect

The second command must exit 2 before data access. The in-memory tests use invented boxes only.

Credit the [TrackID3x3 authors](https://arxiv.org/html/2503.18282v2), [OpenStarlab dataset](https://github.com/open-starlab/TrackID3x3/tree/ea0e641ee248b54369ac248c907fe8eecd579c41), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) unless otherwise marked. Check exceptions before use and credit modifications. No dataset redistributed. Git tree metadata only verified the three original Indoor/MOT basket_S1T1_pre, S2T1_pre and S3T1_pre text paths and blob IDs frozen in evaluation/c2ar.py.

After separate approval only:

1. Verify original bytes with verify_blob. Confirm exact video mapping, hash, native 1280×720 dimensions, clock, frame base, coordinate origin, box convention, ID and visibility semantics against publisher evidence. Supply explicit Schema for delimiter, origins, layout and exact trailing fields. Unsupported or uncertain conventions block evaluation. No default schema.
2. Parse all annotated frames. Freeze and independently seal the ordered selection and verified video PTS before any prediction. Select all if ≤100 per clip, otherwise nearest annotated ranks j × (N−1)/99 for j=0…99. No substitution. Require explicit exhaustive review and exactly six distinct active-player boxes per selected frame. Unknown or ignored rows on a selected frame block scoring. No skipping or inferred absence.
3. Verify pinned OpenCV Zoo YOLOX-S bytes. Use existing detect_frames on native full frames with player_views="full", no height filter, person score ≥0.5 and existing NMS 0.5. Supply one ordered post-NMS list per frame including explicit empty lists. No tuning, tracking or extra views.
4. Report per clip and pooled one-to-one maximum-cardinality IoU ≥0.50 matches using team_statistics.match. Precision is TP/(TP+FP), recall TP/(TP+FN), undefined denominators return null. Unmatched persons count against six-player precision even if legitimate bystanders. This external three-clip diagnostic cannot validate 5v5 performance or establish independent games.
