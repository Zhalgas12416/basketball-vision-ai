# C.2AE | Camera-stabilized static-ball context

C.2AD independent human review of 19 selected hard nominations:
13 inactive/spare balls, three active game balls, three non-ball
objects. At original .35 confidence, five of seven were inactive and
two active. The recoverable false-selection ceiling on this selected
sample is five of seven at .35, not a general detector precision gain.
We test contextual evidence, never change the production tracker.

For each exact role candidate select the closest prior and next
already cached annotated frame in the same approved source/clip,
0.15–2 s away. Exclude other sources and clips. Verify collector,
label, native arrays, role-panel and receipt pins. ORB 1,800 points,
ratio .75, target candidate exclusion radius80 px, RANSAC homography
3 px, at least25 inliers and >=.35 inlier fraction, median error <=3.
37 neighbors existed (one case lacked an earlier neighbor); all37
registered. Role labels are consulted only after the fixed
features are computed.

First arm: map all cached >=.05 neighboring proposals to current
frame, take the nearest point; static evidence only when both temporal
sides have a proposal, span >=0.5 s and max displacement <=16 native px.
No registration or missing candidate is insufficient, not visual
absence. Only 18/37 neighboring frames had proposals. This arm flagged
3/13 inactive overall (2/5 at .35), zero active; all three actives
were insufficient. Nine inactive insufficient, one not static.

Second fixed complementary arm addresses the missing proposals without
new detection. Warp the exact neighbor grayscale image into target
camera coordinates; compare 25x25 grayscale template centered at
candidate against aligned ROI with +/-4 px search; require target
std>=8 and valid warp. Both sides, >=0.5 s span; normalized
cross-correlation >=.85 and best displacement <=4 px on each side
constitute static appearance evidence. No detection prerequisite.
All prior proposal evidence reproduced exactly.

| Role / evidence | Static | Non-static | Insufficient |
|---|---:|---:|---:|
| Inactive (13) | 10 | 2 | 1 |
| Active (3) | 0 | 2 | 1 |
| Non-ball (3) | 0 | 3 | 0 |

At .35, appearance identified 3/5 inactive, both active were non-static.
At .42, 3/4 inactive static, remaining one insufficient; the active
was non-static. 7 inactive with insufficient proposal evidence
acquired static appearance evidence. Proposal-static is a subset of
appearance-static here; do not claim independent combined gains.
No active was flagged on this **selected sample**, but there are only
three active examples and the data are already exposed. Stationary
active balls, holds, dead balls, free throws, inbounders and occlusion
may also be visually static. A stationary appearance is not proof
of inactive role. Never hard-reject active balls using this alone.

Next: freeze this signal and evaluate a fresh role-labeled cohort
with at least30 active incl stationary holds/inbounds and30 inactive,
multiple source games and exhaustive candidate role labels. Require
zero new active-ball losses, at least50% inactive reduction among
qualified candidate frames and report abstentions, coverage, per-game
results, latency and effect on event-critical recall. Combine
court context and temporal possession evidence only via separately
predeclared test; no deployment from current data. No model inference,
training, new video extraction or private assets uploaded.

    python -m evaluation.static_candidate_context --role-folder <folder> --panel-sha256 <pin> --receipt-sha256 <pin> --role-review-sha256 <pin> --manifest <manifest> --manifest-sha256 <pin> --labels <labels.csv> --raw <raw.jsonl> --complete <collector> --complete-sha256 <pin> --arrays <native-arrays> --out <new local report>

Nine synthetic tests passed; actual CPU-only fixed audit succeeded.
