# C2BP: two-sided optical-flow support for raw recovery

**Frozen diagnostic failed; no adoption.** C2BJ showed potential raw proposal headroom, C2BN/BO improved role rejection, but recall remained below 90%. Test whether paired motion from C2BO disjoint midpoint detections supports genuinely observed raw candidates on 23 interior original C2AY frames. Native video PTS/pixel hashes, original input hashes, no target annotations used for selection. Existing player_motion.flow_box unchanged on measured grayscale steps every <=3 native frames, separate forward/backward starts from static-screened midpoint detections; pair at IoU>=.5 via existing assignment. Only accept actual specialist winner top100 raw proposal with >=.5 IoU to both predictions, same seam, court and static checks, and no overlap>=.5 with retained detections. Keep all baseline boxes untouched. Offline noncausal contrast, exposed same camera; no new inference, training, new video or GPU.

| Metric | Prior static | Two-sided flow rescue |
|---|---:|---:|
| Player matches | 203/230 | 203/230 |
| Unmatched | 84 | 85 |
| Recall | 88.26% | 88.26% |
| Precision | 70.73% | 70.49% |

144 forward, 139 backward propagated boxes, 81 paired. Exactly one added raw proposal, unmatched; no baseline matches lost. Gate >=3 net new matched, zero lost, and >=80% added precision failed. Temporal evidence did not reliably recover missing players at this sparse anchor interval. Do not tune this exposed source; obtain stronger measured detections or denser independent observations. The method may be useful elsewhere but is not justified by these data. 12 focused tests passed, 18.65s cached CPU processing, zero detector forwards. Prereg SHA 31ad63029c90aab0a6e1e2452c9b9e97cc667ccbdfcc7eb48f49faeb3f3f56fa; predictions 3c1be739f4cb4008c193a657fd6676caddddb5271b01dd123b2d0f59119b1899. No source video, labels, weights or caches committed.