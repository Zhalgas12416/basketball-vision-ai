# C2BM: blind audit of retained indoor unmatched detections

Question: why do 215 false boxes remain after C2BL's approximate court gate? Before creating labels, freeze seed 5729, sample 32 unmatched observations uniformly without replacement and mix 16 matched controls from the same 25 frames. Local context images with yellow target only, no reference overlay, scores, or match status. Single visual reviewer; repeated observations of the same person not independent. The published GT tracks active players only; unmatched is not necessarily a nonperson. No new footage, inference, training, or relabeling. Matching status and max IoU were kept in a separate hidden manifest until blind labels were sealed.

| Blind visual category | Unmatched (32) | Matched controls (16) |
|---|---:|---:|
| Bench/staff likely | 20 (62.5%) | 0 |
| Official likely | 4 (12.5%) | 0 |
| Ambiguous/mixed/uncertain role | 7 (21.9%) | 0 |
| Player-like | 1 (3.1%) | 16 (100%) |
| Spectator/other | 0 | 0 |

Zero unmatched sampled boxes had IoU >=.5 to any annotated active player; 16/16 controls did. The dominant visual pattern is stationary, uniformed people standing/sitting in a row at the far sideline, rather than arbitrary background. Same uniforms make color-only role separation difficult; several overlapping bodies are ambiguous. This is a small observation-level audit, not actual validated role labels or a measured removal rate. A conservative long-duration static-occupancy cue restricted to near-boundary regions is the next cheapest hypothesis; test fixed and preserve active players, then validate on an independent camera. No further threshold tuning on this exposed sample. Two unit tests passed, sample and images local, labels sealed SHA256 cfd5ed080dd203efb926a3da82ecad294e732abbfa2e8270b1d063e15d704400. Source only.