# C2BF: additive close-range shot review

**Result: synthetic diagnostic gate passed; not production approval.**

C2BE exposed three missed close-range attempts despite oracle ball and visible possession. The frozen challenger only adds a REVIEW/UNKNOWN candidate after a near-rim release and contiguous observed downward flight. Existing shot/pass intervals take precedence. No point credit or production code is changed. The proximity window is 1.5 rim widths horizontally and 0.5 vertically; launch window 2.5 horizontally and -1.5 to +2.5 vertically. Direct downward crossing must be within the central 76% of rim width; otherwise an observed near-rim point must be followed by at least .18 rim widths of downward motion, within 1.25 seconds. No bridge across missing frames or view changes.

Source: publisher's Sim2Rim dataset at revision 50f1b84c1645356bb713a9944f9be30e6bd72103, test annotation shard 0001; verified SHA256 2fc7412212d16c18f79d1562da90870cb7bbce8b7b22b0d0a4ae15c2d02a041e. All four FIBA clips in that shard (test_clip_0230010, test_clip_0240003, test_clip_0240008, test_clip_0240015) were chosen by metadata before individual event inspection. Distinct seeds from C2BE; pooled test event census was previously inspected, so this is a diagnostic test, not a pristine formal holdout. Oracle visible ball, rim stabilization and visible possession; no detector or video download. Event reference data are not fed into the recognizer. Frozen prereg SHA256 f1b9e860150213c16aea223f66b54dccf0ac65ed01f63c6ae266a5bbc67d0000.

| Metric | Baseline | Challenger |
|---|---:|---:|
| Reference shot attempts | 8 | 8 |
| Matched review candidates | 4 | 5 |
| Candidate recall | 50% | 62.5% |
| Unmatched candidates | 0 | 0 |
| Automatic point credits | 0 | 0 |

Exactly one new reference match (dunk, correct shooter); zero original matches lost, original candidates preserved verbatim. Four unit tests passed. This small synthetic sample does not establish real-game precision or recall. Do not tune this test set or promote the rule directly. Next independent test requires real measured ball, rim and possession observations with unseen annotated close-range shots and non-shot near-rim activity. No GPU, retraining, deployment or merge.