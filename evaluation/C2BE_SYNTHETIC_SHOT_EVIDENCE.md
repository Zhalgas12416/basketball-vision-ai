# C2BE: shot-evidence isolation on external synthetic FIBA plays

Question after C2BD: does poor shot coverage mainly come from possession or downstream rim-flight rules? Use the same four exposed Sim2Rim FIBA simulation clips (distinct seeds), exact ball boxes only when publisher declares visible, exact role/ID boxes and visible rim annotations. No real media, models, training, threshold sweeps or production changes. Two fixed arms: cached C2BD chest possession vs exact simulated player holder/flight state restricted to visible ball and visible holder. The latter is an oracle with perfect possession information, not a feasible automated result. Both use identical existing shot recognizer and review-rim approach functions. No shot outcome, point value, timestamp reference or scoreboard passed to recognition. Local rim stabilization uses exact visible, nearly untruncated rim center and width, with a 2-D similarity transformation to the first visible rim within camera shot/side; no floor homography on airborne ball. This is an oracle rim-relative diagnostic, not the actual camera-registration stack. Break at view/rim changes; require exactly one eligible rim per frame. No sparse-rim extension. Preserve existing pass precedence. All candidate caches sealed before scoring against source shot release-to-outcome intervals via existing ordered one-to-one overlap matcher. Every candidate is REVIEW, no autonomous point credit.

| Metric | Cached chest FSM | Oracle visible possession |
|---|---:|---:|
| Reference shots |9|9|
| Proposed review candidates |6|6|
| Matched by interval |6 (66.7%)|6 (66.7%)|
| Correct shooter among matched|1/6|5/6|
| Unknown shooter|4|1|
| Correct outcome among matched|2/6|4/6|
| Unknown outcome|4|2|
| Wrong known outcome|0|0|
| Unmatched review candidates|0|0|
| Pass-suppressed candidates|0|0|

All nine reference intervals had some rim and measured ball support. Per-clip matched counts 2/3, 2/4, 1/1, 1/1 for both arms. No claim of precision/recall on a basketball population; the cohort is four 30-second simulations and selected for FIBA geometry, not independent real recordings. The exact-holder arm produces a substantial attribution improvement but no increase in shot candidate coverage. Downstream shot hypotheses must improve independently of detector and possession.

## Three missed cases with oracle possession

| Miss | Reference outcome | Release-to-outcome frames | Joint ball/rim support | Longest jointly supported run |
|---|---|---:|---:|---:|
| Dunk | MADE |2|2/2|2|
| Reverse layup | MISSED |20|20/20|20|
| Layup | MISSED |76|73/76|51|

Release and outcome frames jointly supported for all three. This establishes that missing detector/rim observations do not fully explain the misses. The current arch/release constraints are a plausible culprit (dunk supports only two total release/outcome frames; close shots need not rise far above the rim). This is a post-hoc failure hypothesis, not a proven isolated cause or license to tune on these clips. Next: new distinct simulator seeds, explicitly predeclared close-range candidate evidence without automatic credit; evaluate false alarms as well as recoveries. Keep real-game validation separate.

Verification 26 CPU tests passed plus 9 subtests. Reproduce `python -m evaluation.c2be` once; read-only `python -m evaluation.c2be --diagnose` explains missing cases without rerunning. Input C2BD report SHA `07503ec4c50bb88894d0a40520739a3b761c4c045603e67bb1f18ca2bc5923d7`; C2BE prereg `fba0d659724cd9012c98280bd14823f32d5ab39c5367755c897e3a7936e4508f`, report `5601431b3c376704f3707a264ed74e42063e5ccc1e4191a97b07342948667bbd`. No raw data, weights or cache committed; no merge.
