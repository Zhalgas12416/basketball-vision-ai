# C2AU | Fixed-confidence player recall recovery (S1)

**Both diagnostic gates passed on one exposed indoor 3v3 clip.** No model training, threshold sweep, production adoption, or generalization claim.

| 100 frames / 600 active-player references | TP | FP | FN | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Original C2AS .50 full-frame | 529 | 250 | 71 | 88.17% | 67.91% |
| C2AT fixed 0.50 m court gate | 529 | 18 | 71 | 88.17% | 96.71% |
| C2AU fixed .25 + protected court incumbent | 540 | 32 | 60 | **90.00%** | **94.41%** |

The single lower-threshold CPU pass retained identical .50 proposals on all 100 frames. 244 additional proposals fell in [.25,.50); 219 were rejected by the same published court calibration and margin, and 25 were appended (11 additional matches and 14 additional unmatched persons). No original matched reference or detection was lost or reassigned. The gate requires at least 540 correct references, precision >=.90 and no original matched losses. The measured candidate meets all three.

Original-model inference including setup 15.306 s; total measured path 16.181 s, excluding code preparation. Preserved original selected frame IDs and PTS and verified exact RGB hashes, checkpoint SHA, annotations, court calibration and original predictions. Actual low-pass cached before scoring; no retry/sweep. The isolated preregistration source commit is 2dbf1cc68a5adc1639e505e872f4d108a4e7cf64. Prereg JSON SHA256 38f08919349f5bbdec4119fa13cc2878bf4c8294307c44cde1648f3e90e069f4; low prediction cache SHA256 8206fef1a201fedc46c8325b8ba90ad6318ad9e0a656cc469af096a7260af660; report SHA256 0deff25d4e73c77eff4b36e02b4a1a99d44dc1ce6cd000abe9956dca8865c048. C2AS selection and original prediction pins, model and court blob are frozen in the code.

Run only from the separate evaluation worktree with the existing approved local assets in sibling C2AS, C2AT and original checkout. The command refuses an existing preregistration or output to prevent inadvertent repeat inference.

    python -m pytest -q tests/test_c2ar.py tests/test_c2as.py tests/test_c2at.py tests/test_c2au.py
    python -m evaluation.c2au

The result is a development diagnostic, on one fixed camera and temporally correlated 3v3 observations. The two other preregistered clips remain quota-limited. Freeze the policy and evaluate on untouched 5v5 footage before any adoption. No role labels for the unmatched people, no tracking or ball metrics. Credit [TrackID3x3 authors](https://arxiv.org/html/2503.18282v2) and [OpenStarlab](https://github.com/open-starlab/TrackID3x3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No footage or annotations redistributed.
