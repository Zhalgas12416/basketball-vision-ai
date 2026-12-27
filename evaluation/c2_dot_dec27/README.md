# December 27 C.2 experimental archive

**Review-only; no production changes.** This package preserves the actual diagnostic source snapshots and aggregate result report from the December 27 CPU experiments, including negative results. The existing C.2A branch and draft PR were left unchanged.

- [Result report](C2_DOT_DEC27_REPORT.md)
- [Prospective validation protocol](validation_protocol.json) (not approved deployment defaults)

## Reproduction and safety

The snapshots are deliberately named `.py.txt` to avoid importing or executing experimental scripts by accident. They preserve the executed source from the completed local runs, with line endings and trailing blank lines normalized for Git unless explicitly noted. Do not run them in this tracked directory: they are written to save outputs alongside the script, and depend on private local caches and pinned earlier artifacts. A clean clone alone cannot reproduce the historical results without the authorized local data/weights. Copy the required snapshot into the corresponding fresh ignored run folder and rename it to its original script name; run from the repository root, with no GPU job running concurrently. Retain old caches and use them before regenerating inference. Do not overwrite completed run directories. Adjust paths only in a new local copy if reproducing a dependent run.

| Snapshot | Original local ignored run / source |
|---|---|
| ball_scale_reference.py.txt | evaluation/ball_scale.py (original unfinished Codex Phase 2B reference; helper functions used by the two CPU scale diagnostics; CLI score path was incomplete, not production) |
| diagnostic_cpu.py.txt | runs/c2b-dot-cpu-20261227-212910/diagnostic_cpu.py |
| locked_fullframe.py.txt | runs/c2b-dot-fullframe-20261227-215539/locked_fullframe.py |
| candidate_oracle.py.txt | read-only in-memory full-frame cache audit; captured command, no saved source in original run |
| raw_topk.py.txt | runs/c2c-dot-topk-20261227-2321/diagnostic.py |
| compression_replay.py.txt | runs/c2c-dot-topk-20261227-2321/compression_replay.py |
| verification_replay.py.txt | runs/c2c-dot-topk-20261227-2321/verification_replay.py |
| ebard_diagnostic.py.txt | runs/c2d-dot-ebard-20261227-2338/diagnostic.py |
| complementarity.py.txt | runs/c2d-dot-ebard-20261227-2338/complementarity.py |
| player_union.py.txt | runs/c2e-dot-player-union-20261227-2347-retry/diagnostic.py |
| player_rescue.py.txt | runs/c2f-dot-player-rescue-20261227-2349/diagnostic.py |
| rescue_ceiling.py.txt | runs/c2g-dot-rescue-ceiling-20261227-2350/diagnostic.py |
| rescue_loogo.py.txt | runs/c2h-dot-rescue-loogo-20261227-2352/diagnostic.py |

For scale reproduction, the original local partial `evaluation/ball_scale.py` is required; the archive includes that source only for provenance. It is not part of the production import path. CPU ball runs used the installed OpenCV 4.11 / NumPy 1.26.4 environment; player replay required the original cache identity OpenCV 4.14.0 / NumPy 2.3.5 / Pillow 13.0.0. Follow the report's source separation and pinned input checks. No model training or new inference is needed to inspect this archive.

Raw private footage, annotations, weights, candidate tensors, per-frame hashes/results, and generated images remain local. Only source snapshots, aggregate metrics and the prospective protocol are included here. No production integration has been approved.
