# C2AQ | Adapter contracts only

    python -m pytest -q tests/test_c2aq.py tests/test_c2ap.py tests/test_c2ao.py
    python -S -m evaluation.c2aq collect

The second command must exit 2. No paths, activation flag, live providers, or model imports are wired. Only injected memory doubles were tested. No detector performance or GPU measurements follow from these tests.

## Checklist for a separately approved integration

1. Authorize a new integration and review the C2AO provenance, full-history, blind selection and quota gates. Independently seal the approved plan with C2AO canonical digest, including source order, native geometry, total decoded counts, exact rational clocks, ordered frame indices, PTS and SHA-256 of contiguous BGR bytes. Keep the seal outside mutable inputs. A matching digest alone does not certify rights or independence.
2. Bind the private frame interface to an approved immutable local source resolver keyed by game ID. Return the **measured** full-file SHA and the exact same source handle/path. Inject the existing prospective.video lazily at this boundary. Consume every stream to exhaustion, including unselected tails, and close on errors. Never publish on a decode mismatch.
3. Verify the trusted original YOLOX source checkout, clean import paths and base weights before constructing dependencies. Bind trainable_ball_trial as trial with its matching Torch runtime and original upstream and base arguments. Its create_model verifies the upstream commit, head and COCO weight digest before base loading. The trained checkpoint supplier must return immutable bytes for the requested arm. The adapter checks the C2AO SHA before factory or deserialization, then loads those same bytes as a strict bare state dictionary. Never wire test doubles into live evaluation.
4. Use one isolated worker on CPU or one current CUDA device with no other GPU jobs. The lock covers one process only. Reuse C2AP's sequential lifecycle with close in finally, C2AO tiles/select, and exclusive cache publication. Keep the existing synthetic-only gates intact. A new live wrapper needs a separate trusted cache namespace, runtime and source receipts, independently held digests and an approved replay path. Validate actual dependency compatibility, memory and timing before scoring. Stop on budget or verification failure. No fallback precision or model substitution.
