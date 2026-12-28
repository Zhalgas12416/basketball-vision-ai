# C.2Q | Opt-in temporal holdout v2

[Draft PR #10](https://github.com/Zhalgas12416/basketball-vision-ai/pull/10) was created on 2026-12-28 at 07:00:52 UTC with verified opening head `d6445a6bc699ea3ca3bbc8c5f7d2c5074f0328b6` on C.2O. The [protocol](../evaluation/temporal_protocol.json) and [receipt](../evaluation/temporal_receipt.json) were the only two files in that commit. Publication preceded the strict cutoff **2026-12-29 00:00:00 UTC** (08:00 Hong Kong). The earlier local receipt time alone is insufficient. A delayed or unverified publication invalidates this freeze.

Use only completed games whose actual tipoff was strictly later. This supports a temporal comparison against the frozen assets. Teams, players, venues and camera styles can recur. This does not establish generalization or completeness of model training records. No old footage, reuploads, scheduled-only games, compilations or games already in progress at cutoff. The three staged Turkish games are ineligible.

## Prepare privately

Use a fresh ignored runs/c2q directory. Copy [the empty v2 config](../configs/prospective-v2.empty.json) there as manifest.json. Set paths as in [prospective](prospective.md) for the three pinned legacy indexes, five frozen assets and the original byte-identical 19-entry history file. Do not regenerate history. The two undated records remain quarantined with their known keys and hashes blocked. Leave history_complete false. Set history_reviewed_by to the actual reviewer after checking conflicts including aliases. V1 still requires complete history and uses its own unchanged protocol.

Follow the v1 per-game schema, supplying the full recording SHA-256 before freeze. Use stable game and recording IDs, origin and canonical local game date plus team IDs. Examine the actual official final result and contemporaneous tipoff evidence, rights and recording continuity. Record the private evidence references in independence_evidence and the mandatory occurrence object below. Set independence_verified only for a reviewed temporal claim. Do not certify if ambiguous. The software checks declarations, consistency and hashes offline. It cannot authenticate a person's assertions, a website or a clock.

Illustrative fields only, deliberately unverified:

```json
{
  "occurrence": {
    "status": "final",
    "time_basis": "actual_tipoff",
    "actual_start": "2027-01-10T19:04:00+08:00",
    "timezone": "Asia/Hong_Kong",
    "actual_start_evidence": "",
    "official_result": "",
    "final_score": [80, 74],
    "recording_evidence": "",
    "rights_evidence": "",
    "reviewer": "",
    "verified": false
  }
}
```

Use an official HTTPS result URL, home/away score, actual local RFC 3339 time with seconds and explicit offset, and matching IANA timezone. The offset must agree with the named zone on that date. Missing zone data fails closed. Never substitute upload or scheduled times. Only mark verified after human review.

## Frozen workflow

Keep seed 5729. Declare sample sizes before viewing predictions. At least three games, 40–50 exhaustive role frames per game, pooled 1,000 player observations, 200 visible/partial ball observations and 100 confirmed absences. Aim for 30 partials. Follow [Blind Studio](blind-studio.md) for labeling. Freeze once, then explicitly export after review.

```powershell
python -m evaluation.blind_studio --freeze runs/c2q/manifest.json
python -m evaluation.blind_studio runs/c2q/manifest.json
python main.py evaluate --diagnostic prospective --stage preflight --config runs/c2q/manifest.json
```

The direct sample stage is an alternative to Studio freeze. Never do both. Stop on any failure. Only after successful preflight and authorization for real collection:

```powershell
python main.py evaluate --diagnostic prospective --stage collect --config runs/c2q/manifest.json
python main.py evaluate --diagnostic prospective --stage score --config runs/c2q/manifest.json
```

V2 binds provenance to selection, label selection hashes, blind-v2 drafts and cache-v2 identities. The original collector, scoring, baseline-preservation rules and fallback thresholds are unchanged. Stay on one revision through scoring. The existing revision guard also prevents scoring old v1 caches at a new revision. Freeze JSON hashes use LF, the original receipt's v1 file hash uses CRLF, and v1 also retains its canonical JSON lock.

Synthetic checks: `python -m pytest -q tests/test_time_forward.py`. No real holdout was sampled or evaluated.
