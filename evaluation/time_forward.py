"""Opt-in C.2Q provenance checks. No network or media decoding."""

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from evaluation import prospective as p

FREEZE = "a7bcdf74ac8a49c3cf62b5ff860312bb568b1df5ec56320093c492e7f54c5b2e"
CUTOFF = datetime(2026, 12, 29, tzinfo=UTC)
ROOT = Path(__file__).parent


def frozen_file(path, pin):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    p.require(hashlib.sha256(data).hexdigest() == pin, "Changed temporal freeze file")
    return json.loads(data, object_pairs_hook=p.unique)


def frozen(cfg):
    protocol = frozen_file(ROOT / "temporal_protocol.json", FREEZE)
    receipt = frozen_file(ROOT / "temporal_receipt.json", protocol["receipt_sha256"])
    p.require(
        cfg.get("freeze") == FREEZE
        and cfg.get("version") == 2
        and cfg.get("history_complete") is False
        and cfg.get("history_sha256") == receipt["history"]
        and type(cfg.get("seed")) is int
        and cfg["seed"] == protocol["seed"] == 5729,
        "Wrong temporal freeze",
    )
    raw = (ROOT / "c2_dot_dec27" / "validation_protocol.json").read_bytes()
    crlf = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    p.require(
        hashlib.sha256(crlf).hexdigest() == receipt["v1_crlf"]
        and receipt["v1_canonical"] == p.LOCK
        and all(
            protocol[k] == p.PROTOCOL[k] for k in ("player", "ball", "data", "limits")
        )
        and datetime.fromisoformat(protocol["cutoff_utc"]) == CUTOFF,
        "Protocol drift",
    )
    return receipt


def occurrence(game, now):
    e = game.get("occurrence")
    p.require(
        isinstance(e, dict)
        and e.get("verified") is True
        and e.get("status") == "final"
        and e.get("time_basis") == "actual_tipoff"
        and game.get("full_game") is True,
        "Require reviewed completed game",
    )
    for field in (
        "reviewer",
        "actual_start_evidence",
        "recording_evidence",
        "rights_evidence",
        "timezone",
        "official_result",
        "actual_start",
    ):
        p.known(e.get(field))
    url = urlsplit(e["official_result"])
    score = e.get("final_score")
    p.require(
        url.scheme == "https"
        and url.hostname
        and isinstance(score, list)
        and len(score) == 2
        and all(type(x) is int and x >= 0 for x in score)
        and score[0] != score[1],
        "Missing official final result",
    )
    raw = e["actual_start"]
    p.require(
        re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:Z|[+-]\d\d:\d\d)", raw)
        and not raw.endswith("-00:00"),
        "Require actual tipoff with explicit offset",
    )
    stamp = datetime.fromisoformat(raw)
    try:
        zone = ZoneInfo(e["timezone"])
    except (ZoneInfoNotFoundError, OSError) as exc:
        raise ValueError("Unknown IANA timezone") from exc
    local = stamp.astimezone(zone)
    p.require(
        local.utcoffset() == stamp.utcoffset()
        and local.date().isoformat() == game["fixture"].split("|")[0]
        and CUTOFF < stamp < now,
        "Wrong fixture date, timezone or actual tipoff outside holdout",
    )


def disjoint(history, games):
    # Only the pinned prior ledger may have incomplete fields. Keep every known key.
    complete = []
    p.require(history and games, "Empty temporal registry")
    for old in history:
        if old.get("fixture"):
            complete.append(old)
        else:
            for k in ("sha256", "origin", "game_id", "recording_id"):
                if old.get(k):
                    p.require(
                        all(p.known(old[k]) != p.known(g[k]) for g in games),
                        "Quarantined exposure collision",
                    )
    p.independent(complete, games)


def current_time():
    return datetime.now(UTC)


def check_registry(root, cfg):
    pins = frozen(cfg)
    p.known(cfg.get("history_reviewed_by"))
    history = p.read(p.checked_path(root, cfg["history"]), pins["history"])
    p.require(
        len(history) == 19 and sum(not r.get("fixture") for r in history) == 2,
        "Unexpected prior registry",
    )
    for g in cfg["games"]:
        occurrence(g, current_time())
    disjoint(history, cfg["games"])
    p.require(
        p.read(Path("configs/multigame.json"))["sha256"]["manifest"] == pins["role"],
        "Role index drift",
    )
    p.require(
        (p.STUDIO_PIN, p.GAMES_PIN) == (pins["studio"], pins["games"]),
        "Prior index lock drift",
    )
    from evaluation.prospective_capture import resources

    p.require(resources(root, cfg)[1] == pins["assets"], "Temporal freeze asset drift")
    return history


def binding(cfg):
    # Bind evidence and source identity through Studio export, excluding only label output fields.
    games = [
        {k: v for k, v in g.items() if k not in ("labels", "labels_sha256")}
        for g in cfg["games"]
    ]
    body = [FREEZE, cfg.get("history_reviewed_by"), cfg["history_sha256"], games]
    return (
        "v2-"
        + hashlib.sha256(
            json.dumps(body, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
    )
