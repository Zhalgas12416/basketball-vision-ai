"""Synthetic provenance only. No media or inference."""

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from evaluation import blind_session as studio
from evaluation import prospective as p
from evaluation import time_forward as t

NOW = datetime(2027, 1, 2, tzinfo=UTC)


def game():
    return {
        "game_id": "league-1",
        "recording_id": "recording-1",
        "origin": "local:capture-1",
        "fixture": "2026-12-29|home|away",
        "sha256": "a" * 64,
        "full_game": True,
        "occurrence": {
            "status": "final",
            "time_basis": "actual_tipoff",
            "actual_start": "2026-12-29T03:01:00+03:00",
            "timezone": "Europe/Istanbul",
            "official_result": "https://league.example/results/1",
            "final_score": [80, 70],
            "reviewer": "test",
            "actual_start_evidence": "official play log",
            "recording_evidence": "native full capture matched",
            "rights_evidence": "owner permission",
            "verified": True,
        },
    }


@pytest.mark.parametrize(
    "fields",
    [
        {"actual_start": "2026-12-29T03:00:00+03:00"},
        {"actual_start": "2026-12-29T02:59:59+03:00"},
        {"actual_start": "2026-12-29T04:00:00"},
        {"actual_start": "2026-12-29T04:00:00+02:00"},
        {"actual_start": "2026-12-30T04:00:00+03:00"},
        {"actual_start": "2027-01-03T04:00:00+03:00"},
        {"timezone": "bogus"},
        {"official_result": ""},
        {"final_score": None},
        {"status": "scheduled"},
        {"time_basis": "published"},
        {"status": "uploaded"},
        {"reviewer": ""},
        {"verified": False},
        {"rights_evidence": "unknown"},
        {"recording_evidence": ""},
        {"actual_start_evidence": ""},
    ],
)
def test_reject(fields):
    g = game()
    g["occurrence"].update(fields)
    with pytest.raises(ValueError):
        t.occurrence(g, NOW)


def test_offset_and_upload():
    g = game()
    t.occurrence(g, NOW)
    g["occurrence"]["uploaded_at"] = g["occurrence"].pop("actual_start")
    with pytest.raises(ValueError):
        t.occurrence(g, NOW)


def test_quarantine():
    old = dict(game(), fixture=None, game_id=None, recording_id=None)
    new = dict(game(), origin="local:other", sha256="b" * 64)
    prior = dict(game(), game_id="old", recording_id="prior", fixture="2020-01-01|x|y")
    t.disjoint([old, prior], [new])
    with pytest.raises(ValueError):
        p.independent([old], [new])
    for k in ("sha256", "origin"):
        with pytest.raises(ValueError):
            t.disjoint([old, prior], [dict(new, **{k: old[k]})])
    for k in ("game_id", "recording_id", "fixture"):
        prior = dict(
            game(), game_id="old", recording_id="prior", fixture="2020-01-01|x|y"
        )
        with pytest.raises(ValueError):
            t.disjoint([prior], [dict(new, **{k: prior[k]})])


def test_pins_and_namespace(tmp_path):
    cfg = p.read(Path("configs/prospective-v2.empty.json"))
    pins = t.frozen(cfg)
    assert pins["v1_canonical"] == p.LOCK
    assert p.protocol_id({"version": 1}) == p.LOCK
    assert p.protocol_id(cfg) != p.LOCK
    assert p.cache_dir(tmp_path, cfg, "same") != p.cache_dir(
        tmp_path, {"version": 1}, "same"
    )
    for key, value in [
        ("seed", 1),
        ("history_complete", True),
        ("history_sha256", "a" * 64),
        ("freeze", "bad"),
    ]:
        with pytest.raises(ValueError):
            t.frozen(dict(cfg, **{key: value}))
    with patch.object(t, "ROOT", tmp_path):
        for name in ("temporal_protocol.json", "temporal_receipt.json"):
            path = tmp_path / name
            raw = (Path("evaluation") / name).read_bytes()
            path.write_bytes(raw + b" ")
            with pytest.raises(ValueError, match="Changed temporal"):
                t.frozen(cfg)
            path.write_bytes(raw)


@pytest.mark.parametrize("stage", ["sample", "preflight", "collect", "score", "studio"])
def test_entry_refuses_changed_freeze(stage, tmp_path, monkeypatch):
    cfg = p.read(Path("configs/prospective-v2.empty.json"))
    cfg.update(seed=12, games=[game()] * 3)
    monkeypatch.chdir(tmp_path)
    folder = Path("runs")
    folder.mkdir()
    path = folder / "manifest.json"
    path.write_text(json.dumps(cfg))
    with (
        patch.object(p, "video", side_effect=AssertionError),
        pytest.raises(ValueError, match="freeze"),
    ):
        if stage == "studio":
            studio.sources(path.resolve())
        else:
            p.main([stage, str(path)])


def test_synthetic_registry_and_asset_drift(tmp_path, monkeypatch):
    from evaluation import prospective_capture as cap

    cfg = p.read(Path("configs/prospective-v2.empty.json"))
    cfg.update(history_reviewed_by="history reviewer", games=[game()])
    history = [
        dict(
            game(),
            game_id=f"old{i}",
            recording_id=f"prior{i}",
            fixture="2020-01-01|a|b",
            origin=f"local:old{i}",
            sha256=f"{i:064x}",
        )
        for i in range(19)
    ]
    for i in (0, 1):
        history[i].update(game_id="", recording_id="", fixture="")
    ledger = tmp_path / cfg["history"]
    p.write(ledger, history)
    pins = t.frozen(cfg)
    pins["history"] = p.digest(ledger)
    monkeypatch.setattr(t, "current_time", lambda: NOW)
    monkeypatch.setattr(t, "frozen", lambda _: pins)
    with patch.object(cap, "resources", return_value=({}, pins["assets"])) as assets:
        assert t.check_registry(tmp_path, cfg) == history
        assets.return_value = ({}, dict(pins["assets"], tables="bad"))
        with pytest.raises(ValueError, match="asset drift"):
            t.check_registry(tmp_path, cfg)
        ledger.write_text("[]")
        with pytest.raises(ValueError, match="Digest"):
            t.check_registry(tmp_path, cfg)


def test_mixed_cache_rejected(monkeypatch):
    from tempfile import TemporaryDirectory

    from evaluation import prospective_capture as cap

    Path("runs").mkdir(exist_ok=True)
    cfg = p.read(Path("configs/prospective-v2.empty.json"))
    cfg["games"] = [game()]
    original = p.protocol_id(cfg)
    cfg["games"][0].update(labels="manual.json", labels_sha256="c" * 64)
    assert original == p.protocol_id(cfg)
    cfg["games"][0]["occurrence"]["reviewer"] = "other"
    assert original != p.protocol_id(cfg)
    with TemporaryDirectory(dir="runs") as tmp:
        path = Path(tmp) / "manifest.json"
        p.write(path, cfg)
        monkeypatch.setattr(p, "prepare", lambda _: ([], [], []))
        monkeypatch.setattr(cap, "resources", lambda *_: ({}, {}))
        monkeypatch.setattr(cap, "collect", lambda *_: ([], {}))
        p.main(["collect", str(path)])
        cache = p.cache_dir(path.parent, cfg, p.digest(path)) / "complete.json"
        data = p.read(cache)
        assert data["identity"]["protocol"] == p.protocol_id(cfg)
        data["identity"]["protocol"] = p.LOCK
        cache.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="Cache or software drift"):
            p.main(["score", str(path)])


def test_studio_v2_selection_and_v1_substitution(monkeypatch):
    from tempfile import TemporaryDirectory

    def fake_video(_):
        for i in range(60):
            yield i, i * 40, [1, 1000], None

    def simulated_registry(_, cfg):
        t.frozen(cfg)
        for g in cfg["games"]:
            t.occurrence(g, NOW)

    Path("runs").mkdir(exist_ok=True)
    monkeypatch.setattr(p, "registry", simulated_registry)
    monkeypatch.setattr(p, "video", fake_video)
    with TemporaryDirectory(dir="runs") as tmp:
        root = Path(tmp)
        cfg = p.read(Path("configs/prospective-v2.empty.json"))
        for i in range(3):
            file = root / f"stub{i}"
            file.write_bytes(bytes([i]))
            fixture = game()
            fixture.update(
                video=file.name,
                sha256=p.digest(file),
                player_frames=40,
                ball_frames=50,
                game_id=f"league-{i}",
                recording_id=f"capture-{i}",
                origin=f"local:camera-{i}",
                fixture=f"2026-12-29|team-{i}|other",
            )
            cfg["games"].append(fixture)
        manifest = root / "manifest.json"
        p.write(manifest, cfg)
        studio.freeze(manifest)
        session = studio.Session(manifest, "synthetic")
        assert session.dest.name.startswith("blind-v2-")
        assert len(session.frames) == 150
        selection = root / cfg["selection"]
        data = p.read(selection)
        data["protocol"] = p.LOCK
        selection.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="Wrong protocol"):
            studio.Session(manifest, "synthetic")
