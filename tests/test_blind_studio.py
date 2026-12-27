"""All pixels, roles, identities and source clocks in these tests are synthetic."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from evaluation import prospective as p
from evaluation.blind_session import Session, View, verify_game


def fake_video(path):
    for i in range(110):
        frame = Mock()
        frame.to_image.side_effect = lambda i=i: Image.new(
            "RGB", (1920, 1080), (i, 0, 0)
        )
        yield i, 9000 + 37 * i, [1, 90000], frame


@pytest.fixture
def cohort():
    Path("runs").mkdir(exist_ok=True)
    with (
        TemporaryDirectory(dir="runs") as tmp,
        patch.object(p, "video", fake_video),
        patch.object(p, "registry"),
    ):
        root = Path(tmp)
        cfg = p.read(Path("configs/prospective.empty.json"))
        for i in range(3):
            f = root / f"game{i}"
            f.write_bytes(bytes([i]))
            cfg["games"].append(
                {
                    "game_id": f.stem,
                    "sha256": p.digest(f),
                    "video": f.name,
                    "player_frames": 40,
                    "ball_frames": 110,
                    "labels": "",
                    "labels_sha256": "",
                }
            )
        path = root / "manifest.json"
        p.write(path, cfg)
        p.prepare(path, True)
        yield path


def test_mapping_and_padding():
    v = View(960, 600)
    assert v.point(30, 10) is None
    assert v.point(0, 30) == (0, 0)
    assert v.point(480, 300) == (960, 540)
    v.zoom(480, 300, 4)
    assert v.point(480, 300) == (960, 540)
    assert v.point(482, 302) == (961, 541)
    assert v.screen(961, 541) == (482, 302)
    v = View(1920, 1080)
    assert v.point(1919, 1079) == (1919, 1079)
    assert v.point(1920, 1080) is None
    assert v.point(1920, 1080, edge=True) == (1920, 1080)


@pytest.mark.parametrize(
    "change",
    ["sha", "frame", "pts", "time_base", "roles", "selection", "predictions", "labels"],
)
def test_reject_untrusted(cohort, change):
    cfg = p.read(cohort)
    file = cohort.parent / "selection.json"
    selection = p.read(file)
    s = selection["games"][0]
    row = s["frames"][0]
    if change == "sha":
        (cohort.parent / "game0").write_bytes(b"edited")
    if change == "frame":
        row["frame"] = 3
    if change == "pts":
        row["source_pts"] += 1
    if change == "time_base":
        s["time_base"] = [1, 60]
    if change == "roles":
        row["players"] = not row["players"]
    if change == "selection":
        cfg["selection_sha256"] = "f" * 64
    if change == "predictions":
        row["predictions"] = []
    if change == "labels":
        cfg["games"][0]["labels"] = "existing.json"
        (cohort.parent / "existing.json").write_text("{}")
    file.write_text(json.dumps(selection))
    cohort.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        Session(cohort, "manual-01").prepare()


def test_frame_identity_and_cache(cohort):
    s = Session(cohort, "manual-01")
    s.prepare()
    assert s.image(8).getpixel((0, 0)) == (8, 0, 0)
    assert s.image(113).getpixel((0, 0)) == (3, 0, 0)
    with patch.object(p, "video", side_effect=AssertionError("redecoded")):
        resumed = Session(cohort, "manual-01")
        resumed.prepare()
        assert resumed.image(8).size == (1920, 1080)
    resumed.frame_path(8).write_bytes(b"bad")
    with pytest.raises(ValueError):
        resumed.image(8)


def test_timebase_or_pts_drift(cohort):
    cfg = p.read(cohort)
    g = cfg["games"][0]
    sample = p.read(cohort.parent / "selection.json")["games"][0]
    for clock in [(9001, [1, 90000]), (9000, [1, 60])]:
        with (
            patch.object(p, "video", return_value=[(0, *clock, Mock())]),
            pytest.raises(ValueError),
        ):
            verify_game(cohort.parent / g["video"], sample, lambda *a: None)


def test_session(cohort):
    s = Session(cohort, "manual-01")
    assert s.counts()["missing_ball"] == 330 and s.counts()["absent"] == 0
    n = next(i for i, f in enumerate(s.frames) if not f["players"])
    with pytest.raises(ValueError):
        s.box(n, "player", [0, 0, 1, 1])
    for state in ["visible", "partial"]:
        with pytest.raises(ValueError):
            s.mark(n, state)
        s.mark(n, state, (123, 77))
    for state in ["occluded", "absent", "unresolved"]:
        s.mark(n, state)
        assert "u" not in s.rows[n]
    i = next(i for i, f in enumerate(s.frames) if f["players"])
    for j, role in enumerate(["player", "referee", "bench", "spectator", "ambiguous"]):
        s.box(i, role, [j, 10, j + 1, 50])
    s.flag(i, 0, "inbound")
    s.flag(i, 0, "boundary")
    s.review(i)
    assert s.rows[i]["exhaustive"]
    s.delete(i, 1)
    assert not s.rows[i]["exhaustive"]
    s.undo()
    assert s.rows[i]["truth"][0]["boundary"]
    s.go(i)
    again = Session(cohort, "manual-01")
    assert again.rows == s.rows and again.index == i
    with pytest.raises(ValueError):
        Session(cohort, "other")
    with pytest.raises(ValueError):
        again.export()
    assert not p.read(cohort)["selection_sha256"]


def test_export_preflight(cohort):
    import main

    s = Session(cohort, "human")
    before = p.digest(cohort)
    s.prepare()
    for i, f in enumerate(s.frames):
        state = "absent" if i % 110 < 35 else "partial" if i % 110 < 45 else "visible"
        s.mark(i, state, None if state == "absent" else (25, 60))
        if f["players"]:
            for j in range(9):
                s.box(i, "player", [20 * j, 20, 20 * j + 12, 120])
            s.review(i)
    assert s.counts()["players"] == 1080
    assert p.digest(cohort) == before
    s.export()
    from evaluation import prospective_capture

    with patch.object(prospective_capture, "resources", return_value=({}, {})):
        main.main(
            [
                "evaluate",
                "--diagnostic",
                "prospective",
                "--stage",
                "preflight",
                "--config",
                str(cohort),
            ]
        )
    _paths, _selection, labels = p.prepare(cohort)
    assert len(labels) == 3 and labels[0][0]["state"] == "absent"
    with pytest.raises(ValueError):
        s.export()
    with pytest.raises(ValueError):
        Session(cohort, "human")


def test_freeze_blank_hashes_once(cohort):
    from evaluation.blind_session import freeze

    cfg = p.read(cohort)
    cfg["selection"] = "new.json"
    cfg["games"][0]["sha256"] = ""
    (cohort.parent / "history.json").write_text("[]")
    cohort.write_text(json.dumps(cfg))
    before = p.digest(cohort)
    freeze(cohort)
    assert p.digest(cohort) == before
    session = Session(cohort, "tester")
    assert session.cfg["games"][0]["sha256"] == p.digest(cohort.parent / "game0")
    with pytest.raises((ValueError, FileExistsError)):
        freeze(cohort)


def test_redraw_review_and_relabel(cohort):
    s = Session(cohort, "manual")
    i = next(i for i, f in enumerate(s.frames) if f["players"])
    s.box(i, "player", [0, 0, 50, 100])
    s.flag(i, 0, "inbound")
    s.review(i)
    s.box(i, "player", [1, 0, 50, 100], 0)
    assert s.rows[i]["truth"][0]["inbound"] and not s.rows[i]["exhaustive"]
    s.box(i, "referee", [1, 0, 50, 100], 0)
    assert "inbound" not in s.rows[i]["truth"][0]


def test_blind_ui(cohort):
    import tkinter as tk
    from types import SimpleNamespace

    from evaluation.blind_studio import Studio

    s = Session(cohort, "operator")
    s.prepare()
    i = next(i for i, f in enumerate(s.frames) if f["players"])
    s.go(i)
    root = tk.Tk()
    try:
        root.withdraw()
        app = Studio(root)
        app.attach(s)
        app.view = View(960, 600)
        app.render()
        app.key(SimpleNamespace(keysym="p"))
        start = SimpleNamespace(x=160, y=130)
        app.down(start)
        app.up(start)
        assert s.rows[i]["state"] == "partial" and s.rows[i]["u"] == 320
        app.down(start)
        app.up(SimpleNamespace(x=180, y=190))
        assert s.rows[i]["truth"][0]["box"] == [320, 200, 360, 320]
        app.key(SimpleNamespace(keysym="b"))
        app.key(SimpleNamespace(keysym="e"))
        assert s.index == i + 1 and s.rows[i]["exhaustive"]
    finally:
        root.destroy()


def test_stale_window_and_prediction_injection(cohort):
    a = Session(cohort, "manual")
    b = Session(cohort, "manual")
    a.mark(0, "unresolved")
    with pytest.raises(ValueError):
        b.mark(0, "absent")
    f = a.draft(0)
    f.write_text(json.dumps(dict(p.read(f), predictions=[[1, 2, 3, 4]])))
    with pytest.raises(ValueError):
        Session(cohort, "manual")


def test_export_refuses_changed_source_and_existing_labels(cohort):
    cfg = p.read(cohort)
    cfg["games"][0]["labels"] = "prior.json"
    cohort.write_text(json.dumps(cfg))
    s = Session(cohort, "manual")
    prior = cohort.parent / "prior.json"
    prior.write_text("{}")
    with pytest.raises(ValueError, match="Existing labels"):
        s.export()
    assert prior.read_text() == "{}"
