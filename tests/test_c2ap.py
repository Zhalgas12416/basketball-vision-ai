"""No external data or model dependencies."""
import json

import numpy as np
import pytest

from evaluation import c2ap as c


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "ROOT", tmp_path)


def run(plan=None):
    return c.collect(plan or c.fixture()[0], c.SyntheticFrames(), c.FakeBackend, "trial")


def test_sequential_roundtrip(monkeypatch, tmp_path):
    events = []
    start, close = c.FakeBackend.start, c.FakeBackend.close

    def begin(self):
        events.append(("open", self.arm))
        start(self)

    def finish(self):
        events.append(("close", self.arm))
        close(self)

    monkeypatch.setattr(c.FakeBackend, "start", begin)
    monkeypatch.setattr(c.FakeBackend, "close", finish)
    plan, labels = c.fixture()
    pin = run(plan)
    assert events == [(kind, arm) for arm in c.a.ARMS for kind in ("open", "close")]
    cache = c.replay("trial", pin, plan)
    assert len(cache["rows"]) == 324
    aj, al = c.a.ARMS
    assert cache["rows"][0]["outputs"] == {aj: None, al: None}
    assert cache["rows"][1]["outputs"] == {aj: [1919, 1079, .75], al: [1918, 1078, .75]}
    assert c.summarize(plan, labels, cache)["scope"].startswith("SYNTHETIC")
    labels[0]["labels"][0]["u"] += 1
    with pytest.raises(ValueError, match="digest"):
        c.summarize(plan, labels, cache)
    path = tmp_path/"trial.json"
    raw = path.read_bytes()
    with pytest.raises(FileExistsError):
        run()
    assert path.read_bytes() == raw
    for data in (raw[:100], raw.replace(b"1919.0", b"1917.0"), raw+b" "):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            c.replay("trial", pin, plan)
    for key in ("runtime", "selection", "arms", "ordered", "freeze", "scope"):
        obj = json.loads(raw)
        obj[key] = {}
        del obj["payload_sha256"]
        obj["payload_sha256"] = c.a.digest(obj)
        data = json.dumps(obj).encode()
        path.write_bytes(data)
        with pytest.raises(ValueError):
            c.replay("trial", c.sha(data), plan)


@pytest.mark.parametrize("fault", ["dtype", "shape", "order", "pts", "source", "pixel", "short"])
def test_frames(monkeypatch, tmp_path, fault):
    original = c.SyntheticFrames.frames

    def broken(self):
        stream = original(self)
        meta, img = next(stream)
        if fault == "short":
            return
        if fault == "order":
            meta, img = next(stream)
        if fault == "dtype":
            img = img.view(np.int8)
        if fault == "shape":
            img = img[:-1]
        if fault == "pts":
            meta["source_pts"] += 1
        if fault == "source":
            meta["sha256"] = "1"*64
        if fault == "pixel":
            img[0, 0, 1] = 10
        yield meta, img
        raise AssertionError("bad row was accepted")

    monkeypatch.setattr(c.SyntheticFrames, "frames", broken)
    with pytest.raises(ValueError):
        run()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("method", ["start", "decode", "close", "checkpoint"])
def test_failure_cleanup(method, tmp_path, monkeypatch):
    calls = []
    original = c.FakeBackend.close

    def fail(*args):
        raise RuntimeError("injected")

    def close(self):
        calls.append(self.arm)
        original(self)
        if method == "close":
            fail()

    monkeypatch.setattr(c.FakeBackend, "close", close)
    if method == "checkpoint":
        monkeypatch.setattr(c.FakeBackend, "start", lambda self: setattr(self, "declared", "f"*64))
    elif method != "close":
        monkeypatch.setattr(c.FakeBackend, method, fail)
    else:
        monkeypatch.setattr(c.SyntheticFrames, "frames", lambda self: iter(()))
    with pytest.raises((RuntimeError, ValueError)):
        run()
    assert calls == [c.a.ARMS[0]] and not list(tmp_path.iterdir())


def test_no_real_scope(capsys):
    with pytest.raises(SystemExit) as err:
        c.main(["collect"])
    assert err.value.code == 2 and "disabled" in capsys.readouterr().err
    plan, _ = c.fixture()
    plan["games"][0]["game_id"] = "other"
    with pytest.raises(ValueError):
        run(plan)
    for provider, factory in [(object(), c.FakeBackend), (c.SyntheticFrames(), object)]:
        with pytest.raises(ValueError):
            c.collect(c.fixture()[0], provider, factory, "trial")
    with pytest.raises(ValueError):
        c.destination("../outside")


def test_sync_failure(tmp_path, monkeypatch):
    def fail(fd):
        raise OSError("disk full")
    monkeypatch.setattr(c.os, "fsync", fail)
    with pytest.raises(OSError):
        c.publish(tmp_path/"trial.json", {"sample": 1})
    assert not list(tmp_path.iterdir())


def test_exclusive_publish(tmp_path):
    path = tmp_path/"trial.json"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        c.publish(path, {"sample": 2})
    assert path.read_bytes() == b"original"
    assert len(list(tmp_path.iterdir())) == 1

def test_second_arm_failure(monkeypatch, tmp_path):
    """Exercise the cleanup boundary with a one-row synthetic test double."""
    calls = []
    frames = c.SyntheticFrames.frames
    close = c.FakeBackend.close
    start = c.FakeBackend.start
    plan, _ = c.fixture()
    plan["games"] = plan["games"][:1]
    plan["games"][0]["frames"] = plan["games"][0]["frames"][:1]
    monkeypatch.setattr(c, "fixture", lambda: (plan, []))
    monkeypatch.setattr(c.SyntheticFrames, "frames", lambda self: iter([next(frames(self))]))

    def begin(self):
        calls.append(("start", self.arm))
        start(self)
        if self.arm == c.a.ARMS[1]:
            raise RuntimeError("second backend")

    def release(self):
        calls.append(("close", self.arm))
        close(self)

    monkeypatch.setattr(c.FakeBackend, "start", begin)
    monkeypatch.setattr(c.FakeBackend, "close", release)
    with pytest.raises(RuntimeError, match="second backend"):
        run(plan)
    assert calls == [(kind, arm) for arm in c.a.ARMS for kind in ("start", "close")]
    assert not list(tmp_path.iterdir())
