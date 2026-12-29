"""Memory doubles only. No torch, PyAV, checkpoint files or devices."""
from contextlib import nullcontext
from fractions import Fraction
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from evaluation import c2ap as c, c2aq as q


def stream():
    img = np.zeros(c.SHAPE, np.uint8)
    img[0, 0] = [3, 2, 1]
    frames = [dict(frame=i, source_pts=20+i, pixel_sha256=c.sha(img)) for i in (0, 2)]
    game = dict(game_id="synthetic", sha256="a"*64, width=1920, height=1080,
                frame_count=4, time_base=[1, 60], frames=frames)
    plan = dict(freeze=c.a.FREEZE, games=[game])
    packets = [[i, i+20, [1, 60], NS(width=1920, height=1080, pts=i+20,
                time_base=Fraction(1, 60), to_ndarray=Mock(return_value=img))] for i in range(4)]
    resolve = Mock(return_value=(game["sha256"], "token"))
    return q._Frames(plan, c.a.digest(plan), resolve, Mock(return_value=packets)), packets


def test_exact_selection_and_bgr():
    provider, packets = stream()
    rows = list(provider.frames())
    assert [row[0] for row in rows] == list(c.identities(provider.plan))
    provider.decode.assert_called_once_with("token")
    packets[1][3].to_ndarray.assert_not_called()
    packets[2][3].to_ndarray.assert_called_once_with(format="bgr24")
    _, tile = next(c.a.tiles(rows[0][1]))
    assert tile[:, 0, 0].tolist() == [3., 2., 1.]


@pytest.mark.parametrize("fault", ["seal", "source", "missing", "extra", "duplicate", "order",
                                   "pts", "pts_repeat", "base", "resolution", "pixel", "dtype", "shape"])
def test_stream_rejects(fault):
    p, rows = stream()
    f = rows[2][3]
    if fault == "seal":
        p.plan["games"][0]["game_id"] = "edited"
    elif fault == "source":
        p.resolve.return_value = ("0"*64, "token")
    elif fault == "missing":
        rows.pop()
    elif fault == "extra":
        rows.append(rows[-1])
    elif fault == "duplicate":
        rows.insert(1, rows[0])
    elif fault == "order":
        rows.reverse()
    elif fault == "pts":
        rows[2][1] = f.pts = 24
    elif fault == "pts_repeat":
        rows[1][1] = rows[1][3].pts = 20
    elif fault == "base":
        rows[2][2] = [2, 120]
    elif fault == "resolution":
        rows[1][3].width = 1280
    elif fault == "pixel":
        f.to_ndarray.return_value[-1, -1, 0] = 1
    elif fault == "dtype":
        f.to_ndarray.return_value = f.to_ndarray.return_value.view(np.int8)
    else:
        f.to_ndarray.return_value = f.to_ndarray.return_value[:-1]
    with pytest.raises(ValueError):
        list(p.frames())
    if fault in ("source", "seal"):
        p.decode.assert_not_called()


class Tensor:
    def __init__(self, value):
        self.value = value
        self.shape, self.dtype = value.shape, value.dtype

    def __getitem__(self, item):
        return Tensor(self.value[item])

    def to(self, device, dtype):
        assert dtype == np.float32
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def deps(device="cpu"):
    cuda = NS(mem_get_info=Mock(return_value=(5*q.GIB, 8*q.GIB)),
              max_memory_reserved=Mock(return_value=q.GIB), empty_cache=Mock())
    state = {"key": Tensor(np.zeros((2, 1), np.float32))}
    torch = NS(load=Mock(return_value=dict(state)), cuda=cuda, float32=np.float32,
               float16=np.float16, is_tensor=lambda v: isinstance(v, Tensor),
               from_numpy=Tensor, no_grad=Mock(side_effect=nullcontext),
               autocast=Mock(side_effect=lambda **kw: nullcontext()))
    model = Mock(return_value=Tensor(np.zeros((1, 8400, 6), np.float32)))
    model.state_dict.return_value = state
    trial = NS(torch=torch, UPSTREAM=q.UPSTREAM, HEAD_SHA=q.HEAD, WEIGHTS_SHA=q.BASE,
               create_model=Mock(return_value=model), init_gpu=Mock())
    return NS(torch=torch, trial=trial, device=NS(type=device), upstream="fake-source",
              base="fake-base", checkpoint_bytes=Mock(return_value=b"synthetic"))


def mock_pin(monkeypatch, arm):
    # Simulate the one successful digest response. No frozen identifiers changed.
    original = c.sha
    monkeypatch.setattr(c, "sha", lambda data: c.a.CFG["arms"][arm]
                        if type(data) is bytes and data == b"synthetic" else original(data))


@pytest.mark.parametrize("device,arm", [("cpu", "AJ-treatment"), ("cuda", "AL-complete")])
def test_backend_contract(device, arm, monkeypatch):
    mock_pin(monkeypatch, arm)
    d = deps(device)
    backend = q._Backend(arm, d)
    model = d.trial.create_model.return_value
    try:
        backend.start()
        d.trial.create_model.assert_called_once_with("fake-source", "fake-base", full_positive=arm=="AL-complete")
        assert d.torch.load.call_args.kwargs == dict(map_location="cpu", weights_only=True)
        assert d.torch.load.call_args.args[0].getvalue() == b"synthetic"
        model.load_state_dict.assert_called_once_with(d.torch.load.return_value, strict=True)
        model.eval.assert_called_once()
        with pytest.raises(RuntimeError, match="already active"):
            q._Backend(arm, d).start()
        img = next(stream()[0].frames())[1]
        assert c.a.select((offset, backend.decode(tile)) for offset, tile in c.a.tiles(img)) is None
        assert model.call_args_list[0].args[0].value[0, :, 0, 0].tolist() == [3., 2., 1.]
        assert d.torch.no_grad.call_count == 8
        if device == "cuda":
            d.torch.autocast.assert_called_with(device_type="cuda", dtype=np.float16)
            d.trial.init_gpu.assert_called_once()
        else:
            d.torch.autocast.assert_not_called()
            d.torch.cuda.mem_get_info.assert_not_called()
    finally:
        backend.close()
    assert backend.model is None
    assert d.torch.cuda.empty_cache.call_count == int(device=="cuda")


@pytest.mark.parametrize("fault", ["bytes", "head", "base", "revision", "free", "reserved",
                                   "used", "shape", "key", "dtype", "wrapped", "exception"])
def test_load_failures(monkeypatch, fault):
    d = deps("cuda")
    if fault != "bytes":
        mock_pin(monkeypatch, "AJ-treatment")
    if fault in ("head", "base", "revision"):
        setattr(d.trial, dict(head="HEAD_SHA", base="WEIGHTS_SHA", revision="UPSTREAM")[fault], "bad")
    if fault == "free":
        d.torch.cuda.mem_get_info.return_value = (int(1.5*q.GIB)-1, 8*q.GIB)
    if fault == "reserved":
        d.torch.cuda.max_memory_reserved.return_value = 6*q.GIB+1
    if fault == "used":
        d.torch.cuda.mem_get_info.return_value = (2*q.GIB, 12*q.GIB)
    if fault == "shape":
        d.torch.load.return_value["key"] = Tensor(np.zeros(1, np.float32))
    if fault == "dtype":
        d.torch.load.return_value["key"] = Tensor(np.zeros((2, 1), np.float16))
    if fault == "key":
        d.torch.load.return_value = {}
    if fault == "wrapped":
        d.torch.load.return_value = {"model": d.torch.load.return_value}
    if fault == "exception":
        d.torch.load.side_effect = RuntimeError("injected")
    backend = q._Backend("AJ-treatment", d)
    with pytest.raises((ValueError, RuntimeError)):
        backend.start()
    if fault in ("bytes", "head", "base", "revision", "free", "reserved", "used"):
        d.trial.create_model.assert_not_called()
        d.torch.load.assert_not_called()
    assert not q._SLOT.locked() and backend.model is None


@pytest.mark.parametrize("fault", ["batch", "nan", "post_budget"])
def test_output_failure(monkeypatch, fault):
    mock_pin(monkeypatch, "AJ-treatment")
    d = deps("cuda")
    backend = q._Backend("AJ-treatment", d)
    try:
        backend.start()
        if fault == "batch":
            backend.model.return_value = Tensor(np.zeros((2, 8400, 6), np.float32))
        elif fault == "nan":
            backend.model.return_value.value[0, 0, 0] = np.nan
        else:
            d.torch.cuda.max_memory_reserved.side_effect = [6*q.GIB, 6*q.GIB+1]
        with pytest.raises((ValueError, RuntimeError)):
            backend.decode(np.zeros((3, 640, 640), np.float32))
    finally:
        backend.close()
    d.torch.cuda.empty_cache.assert_called_once()
    assert not q._SLOT.locked()


def test_collect_refuses(capsys):
    with pytest.raises(PermissionError):
        q.collect(object())
    with pytest.raises(SystemExit) as err:
        q.main(["collect"])
    assert err.value.code == 2 and "disabled" in capsys.readouterr().err
