import numpy as np
import pytest

from evaluation import c2ay, c2bj as bj


def tile():
    return np.zeros((8400, 15), np.float32)


def test_native_clip_and_padding():
    raw = tile()
    raw[:6, :5] = [[100,530,20,40,1], [50,540,20,40,1], [-1,10,3,3,1],
                   [639,1,10,8,1], [55,55,0,1,1], [33,33,50,541,1]]
    raw[:6, 8] = .9
    boxes, scores = bj.native(raw, c2ay.REGIONS[1])
    np.testing.assert_array_equal(boxes, [[1172,1020,1212,1080], [2260,0,2272,10]])
    assert scores.shape == (2,11)
    assert len(c2ay.specialist(raw[None])) == 2


def test_rank_is_per_target_stable_and_pre_threshold():
    scores = np.zeros((5, 11))
    scores[:, 0] = [1, .5, 1, 1, 1]
    scores[0, 4] = .2
    scores[1, 8] = .4
    scores[2, [4, 9]] = [.6, .9]
    scores[3, 1] = .7
    scores[4, 2] = .8
    assert bj.rank(scores, "player", "winner").tolist() == [0, 1]
    assert bj.rank(scores, "player", "specific").tolist() == [2, 0, 1, 3, 4]
    assert bj.rank(scores, "ball", "winner").tolist() == [3]
    assert bj.rank(scores, "ball", "specific")[0] == 3


def test_shape_and_nonfinite_rejected():
    with pytest.raises(ValueError):
        bj.native(tile()[:-1], c2ay.REGIONS[0])
    raw = tile()
    raw[-1, 14] = np.nan
    with pytest.raises(ValueError):
        bj.native(raw, c2ay.REGIONS[0])


def test_matching_can_reassign_and_cannot_double_count():
    refs = np.array([[0,0,10,10], [4,0,14,10]])
    boxes = np.array([[2,0,12,10], [0,0,10,10]])
    assert bj.players(refs, boxes) == 2
    assert bj.players(refs, boxes[:1]) == 1
    assert bj.players(refs, boxes[:0]) == 0
    assert bj.players(refs[:1], np.array([[0,0,5,10]])) == 1
    assert bj.players(refs[:1], np.array([[0,0,4.999,10]])) == 0


def test_ball_boundary_wrong_and_missing():
    g = [10,10,20,20]
    assert bj.ball(g, np.array([[26,10,36,20]]))
    assert not bj.ball(g, np.array([[26.001,10,36.001,20]]))
    assert not bj.ball(g, np.empty((0,4)))


def test_gate_requires_both_primary_limits():
    assert bj.passes(235,225)
    assert not bj.passes(234,250)
    assert not bj.passes(250,224)


def test_seal_detects_mutation_and_missing_cache(tmp_path):
    path = tmp_path / "raw.npz"
    path.write_bytes(b"first")
    seal = dict(raw_sha256=bj.digest(path), plan_sha256="a", forwards=150)
    with pytest.raises(ValueError):
        bj.verify_seal(path, seal, "b")
    bj.verify_seal(path, seal, "a")
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        bj.verify_seal(path, seal, "a")
    with pytest.raises(FileNotFoundError):
        bj.verify_seal(tmp_path / "absent", seal, "a")


def test_rejects_wrong_frame_order_and_incomplete_tiles():
    frames = [[n,(n-1)*512,"a"*64,[[] for _ in range(6)]] for n in c2ay.IDS]
    assert len(bj.frame_pins(frames)) == 25
    with pytest.raises(ValueError):
        bj.frame_pins(frames[::-1])
    frames[-1][-1].pop()
    with pytest.raises(ValueError):
        bj.frame_pins(frames)



def test_top_k_is_per_tile_and_separate_for_each_target():
    raw = np.zeros((6,8400,15), np.float32)
    raw[0,:21,:5] = [100,100,20,20,1]
    raw[0,:21,8] = .6
    raw[0,20,0] = 250
    raw[1,0,:5] = [300,300,20,20,1]
    raw[1,0,8] = .01
    raw[1,1,:5] = [50,40,5,5,1]
    raw[1,1,5] = .005
    labels = {i: (None,[3000,0,3100,100]) for i in range(10)}
    labels[0] = (None,[480,180,520,220])
    labels[1] = (None,[1572,580,1612,620])
    labels[10] = (None,[1087,75,1097,85])
    report = bj.measure_frame(raw, labels)
    assert report["winner_20"] == dict(players=1, ball_hits=1, player_proposals=21, ball_proposals=1)
    assert report["winner_100"]["players"] == 2
    assert report["specific_all"]["ball_proposals"] == 23
    with pytest.raises(ValueError):
        bj.measure_frame(raw[:-1], labels)


def test_forward_limit_and_raw_copy(monkeypatch):
    class Net:
        def forward(self):
            return tile()[None]

    monkeypatch.setattr(bj, "SHAPE", (1,1,8400,15))
    monkeypatch.setattr(bj, "CALLS", 1)
    recorder = bj.Recorder(Net())
    recorder.forward().fill(1)
    assert not recorder.outputs.any()
    with pytest.raises(ValueError):
        recorder.forward()
