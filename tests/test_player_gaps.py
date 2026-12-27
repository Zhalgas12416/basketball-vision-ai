import numpy as np
import pytest

from evaluation import player_gaps as g
from geometry.trajectory import reconstruct


def track(n=7):
    i = np.arange(n)
    return {
        "id": i * 0 + 42,
        "team": i * 0 + 2,
        "period": i * 0 + 1,
        "frame": i,
        "ms": i * 40,
        "running": i >= 0,
        "detected": i >= 0,
        "xy": np.column_stack((i, i * 0)).astype(float),
    }


def test_first_disjoint():
    w, c, r = g.select(track(15))
    assert w.tolist() == [list(range(7)), list(range(7, 14))]
    assert c["eligible_starts"] == 9 and c["unused_detected_running"] == 1
    assert r["runs"] == 0


@pytest.mark.parametrize(
    "field", ["id", "team", "period", "frame", "ms", "running", "detected", "xy"]
)
def test_no_bridge(field):
    d = track()
    if field in ("running", "detected"):
        d[field][3] = False
    elif field == "xy":
        d[field][3] = np.nan
    else:
        d[field][3:] += 1
    assert not len(g.select(d)[0])


def test_extrapolated_runs():
    d = track(16)
    d["detected"][[0, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 15]] = False
    r = g.select(d)[2]
    assert (r["runs"], r["short_bracketed"], r["samples"]) == (4, 1, 13)
    d["running"][3] = False
    assert g.select(d)[2]["short_bracketed"] == 0


def test_mask_and_timestamp():
    d = track()
    t = np.array([[0, 20, 80, 120, 150, 200, 240]])
    xy = d["xy"][None]
    hold, line = g.predict(t, xy[:, 0], xy[:, -1])
    xy[:, 1:-1] = np.nan
    oracle = reconstruct(t[0] / 1000, xy[0], "linear")
    np.testing.assert_allclose(line[0], oracle["xy"][1:-1])
    assert line.shape == (1, 5, 2) and line[0, 0, 0] == 0.5
    assert not hold.any()
    xy[:, 1:-1] = 999
    np.testing.assert_array_equal(g.predict(t, xy[:, 0], xy[:, -1])[1], line)


def test_metrics():
    m = g.stats(np.arange(5.0) / 4)
    assert m["p95"] == pytest.approx(0.95) and m["p90"] == 0.9
    assert m["median"] == m["mean"] == 0.5 and m["within_half"] == 0.6 and m["max"] == 1
    d = track()
    s = g.evaluate(d)
    assert s["pooled"]["linear"]["positions"]["max"] == 0
    assert s["pooled"]["hold"]["window_max"]["mean"] == 5
    assert not s["pass"]


def test_pin(tmp_path):
    p = tmp_path / "fake"
    p.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="digest"):
        g.read(p)
