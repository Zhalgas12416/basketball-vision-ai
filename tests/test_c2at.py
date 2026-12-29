import numpy as np
import pytest
from evaluation import c2at as g


@pytest.mark.parametrize("x,y,keep", [
    (4, 7, True), (0, 15.05, True), (-.5, 2, True), (10, 2, True),
    (1, 15.55, True), (1, 15.551, False), (-.3, -.4, True),
    (-.4, -.4, False), (10.00001, 1, False)])
def test_boundary(x, y, keep):
    assert g.inside(x,y) == keep


def test_bottom_center_and_invalid():
    assert g.decision(np.eye(3), (8, 1, 12, 15)) is True
    assert g.decision(np.eye(3), (8, 1, 12, 16)) is False
    assert g.decision(np.zeros((3,3)), (1,2,3,4)) is None
    assert g.decision(-np.eye(3), (1,2,3,4)) is None


def test_reassignment():
    c = g.paired({1:0, 2:1}, {2:0, 3:2}, [0,2])
    assert c["lost_refs"] == c["gained_refs"] == c["reassigned"] == c["removed_matched"] == 1
