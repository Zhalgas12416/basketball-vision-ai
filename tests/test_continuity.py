import unittest

from adapters.base_tracker import Observation
from adapters.continuity import associate_players, baseline
from adapters.video import VideoFrame


def frames(positions):
    for i, xs in enumerate(positions):
        yield VideoFrame(i, i*.2, None), [
            Observation("clip", i, i*.2, "player", (x, 0, x+30, 100), "yolox", .9)
            for x in xs
        ]


def ids(positions, tracker=associate_players, **kwargs):
    return [[r.temp_track_id for r in rows] for _, rows in tracker(frames(positions), **kwargs)]


class ContinuityTest(unittest.TestCase):
    def test_brief_gap_keeps_id_without_filling_missing_frames(self):
        sequence = [[20], [25], [], [], [40]]
        self.assertNotEqual(ids(sequence, baseline)[-1], ["D1"])
        self.assertEqual(ids(sequence), [["D1"], ["D1"], [], [], ["D1"]])

    def test_timeout_and_ambiguous_reentry(self):
        self.assertNotEqual(ids([[20], [25], [], [], [], [], [50]])[-1], ["D1"])
        self.assertEqual(ids([[10, 30], [10, 30], [], [], [20]])[-1], ["D3"])

    def test_crossing(self):
        self.assertEqual(ids([[0, 100], [20, 80], [40, 60], [60, 40], [80, 20]]),
                         [["D1", "D2"]]*5)

    def test_pan_and_original_id_return(self):
        first = [10, 310, 610]
        second = [110, 410, 710]
        sequence = [first, first, second, first + second]
        self.assertNotEqual(ids(sequence, baseline)[0], ids(sequence, baseline)[2])
        result = ids(sequence, compensate=True)
        self.assertEqual(result[0], result[2])
        self.assertEqual(len(set(result[3])), 6)
        self.assertEqual(result[3][3:], result[2])

    def test_preassigned_id_kept(self):
        from dataclasses import replace
        data = list(frames([[0], [0], [], [], [0]]))
        data[-1][1][0] = replace(data[-1][1][0], temp_track_id="external")
        self.assertEqual(list(associate_players(data))[-1][1][0].temp_track_id, "external")
