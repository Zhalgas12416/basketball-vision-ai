import unittest
from dataclasses import replace

import numpy as np
from PIL import Image

from adapters.association import _assign, associate_players
from adapters.base_tracker import Observation, encode_mask
from adapters.video import VideoFrame


def sample(index, time, *xs):
    frame = VideoFrame(index, time, None)  # Motion-only matching needs no pixels.
    rows = [Observation("game", index, time, "player", (x, 0, x + 10, 20), "yolox", 0.8)
            for x in xs]
    return frame, rows


def ids(*frames, **options):
    return [[row.temp_track_id for row in rows]
            for _, rows in associate_players(frames, **options)]


def jerseys(index, *players, score=.8, textured=True):
    """Two-tone stripes give the sharpness filter real edges to measure."""
    pixels = np.zeros((120, 180, 3), dtype=np.uint8)
    rows = []
    for x, colour in players:
        pixels[:, x:x+24] = colour
        if textured:
            pixels[::2, x:x+24] += 16
        rows.append(Observation("game", index, index/10, "player", (x, 0, x+24, 100),
                                "yolox", score))
    return VideoFrame(index, index/10, Image.fromarray(pixels)), rows


class AppearanceTests(unittest.TestCase):
    navy = (20, 25, 55)
    white = (210, 210, 210)

    def test_different_kits_swap_positions_between_frames(self):
        a, b = (30, self.navy), (56, self.white)
        frames = [jerseys(0, a, b), jerseys(1, a, b),
                  jerseys(2, (30, self.white), (56, self.navy))]
        self.assertEqual(ids(*frames)[-1], ["D1", "D2"])
        stats = {}
        self.assertEqual(ids(*frames, appearance=True, metrics=stats)[-1], ["D2", "D1"])
        self.assertEqual(stats["appearance"], dict(image_frames=3, clean_torsos=6,
                                                   comparisons=4, rejected_pairs=2))

    def test_sparse_images_flat_colour_and_overlap_fall_back_to_motion(self):
        a = (30, self.navy)
        frame, rows = jerseys(2, a)
        stats = {}
        result = ids(jerseys(0, a), jerseys(1, a), (replace(frame, image=None), rows),
                     jerseys(3, (30, self.white), textured=False),
                     jerseys(4, (30, self.white), (32, self.white)),
                     appearance=True, metrics=stats)
        self.assertEqual(result, [["D1"]]*4 + [["D1", "D2"]])
        self.assertEqual(stats["appearance"]["image_frames"], 4)
        self.assertEqual(stats["appearance"]["clean_torsos"], 2)
        self.assertEqual(stats["appearance"]["comparisons"], 0)

    def test_weak_boxes_do_not_teach_appearance_live_or_on_replay(self):
        a, b = (30, self.navy), (30, self.white)
        for settings in (dict(person_score=.5), dict(kit_min_score=.5)):
            stats = {}
            result = ids(jerseys(0, a), jerseys(1, a, score=.3), jerseys(2, b),
                         appearance=True, metrics=stats, **settings)
            self.assertEqual(result, [["D1"]]*3)
            self.assertEqual(stats["appearance"]["comparisons"], 0)

    def test_matching_colour_never_overrides_impossible_motion(self):
        a = (30, self.navy)
        result = ids(jerseys(0, a), jerseys(1, a), jerseys(2, (140, self.navy)),
                     appearance=True)
        self.assertEqual(result[-1], ["D2"])

    def test_sam_masks_on_half_resolution_previews_and_reused_token(self):
        frames = []
        for i in range(4):
            frame, rows = jerseys(i, (30, self.navy if i < 2 else self.white))
            mask = np.zeros((240, 360), dtype=bool)
            if i != 2:  # No foreground evidence on the third frame.
                mask[:, 60:108] = True
            row = replace(rows[0], source="sam", temp_track_id="sam-0-1",
                          bbox_xyxy=(60, 0, 108, 200), mask_rle=encode_mask(mask))
            frames.append((frame, [row]))
        result = ids(*frames, appearance=True, source_size=(360, 240), link_sam=True)
        self.assertEqual(result, [["D1"], ["D1"], ["D1"], ["D2"]])


class AssociationTests(unittest.TestCase):
    def test_global_choice_beats_greedy_and_allows_a_miss(self):
        # Greedy takes (0,0) and strands the second track. The two cross-pairs cost .5.
        cost = np.array([[.1, .3], [.2, np.inf], [np.inf, np.inf]])
        self.assertEqual(_assign(cost, 1.5), {0: 1, 1: 0})
        self.assertEqual(_assign(np.array([[2., 1.5]]), 1.5), {})
        self.assertEqual(_assign(np.empty((0, 4)), 1.5), {})

    def test_weak_boxes_can_continue_but_never_start_or_retain_a_track_forever(self):
        def weak(i, t):
            frame, rows = sample(i, t, 12, 80)
            return frame, [replace(r, confidence=.3) for r in rows]

        stats = {}
        result = ids(weak(0, 0), sample(1, .1, 12), weak(2, .2), weak(3, .35),
                     weak(4, .51), sample(5, .55, 12), person_score=.5, metrics=stats)
        self.assertEqual(result, [[], ["D1"], ["D1"], ["D1"], [], ["D2"]])
        self.assertEqual(stats, {"new_tracks": 2, "weak_matches": 2, "weak_discarded": 6})

    def test_strong_wins_over_better_overlapping_weak_and_nonplayers_survive(self):
        frame, rows = sample(1, .1, 10, 14)
        rows[0] = replace(rows[0], confidence=.35)
        rows.append(replace(rows[0], label="basketball"))
        output = list(associate_players([sample(0, 0, 10), (frame, rows)], person_score=.5))
        self.assertEqual(output[-1][1], [replace(rows[1], temp_track_id="D1"), rows[2]])

    def test_chunk_boundary_preserves_sam_motion_and_masks(self):
        def sam(i, t, tokens):
            f, rows = sample(i, t, 10, 14)
            return f, [replace(r, source="sam", temp_track_id=s,
                               mask_rle={"size": [2, 2], "order": "F", "counts": [0, 4]})
                       for r,s in zip(rows, tokens)]

        track = list(associate_players([sam(0, 0, ("sam-0-1", "sam-0-2")),
                                        sam(1, .1, ("sam-0-2", "sam-0-1")),
                                        sam(2, .2, ("sam-2-9", "sam-2-7"))], link_sam=True))
        self.assertEqual([[r.temp_track_id for r in group] for _, group in track],
                         [["D1", "D2"], ["D2", "D1"], ["D2", "D1"]])
        self.assertTrue(all(r.mask_rle["counts"] == [0, 4] for _, group in track for r in group))

    def test_reordered_detections_and_existing_rows(self):
        frame, rows = sample(0, 0, 70, 10, 40)
        rows[-1] = replace(rows[-1], temp_track_id="D1")
        rows.append(replace(rows[0], label="basketball"))
        first, second = associate_players([(frame, rows), sample(1, 0.1, 12, 72)])
        self.assertIs(first[0], frame)
        self.assertIsNone(rows[0].temp_track_id)
        self.assertEqual(first[1][:2], [replace(rows[0], temp_track_id="D3"),
                                       replace(rows[1], temp_track_id="D2")])
        self.assertIs(first[1][2], rows[2])
        self.assertIs(first[1][3], rows[3])
        self.assertEqual([r.temp_track_id for r in second[1]], ["D2", "D3"])

    def test_motion_preserves_direction_through_crossing(self):
        result = ids(sample(0, 0, 0, 50), sample(1, 0.1, 40, 10),
                     sample(2, 0.2, 20, 30), sample(3, 0.3, 20, 30))
        self.assertEqual(result, [["D1", "D2"], ["D2", "D1"], ["D1", "D2"], ["D2", "D1"]])

    def test_predict_by_elapsed_time_across_missing_detections(self):
        result = ids(sample(0, 0, 0), sample(3, 0.1, 8), sample(6, 0.2),
                     sample(40, 0.35, 28), sample(41, 0.76, 28))
        self.assertEqual(result, [["D1"], ["D1"], [], ["D1"], ["D2"]])

    def test_one_match_per_track_and_per_detection(self):
        result = ids(sample(0, 0, 15), sample(1, 0.1, 19, 15), sample(2, 0.2, 15))
        self.assertEqual(result, [["D1"], ["D2", "D1"], ["D1"]])

    def test_expiry_jump_and_bad_scale_create_fresh_ids(self):
        frame, rows = sample(3, 0.3, 80)
        rows[0] = replace(rows[0], bbox_xyxy=(69, 0, 101, 20))
        result = ids(sample(0, 0, 0), sample(1, 0.1, 0), sample(2, 0.2, 80),
                     (frame, rows), max_gap_s=0.08)
        self.assertEqual(result, [["D1"], ["D2"], ["D3"], ["D4"]])
        self.assertEqual(ids(sample(2, 0.2, 0, 80), (frame, rows)), [["D1", "D2"], ["D3"]])
        self.assertEqual(ids(sample(0, 0, 0), sample(1, 0.1, 80)), [["D1"], ["D2"]])

    def test_invalid_timing_or_mixed_clips(self):
        for value in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ids(max_gap_s=value)
        for value in (-1, 0.1, 0.2, float("nan")):
            with self.assertRaises(ValueError):
                ids(sample(0, 0.2), sample(1, value))
        frame, rows = sample(0, 0, 0)
        for changes in ({"clip_id": "other"}, {"frame_id": 1}, {"timestamp_s": 0.01}):
            with self.assertRaises(ValueError):
                ids((frame, [rows[0], replace(rows[0], **changes)]))
