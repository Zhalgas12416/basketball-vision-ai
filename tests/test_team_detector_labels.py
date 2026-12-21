import unittest

from PIL import Image, ImageDraw

from evaluation.team_detector_labels import crop_matches
from evaluation.team_detector_replay import chronological_records


class DetectorTeamLabelsTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (96, 60), "black")
        draw = ImageDraw.Draw(self.image)
        draw.rectangle((0, 0, 23, 49), fill="red")
        draw.rectangle((24, 0, 47, 49), fill="blue")
        draw.rectangle((48, 0, 71, 49), fill="blue")
        self.boxes = {7: (0, 0, 24, 50), 4: (24, 0, 48, 50)}

    def test_links_content_independently_of_crop_filename_and_order(self):
        crops = [("arbitrary_7", self.image.crop(self.boxes[4])),
                 ("arbitrary_4", self.image.crop(self.boxes[7]))]
        matched, excluded = crop_matches(self.image, self.boxes, crops)
        self.assertEqual({i: label for i, (label, _) in matched.items()},
                         {4: "arbitrary_7", 7: "arbitrary_4"})
        self.assertEqual(sum(excluded.values()), 0)

    def test_rejects_two_equally_plausible_boxes(self):
        boxes = dict(self.boxes)
        boxes[10] = (48, 0, 72, 50)
        matched, excluded = crop_matches(self.image, boxes, [("blue", self.image.crop(self.boxes[4]))])
        self.assertEqual(matched, {})
        self.assertEqual(excluded["ambiguous"], 1)

    def test_rejects_two_crops_claiming_one_box(self):
        crop = self.image.crop(self.boxes[7])
        matched, excluded = crop_matches(self.image, self.boxes, [("first", crop), ("second", crop)])
        self.assertEqual(matched, {})
        self.assertEqual(excluded["duplicate_box_candidates"], 2)


class DetectorTeamChronologyTest(unittest.TestCase):
    def test_publisher_partition_order_is_not_calibration_order(self):
        keys = [("game", 100), ("game", 5), ("game", 30)]
        rows = [dict(game=game, frame=frame) for game, frame in keys]
        self.assertEqual([r["frame"] for r in chronological_records(rows, keys)], [5, 30, 100])
        with self.assertRaisesRegex(ValueError, "Unexpected frame order"):
            chronological_records(rows[::-1], keys)
