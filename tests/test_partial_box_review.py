import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.box_review import Decisions
from evaluation.hard_negative_queue import digest_bytes, file_sha
from evaluation.partial_box_review import proposal, select_rows, load_review_image, check_reviews


class PartialBoxReviewTests(unittest.TestCase):
    def test_proposal_is_only_a_bounded_starting_box(self):
        self.assertEqual(proposal(2, 3, 10), [0, 0, 7, 8])
        self.assertEqual(proposal(100, 100, 20), [90, 90, 110, 110])
        for value in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                proposal(100, 100, value)

    def test_only_positive_native_tasks_retained(self):
        doc = {"sha256": "source", "width": 1920, "height": 1080,
               "time_base": [1, 30], "origin_pts": 0,
               "clips": [{"targets": [0,1,2], "source_pts": [10,11,12]}],
               "labels": {"0": {"state":"partial","clip":0,"clip_frame":0,"source_pts":10,"u":10,"v":20,"diameter":8},
                          "1": {"state":"occluded","clip":0,"clip_frame":1,"source_pts":11},
                          "2": {"state":"visible","clip":0,"clip_frame":2,"source_pts":12,"u":20,"v":30,"diameter":9}}}
        rows=select_rows("game-1", doc)
        self.assertEqual([r["source_pts"] for r in rows],[10,12])
        self.assertEqual([r["state"] for r in rows],["partial","visible"])
        self.assertTrue(all(r["split"]=="dev" for r in rows))

    def test_review_image_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            a=np.zeros((1080,1920,3), dtype=np.uint8)
            np.save(root/"000.npy",a,allow_pickle=False)
            row={"image_file":"000.npy","array_sha256":digest_bytes(a)}
            np.testing.assert_array_equal(load_review_image(root,row),a)
            row["array_sha256"]="0"*64
            with self.assertRaises(ValueError):
                load_review_image(root,row)
            row["image_file"]="../000.npy"
            with self.assertRaises(ValueError):
                load_review_image(root,row)

    def test_no_unreviewed_or_rejected_target_becomes_positive(self):
        items=[{"row":{"split":"dev","source":"s","source_pts":10,"state":"partial","game":"game-1"},"box":[10,20,30,40]},
               {"row":{"split":"dev","source":"s","source_pts":11,"state":"visible","game":"game-1"},"box":[10,20,30,40]}]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);q=root/"queue.json";q.write_text(json.dumps(items))
            store=Decisions(root)
            with self.assertRaises(ValueError):
                check_reviews(items, store.doc, file_sha(q))
            store.decide(0,"accepted",[11,21,31,41])
            store.decide(1,"uncertain",None)
            out=check_reviews(items,store.doc,file_sha(q))
            self.assertEqual(out["counts"],{"accepted":1,"uncertain":1})
            self.assertEqual(out["accepted"][0]["xyxy"],[11,21,31,41])
            self.assertEqual(len(out["accepted"]),1)
            store.doc["reviews"]["0"]["source_pts"]=99
            with self.assertRaises(ValueError):
                check_reviews(items,store.doc,file_sha(q))
