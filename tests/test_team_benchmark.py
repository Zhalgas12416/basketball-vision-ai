from pathlib import Path
import tempfile
import unittest

from evaluation.team_cache import dataset
from evaluation.team_statistics import match, metrics
from identification.team_prototypes import classify
from identification.team_stress import scene
from configs.team_classification import CANDIDATE


def item(label, output, frame=1):
    return dict(clip_id="one",frame_id=frame,timestamp_s=frame,truth=label,team=output,
                temp_track_id=str(frame),subject=None,active=True,p_a=None,iou=.8,failure="fixture")


class TeamBenchmark(unittest.TestCase):
    def test_duplicate_and_far_boxes(self):
        ref = dict(box=(0,0,10,10))
        pairs = list(match([ref],[ref,ref,dict(box=(50,50,60,60))]))
        self.assertEqual(sum(a is not None and b is not None for a,b,_ in pairs),1)
        self.assertEqual(len(pairs),3)
        self.assertEqual(len(list(match([ref],[dict(box=(0,0,4,10))]))),2)

    def test_no_predictions(self):
        s = metrics([item("A","MISSING")])
        self.assertEqual(s["end_to_end"],0)
        self.assertIsNone(s["accuracy"])
        self.assertIsNone(s["precision"])

    def test_permutation_is_fixed_per_game(self):
        s = metrics([item("A","B"),item("B","A",2),item("A","A",3)])
        self.assertEqual(s["aligned_correct"],2)
        self.assertEqual(s["correct"],1)

    def test_denominators(self):
        s = metrics([item("A","A"),item("B","AMBIGUOUS",2),item("B","MISSING",3),
                     item("UNKNOWN","B",4),item("NONPLAYER","A",5)])
        self.assertEqual((s["end_to_end"],s["accuracy"],s["precision"]),(1/3,.5,1))
        self.assertEqual(s["other_assigned"],1)
        self.assertEqual(s["false_acceptance"],1)
        self.assertEqual(s["coverage"],.5)

    def test_future_images_cannot_change_prototypes(self):
        rows = list(scene("clean"))
        old = classify(rows,**CANDIDATE)
        for row in rows[-8:]:
            row["vectors"]["adaptive","hsv"] = None
        new = classify(rows,**CANDIDATE)
        self.assertEqual([r["prototypes"] for r in old],[r["prototypes"] for r in new])
        self.assertEqual([r["p_a"] for r in old[:-8]],[r["p_a"] for r in new[:-8]])

    def test_split_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train","validation","test"):
                (root/f"{split}_frames.csv").write_text(
                    "clip_id,frame_id,timestamp_s,image,calibration\n"+
                    "".join(f"same,{i},{i},im.png,{int(i<2)}\n" for i in range(12)))
            with self.assertRaisesRegex(ValueError,"multiple splits"):
                dataset(root)
