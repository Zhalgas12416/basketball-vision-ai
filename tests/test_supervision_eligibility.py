import unittest
import numpy as np
from evaluation.supervision_eligibility import plan, objectness_mask

class EligibilityTests(unittest.TestCase):
    def setUp(self):
        groups=["a","b","c"]
        self.m={"split_plan":{"development":groups,"test":["x"],"folds":[{"train":[g for g in groups if g!=s],"validation":[s]} for s in groups]},
                "items":[{"row":i,"source":g,"source_pts":str(i),"array_sha256":f"old{i}","state":"partial"} for i,g in enumerate(groups)]+
                         [{"row":3,"source":"a","source_pts":"3","array_sha256":"old3","state":"absent"}],
                "excluded":{"4":"unverified_absence","5":"unverified_absence","6":"unverified_absence"}}
        self.new={"counts":{"accepted":3},"accepted":[{"source":g,"source_pts":10+i,"array_sha256":f"new{i}","state":"visible","split":"dev"} for i,g in enumerate(groups)]}
        self.neg={"new_patches":[{"row":4+i,"group":i,"array_sha256":f"neg{i}","queue_index":i,"patch_sha256":f"patch{i}"} for i in range(3)]}

    def test_folds_use_only_permitted_supervision(self):
        p=plan(self.m,self.new,self.neg)
        self.assertEqual(p["counts"],{"old_positive":3,"new_positive":3,"verified_background":3,"excluded_old_absence":1})
        for f in p["folds"]:
            self.assertEqual(len(f["control_train"]["old_positive"]),2)
            self.assertEqual(len(f["treatment_train"]["new_positive"]),2)
            self.assertEqual(len(f["control_train"]["verified_background"]),2)
            self.assertEqual(f["evaluation"]["old_absence"],[3] if f["held_group"]==0 else [])
        self.assertFalse(p["fit_authorized"])

    def test_duplicate_or_heldout_fails(self):
        self.new["accepted"][0]["source_pts"]=0
        with self.assertRaises(ValueError):plan(self.m,self.new,self.neg)
        self.new["accepted"][0]["source_pts"]=10
        self.new["accepted"][0]["source"]="x"
        with self.assertRaises(ValueError):plan(self.m,self.new,self.neg)

    def test_mask_never_supervises_unknown_background(self):
        fg=np.array([[True,False,False],[False,False,False]], dtype=bool)
        np.testing.assert_array_equal(objectness_mask(fg[0],"foreground_only"),fg[0])
        np.testing.assert_array_equal(objectness_mask(fg[1],"verified_background"),[True,True,True])
        with self.assertRaises(ValueError):objectness_mask(fg[0],"verified_background")
        with self.assertRaises(ValueError):objectness_mask(fg[1],"foreground_only")
        with self.assertRaises(ValueError):objectness_mask(fg[1],"excluded")
