import unittest
from evaluation.complete_crop_review import choose,summarize

class CompleteCropTests(unittest.TestCase):
    def test_selection_no_held_group(self):
        old=[];new=[]
        for g in (0,1,2):
            old += [dict(index=g*100+i,group=g,state=("partial" if i<3 else "visible")) for i in range(15)]
            new += [dict(index=g*100+i,group=g,state="partial") for i in range(4)]
        p={"old_positive":old,"new_positive":new}
        r=choose(p);self.assertEqual(r,choose(p));self.assertEqual(len(r),34)
        self.assertTrue(all(x["group"] in (1,2) for x in r))
        self.assertEqual(sum(x["kind"]=="old_positive" and x["state"]=="partial" for x in r),6)
    def test_only_explicit_complete_crops(self):
        panel={"cases":[dict(id=str(i),kind="old_positive",index=i,group=1,state="partial",image_sha256="a",box=[1,1,10,10]) for i in range(3)]}
        r={"panel_sha256":"pin","reviewer":"test","decisions":{"0":"single_confirmed","1":"extra_or_wrong","2":"uncertain"}}
        out=summarize(panel,r,"pin")
        self.assertEqual(len(out["complete_positive"]),1)
        self.assertFalse(out["fit_authorized"])
        r["decisions"].pop("2")
        with self.assertRaises(ValueError):summarize(panel,r,"pin")
