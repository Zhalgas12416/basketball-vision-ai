import unittest
import numpy as np

from identification.robust_team_prototypes import discover, METHODS


SPEC = ("adaptive", "hsv")


def make_rows(colors, frames=(0., 1.), *, same_track=False):
    return [dict(vectors={SPEC:np.array(c)},timestamp_s=t,
                 temp_track_id=str(i) if same_track else f"{i}:{t}",
                 rgb=[c[2]]*3, active_score=.8,truth="never_used")
            for t in frames for i,c in enumerate(colors)]


class SupportedPair(unittest.TestCase):
    def test_two_uniform_modes_with_outlier(self):
        a = [0., .35, .3]
        b = [-.45, -.1, .75]
        c = [1., 0., .99]
        colors = [a,a,[0., .37,.31],b,b,[-.44,-.12,.72],c]
        rows = make_rows(colors)
        for method in METHODS:
            centers, kept = discover(rows,SPEC,method,"track")
            self.assertIsNotNone(centers, method)
            np.testing.assert_allclose(centers,[a,b],atol=.025)
            self.assertLess(len(kept),len(rows))

    def test_reference_independent(self):
        rows = make_rows([[0.,.2,.2]]*2 + [[.5,-.1,.8]]*2)
        centers,_ = discover(rows,SPEC,"supported_pair_strict","track")
        for r in rows:
            r["truth"]="A" if r["truth"]=="never_used" else "B"
            r["subject"]="fake"
        blind,_ = discover(rows,SPEC,"supported_pair_strict","track")
        np.testing.assert_array_equal(centers,blind)

    def test_small_support_and_ambiguous_kit(self):
        rows = make_rows([[0.,.35,.3],[0.,.36,.3]])
        self.assertIsNone(discover(rows,SPEC,"supported_pair","track")[0])
        rows = make_rows([[0.,.35,.3]]*3,frames=(0.,))
        self.assertIsNone(discover(rows,SPEC,"supported_pair","track")[0])

    def test_strict_requires_temporal_support(self):
        rows = make_rows([[0.,.35,.3]]*3+[[.4,-.3,.8]]*3,frames=(0.,))
        self.assertIsNotNone(discover(rows,SPEC,"supported_pair","track")[0])
        self.assertIsNone(discover(rows,SPEC,"supported_pair_strict","track")[0])

    def test_crowd_visible_only_once(self):
        a,b = [0.,.35,.3],[-.45,-.1,.75]
        ref = [1.,0.,.99]
        rows = make_rows([a,a,a,b,b,b],frames=(0.,1.))
        crowd = make_rows([ref]*12,frames=(0.,))
        for i,row in enumerate(crowd):
            row["temp_track_id"] = f"crowd:{i}"
        for r in crowd:
            r["active_score"] = .6
        centers,_ = discover(rows+crowd,SPEC,"supported_pair_strict","track")
        np.testing.assert_allclose(centers,[a,b],atol=.025)

    def test_same_track_not_recounted(self):
        rows = make_rows([[0.,.35,.3],[.7,0.,.8]],frames=tuple(range(20)),same_track=True)
        self.assertIsNone(discover(rows,SPEC,"supported_pair","track")[0])
        self.assertIsNotNone(discover(rows,SPEC,"supported_pair","frame")[0])

if __name__=="__main__":
    unittest.main()
