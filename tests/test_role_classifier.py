import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from identification.role_classifier import (
    role_features, features_for_rows, fit_role, score_role, VARIANTS
)


class RoleClassifier(unittest.TestCase):
    def setUp(self):
        self.rgb=np.full((140,100,3),170,dtype=np.uint8)
        self.box=(10,10,80,130)

    def test_missing_cues_and_crop(self):
        a=role_features(self.rgb,self.box,{})
        b=role_features(self.rgb,self.box,{"floor":.5})
        self.assertEqual(a.shape,(35,))
        self.assertTrue(np.isfinite(a).all())
        self.assertNotEqual(a.tolist(),b.tolist())
        self.assertTrue(np.isfinite(role_features(self.rgb,(0,0,3,8),{})).all())

    def test_directional_stripes(self):
        v=self.rgb.copy()
        h=self.rgb.copy()
        v[:,::4,:]=0
        h[::4,:,:]=0
        a=role_features(v,self.box,{})
        b=role_features(h,self.box,{})
        self.assertGreater(a[-4],a[-3])
        self.assertGreater(b[-3],b[-4])

    def test_fit_predict(self):
        a=role_features(self.rgb,self.box,{"scale":1.})
        b=role_features(self.rgb,self.box,{"scale":0.})
        b[-2:]=1.
        X=np.array([a,b,a,b,a,b])
        y=np.array([1,0,1,0,1,0])
        for variant in VARIANTS:
            model=fit_role(X,y,variant)
            s=score_role(model,X)
            self.assertEqual(s.shape,(6,))
            self.assertGreater(s[0],s[1])
            self.assertEqual(s[0],s[2])
        with self.assertRaises(ValueError):
            fit_role(X,np.ones(6))
        with self.assertRaises(ValueError):
            role_features(self.rgb,(0,0,0,8),{})

    def test_full_frame_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.png"
            Image.fromarray(self.rgb).save(path)
            clips={"x":{1:(0.,path,True),2:(.2,path,False)}}
            rows=[dict(clip_id="x",frame_id=f,box=self.box,temp_track_id="p") for f in (1,2)]
            x=features_for_rows(rows,clips)
            self.assertEqual(x.shape,(2,35))
            self.assertTrue(np.isfinite(x).all())


if __name__=="__main__":
    unittest.main()
