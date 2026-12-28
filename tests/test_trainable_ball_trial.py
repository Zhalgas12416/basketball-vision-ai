import unittest
import numpy as np
import torch
from evaluation.trainable_ball_trial import obj_terms,pack_boxes,origin

class TrainableTrialTests(unittest.TestCase):
    def test_ignored_cells_exactly_zero_gradient(self):
        x=torch.zeros(2,4,requires_grad=True)
        target=torch.tensor([[1.,0.,1.,0.],[0.,0.,0.,0.]])
        y=obj_terms(x,target,torch.tensor([True,False])).sum()/2
        y.backward()
        self.assertEqual(x.grad[0,1].item(),0.)
        self.assertEqual(x.grad[0,3].item(),0.)
        self.assertTrue(bool((x.grad[0,[0,2]]<0).all()))
        self.assertTrue(bool((x.grad[1]>0).all()))
        self.assertTrue(torch.isfinite(y).item())
    def test_background_only_and_invalid(self):
        x=torch.zeros(1,8400,requires_grad=True)
        v=obj_terms(x,torch.zeros_like(x),torch.tensor([False])).sum()
        self.assertAlmostEqual(float(v),np.log(2),places=5)
        v.backward();self.assertTrue(bool((x.grad>0).all()))
        with self.assertRaises(ValueError):obj_terms(x,torch.zeros_like(x),torch.tensor([True]))
    def test_verified_native_crop(self):
        for box in ([0,0,20,20],[1890,1050,1920,1080],[800,300,820,330]):
            x,y,b=origin(box,"test")
            self.assertEqual([x+b[0],y+b[1],x+b[0]+b[2],y+b[1]+b[3]],list(box))
            self.assertTrue(0<=x<=1280 and 0<=y<=440)
            t=pack_boxes([b]);self.assertEqual(t[0,3:5].tolist(),b[2:])
        self.assertEqual(np.count_nonzero(pack_boxes([])),0)
        with self.assertRaises(ValueError):pack_boxes([[630,630,20,20]])
