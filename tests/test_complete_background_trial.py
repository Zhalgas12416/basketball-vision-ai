import unittest
import torch
from evaluation.trainable_ball_trial import obj_terms
from evaluation.complete_background_trial import matched_schedule

class CompleteBackgroundTests(unittest.TestCase):
    def test_only_new_gradient_on_verified_positive_background(self):
        x=torch.zeros(2,4,requires_grad=True);t=torch.tensor([[1.,0.,1.,0.],[0.,0.,0.,0.]])
        p=torch.tensor([True,False])
        obj_terms(x,t,p).sum().backward();a=x.grad.clone();x.grad.zero_()
        obj_terms(x,t,p,full_positive=True).sum().backward();b=x.grad
        self.assertTrue(torch.equal(a[1],b[1]))
        self.assertTrue(torch.equal(a[0,[0,2]],b[0,[0,2]]))
        self.assertEqual(a[0,1].item(),0)
        self.assertGreater(b[0,1].item(),0)
    def test_fixed_common_schedule(self):
        p=[dict(kind="old_positive",index=g*100+i,group=g,state=("partial" if i<5 else "visible")) for g in (1,2) for i in range(10)]
        n=[dict(index=g*10+i,group=g) for g in (1,2) for i in range(3)]
        a=matched_schedule(p,n,300);self.assertEqual(a,matched_schedule(p,n,300))
        self.assertEqual(len(a),300)
        self.assertTrue(all(x[0][1]//100==x[1][1]//10 for x in a))
