import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    find_spec("torch") and find_spec("onnx"), "Needs training environment"
)
class GateTests(unittest.TestCase):
    def test_first_failure_and_ranking(self):
        import torch

        from evaluation.ball_gates import diagnose

        raw = torch.zeros(7, 2, 15)
        raw[:, 0, :6] = torch.tensor([20, 20, 10, 10, 0.8, 0.8])
        raw[0, 0, 0] = 60
        raw[1, 0, 4] = 0.2
        raw[2, 0, 4:6] = 0.5
        raw[3, 0, 6] = 0.9
        raw[4, 1, :6] = torch.tensor([60, 60, 10, 10, 0.9, 0.9])
        boxes = torch.tensor([[15, 15, 10, 10]] * 6 + [[0, 0, 0, 0]])
        result = diagnose(raw, boxes, 0.35)
        self.assertEqual(
            result["losses"],
            dict.fromkeys(
                ["geometry", "objectness", "ball_factor", "wrong_class", "ranking"], 1
            ),
        )
        self.assertEqual(result["baseline"]["tp"], 1)
        self.assertEqual(result["baseline"]["fp"], 3)
        self.assertEqual(result["eligible_top5"], 2)
        self.assertEqual(result["no_class_gate"]["tp"], 2)

    def test_loss_gradients(self):
        import torch

        from evaluation.ball_sweep import objective

        for kind in ("bce", "balanced", "focal"):
            z = torch.zeros(3, requires_grad=True)
            objective(z, torch.tensor([1.0, 0.0, 0.0]), kind).backward()
            self.assertLess(z.grad[0], 0)
            self.assertTrue((z.grad[1:] > 0).all())
