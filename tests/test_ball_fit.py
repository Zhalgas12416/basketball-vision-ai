import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    find_spec("torch") and find_spec("onnx"), "Needs training environment"
)
class HeadTests(unittest.TestCase):
    def setUp(self):
        import torch

        from evaluation import ball_fit

        self.raw = torch.zeros(3, 1, 1, 15)
        self.raw[..., :6] = torch.tensor([20, 20, 20, 20, 0.9, 0.8])
        self.boxes = torch.tensor([[10, 10, 20, 20], [0, 0, 0, 0], [50, 50, 20, 20]])
        self.valid, self.iou = ball_fit.geometry(self.raw, self.boxes)

    def test_false_detection_on_positive_counts_twice(self):
        from evaluation.ball_fit import measure

        self.assertEqual(
            measure(self.raw, self.valid, self.iou, self.boxes, 0.35), [1, 2, 1]
        )
        self.raw[1, ..., 6] = 1
        self.assertEqual(
            measure(self.raw, self.valid, self.iou, self.boxes, 0.35), [1, 1, 1]
        )

    def test_held_out_changes_do_not_modify_weights(self):
        import torch

        from evaluation.ball_fit import fit

        x = torch.ones(3, 2, 1, 1, 192)
        x[1] *= -1
        args = (
            x,
            torch.zeros(1, 193),
            self.raw,
            self.valid,
            self.iou,
            torch.tensor([True, True, False]),
            0,
        )
        a, log = fit(*args)
        x[2] *= 300
        self.iou[2] = 1
        b, _ = fit(*args)
        self.assertTrue(torch.equal(a, b))
        self.assertLess(log["loss"][-1], log["loss"][0])
