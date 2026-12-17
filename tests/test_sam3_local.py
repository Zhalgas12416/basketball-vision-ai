"""Protocol tests for the optional local model. No CUDA, weights or network needed."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from adapters.base_tracker import decode_mask
from adapters.sam3_local_adapter import track_sam
from adapters.video import VideoFrame


def output():
    mask = np.zeros((1, 4, 8), dtype=bool)
    mask[0, 1:4, 2:6] = True
    return {"out_obj_ids": np.array([3]), "out_probs": np.array([.82]),
            "out_boxes_xywh": np.array([[2/8, 1/4, 3/8, 2/4]]),
            "out_binary_masks": mask}


class SamTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "local.pt"
        self.path.touch()
        self.frames = [VideoFrame(i, t, Image.new("RGB", (8, 4)))
                       for i, t in [(416, 7.), (419, 7.05), (422, 7.11)]]
        self.torch = MagicMock()
        self.torch.backends.cuda.matmul.allow_tf32 = False
        builder = MagicMock()
        self.enterContext(patch.dict(sys.modules, {"torch": self.torch, "sam3": MagicMock(),
                                                   "sam3.model_builder": builder}))
        self.build = builder.build_sam3_predictor
        self.predictor = self.build.return_value
        self.model = self.predictor.model
        self.states = []

        def init_state(*, resource_path, offload_video_to_cpu, async_loading_frames):
            self.assertTrue(offload_video_to_cpu)
            self.assertFalse(async_loading_frames)
            self.torch.backends.cuda.matmul.allow_tf32 = True
            state = {"frames": resource_path}
            self.states.append(state)
            return state

        def propagate(*, inference_state, start_frame_idx, max_frame_num_to_track, reverse):
            self.assertFalse(reverse)
            self.assertEqual(start_frame_idx, 0)
            self.assertEqual(max_frame_num_to_track, len(inference_state["frames"]))
            for i in range(max_frame_num_to_track):
                yield i, output()

        self.model.init_state.side_effect = init_state
        self.model.propagate_in_video.side_effect = propagate

    def assert_clean(self):
        self.assertTrue(all(state == {} for state in self.states))
        self.predictor.shutdown.assert_called_once()
        self.predictor.bf16_context.__exit__.assert_called_once()
        self.model.tracker.bf16_context.__exit__.assert_called_once()
        self.assertFalse(self.torch.backends.cuda.matmul.allow_tf32)
        self.torch.cuda.empty_cache.assert_called_once()

    def test_preserves_pts_mask_and_chunk_local_ids(self):
        result = list(track_sam(iter(self.frames), "court", self.path, chunk_size=2))
        self.assert_clean()
        self.assertEqual(self.build.call_args.kwargs["checkpoint_path"], str(self.path))
        self.assertEqual(self.build.call_args.kwargs["version"], "sam3.1")
        self.assertEqual(self.model.add_prompt.call_count, 2)
        self.assertEqual(self.model.add_prompt.call_args.kwargs["text_str"], "person")
        self.assertEqual([f for f, _ in result], self.frames)
        rows = [detections[0] for _, detections in result]
        self.assertEqual([r.temp_track_id for r in rows], ["sam-416-3", "sam-416-3", "sam-422-3"])
        self.assertEqual([(r.frame_id, r.timestamp_s) for r in rows],
                         [(416, 7.), (419, 7.05), (422, 7.11)])
        self.assertEqual(rows[0].bbox_xyxy, (2, 1, 6, 4))
        np.testing.assert_array_equal(decode_mask(rows[0].mask_rle), output()["out_binary_masks"][0])

    def test_early_close_releases_partial_chunk(self):
        stream = track_sam(self.frames, "court", self.path)
        next(stream)
        stream.close()
        self.assert_clean()

    def test_prompt_failure_releases_state(self):
        self.model.add_prompt.side_effect = RuntimeError("inference failed")
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            next(track_sam(self.frames, "court", self.path))
        self.assert_clean()

    def test_wrong_local_index_is_never_attached_to_a_frame(self):
        self.model.propagate_in_video.side_effect = lambda **kwargs: ((1, output()) for _ in range(1))
        with self.assertRaisesRegex(ValueError, "order"):
            next(track_sam(self.frames, "court", self.path))
        self.assert_clean()

    def test_short_stream_rejected(self):
        self.model.propagate_in_video.side_effect = lambda **kwargs: ((0, output()) for _ in range(1))
        with self.assertRaises(ValueError):
            list(track_sam(self.frames, "court", self.path))
        self.assert_clean()

    def test_wrong_mask_size_rejected_before_encoding(self):
        def malformed(**kwargs):
            result = output()
            result["out_binary_masks"] = np.ones((1, 8, 4), dtype=bool)
            yield 0, result

        self.model.propagate_in_video.side_effect = malformed
        with self.assertRaisesRegex(ValueError, "dimensions"):
            next(track_sam(self.frames, "court", self.path))
        self.assert_clean()

    def test_invalid_settings_fail_before_build(self):
        for kwargs in ({"prompt": " "}, {"chunk_size": 0}, {"chunk_size": True}):
            with self.assertRaises(ValueError):
                next(track_sam(self.frames, "court", self.path, **kwargs))
        with self.assertRaises(FileNotFoundError):
            next(track_sam(self.frames, "court", self.path.with_suffix(".missing")))
        self.build.assert_not_called()

    def test_empty_frames_remain_on_original_timeline(self):
        def empty(**kwargs):
            for index in range(kwargs["max_frame_num_to_track"]):
                yield index, {key: np.array([]) for key in output()}

        self.model.propagate_in_video.side_effect = empty
        self.assertEqual(list(track_sam(self.frames, "court", self.path)),
                         [(f, []) for f in self.frames])
        self.assert_clean()
