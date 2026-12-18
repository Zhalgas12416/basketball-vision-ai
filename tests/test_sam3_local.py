"""Protocol tests for the optional local model. No CUDA, weights or network needed."""

import json
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from adapters.base_tracker import decode_mask
from adapters.ball_crop import BallCrop
from adapters.sam3_local_adapter import decoder_attention, track_sam
from adapters.video import VideoFrame
from adapters.track_cache import read_tracks
from main import main
from visualization.review import read_review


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
        self.torch.__version__ = "test"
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

    def test_decoder_fallback_restores_selector_on_error(self):
        model, attention = MagicMock(), MagicMock()
        decoder = model.decoder
        selector = decoder.sdpa_kernel
        backend = attention.SDPBackend
        self.torch.backends.cuda.is_flash_attention_available.return_value = False
        with patch.dict(sys.modules, {"sam3.model": model, "torch.nn.attention": attention}):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                with decoder_attention(self.torch) as policy:
                    self.assertEqual(policy, "efficient_or_math")
                    decoder.sdpa_kernel(backend.FLASH_ATTENTION)
                    selector.assert_called_once_with([backend.EFFICIENT_ATTENTION, backend.MATH])
                    decoder.sdpa_kernel(backend.MATH)
                    selector.assert_called_with(backend.MATH)
                    raise RuntimeError("stop")
            self.assertIs(decoder.sdpa_kernel, selector)

    def test_supported_flash_preserves_upstream_policy(self):
        self.torch.backends.cuda.is_flash_attention_available.return_value = True
        self.torch.backends.cuda.flash_sdp_enabled.return_value = True
        with decoder_attention(self.torch) as policy:
            self.assertEqual(policy, "flash")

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

    def test_incomplete_official_download_fails_before_build(self):
        path = self.path.with_name("sam3.1_multiplex.pt")
        path.write_bytes(b"partial")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            next(track_sam(self.frames, "court", path))
        self.build.assert_not_called()

    def test_empty_frames_remain_on_original_timeline(self):
        def empty(**kwargs):
            for index in range(kwargs["max_frame_num_to_track"]):
                yield index, {key: np.array([]) for key in output()}

        self.model.propagate_in_video.side_effect = empty
        self.assertEqual(list(track_sam(self.frames, "court", self.path)),
                         [(f, []) for f in self.frames])
        self.assert_clean()

    def test_serial_prompts_crop_and_gpu_metrics(self):
        sizes = []
        original = self.model.init_state.side_effect

        def setup(**kwargs):
            self.assertTrue(all(state == {} for state in self.states))
            sizes.append(kwargs["resource_path"][0].size)
            return original(**kwargs)

        def propagate(**kwargs):
            images = kwargs["inference_state"]["frames"]
            for n, image in enumerate(images):
                result = output()
                if image.size == (4, 3):
                    result["out_binary_masks"] = np.ones((1, 3, 4), dtype=bool)
                    result["out_boxes_xywh"] = np.array([[0, 0, 3/4, 2/3]])
                yield n, result

        self.model.init_state.side_effect = setup
        self.model.propagate_in_video.side_effect = propagate
        self.torch.cuda.max_memory_allocated.return_value = 50 * 2**20
        self.torch.cuda.max_memory_reserved.return_value = 90 * 2**20
        metrics = {}
        result = list(track_sam(self.frames, "court", self.path, chunk_size=2,
                                targets=("player", "basketball", "hoop"),
                                ball_roi=(3, 1, 7, 4), metrics=metrics))
        self.assert_clean()
        self.build.assert_called_once()
        self.assertEqual(sizes, [(8, 4), (4, 3), (8, 4)] * 2)
        prompts = [call.kwargs["text_str"] for call in self.model.add_prompt.call_args_list]
        self.assertEqual(prompts, ["person", "basketball", "basketball hoop"] * 2)
        self.assertEqual(metrics["peak_allocated_mib"], 50)
        self.assertEqual(metrics["peak_reserved_mib"], 90)
        self.assertEqual((metrics["chunks"], metrics["frames"]), (2, 3))
        for frame, rows in result:
            self.assertEqual([r.label for r in rows], ["player", "basketball", "hoop"])
            self.assertEqual(len(set(r.temp_track_id for r in rows)), 3)
            self.assertEqual(rows[1].bbox_xyxy, (3, 1, 7, 4))
            expected = np.zeros((4, 8), dtype=bool)
            expected[1:4, 3:7] = True
            np.testing.assert_array_equal(decode_mask(rows[1].mask_rle), expected)
            self.assertTrue(all(r.timestamp_s == frame.timestamp_s for r in rows))

    def test_bad_targets_and_crops(self):
        for targets, crop in [((), None), (("rim",), None), (("hoop", "hoop"), None),
                              (("player",), (0, 0, 4, 3)), (("basketball",), (3, 0, 2, 3)),
                              (("basketball",), (0, 0, 9, 4))]:
            with self.subTest(targets=targets, crop=crop), self.assertRaises(ValueError):
                list(track_sam(self.frames, "court", self.path, targets=targets, ball_roi=crop))

    def test_dynamic_offsets_restore_each_mask_in_a_chunk(self):
        frames = [VideoFrame(i, i/10, Image.new("RGB", (20, 4))) for i in range(4)]
        for frame, x in zip(frames, (2, 3, 2, 6)):
            frame.image.paste((180 - 20*frame.frame_id, 80, 40), (x, 1, x+4, 4))
        crop = BallCrop((0, 0, 8, 4), (20, 4))

        def propagate(**kwargs):
            for i, image in enumerate(kwargs["inference_state"]["frames"]):
                self.assertEqual(image.size, (8, 4))
                result = output()
                result["out_boxes_xywh"][0, 0] += i/8
                result["out_binary_masks"] = np.roll(result["out_binary_masks"], i, axis=2)
                yield i, result

        self.model.propagate_in_video.side_effect = propagate
        offsets = []
        for frame, rows in track_sam(frames, "court", self.path, chunk_size=2,
                                     targets=("basketball",), dynamic_crop=crop):
            row, = rows
            offsets.append(frame.ball_roi[0])
            crop.observe(row)
            x = offsets[-1] + 2 + frame.frame_id % 2
            self.assertEqual(row.bbox_xyxy, (x, 1, x+4, 4))
            expected = np.zeros((4, 20), dtype=bool)
            expected[1:, x:x+4] = True
            np.testing.assert_array_equal(decode_mask(row.mask_rle), expected)
        self.assertEqual(offsets, [0, 0, 0, 3])
        self.assert_clean()

    def test_static_ball_does_not_suppress_fallback_or_other_prompts(self):
        from adapters.ball_detector import merge_ball
        from adapters.base_tracker import Observation

        crop = BallCrop((0, 0, 8, 4), (8, 4))
        metrics = {}
        self.torch.cuda.max_memory_allocated.return_value = 0
        self.torch.cuda.max_memory_reserved.return_value = 0
        stream = track_sam(self.frames, "court", self.path, chunk_size=2,
                           targets=("player", "basketball", "hoop"), dynamic_crop=crop,
                           metrics=metrics)
        sources = []
        for frame, rows in stream:
            self.assertEqual([r.label for r in rows if r.label != "basketball"], ["player", "hoop"])

            def fallback(clip, i, t):
                return [Observation(clip, i, t, "basketball", (5, 1, 7, 3), "fallback", .7)]

            ball = merge_ball("court", frame.frame_id, frame.timestamp_s, rows, fallback)[-1]
            crop.observe(ball)
            sources.append(ball.source)
        self.assertEqual(sources, ["sam", "fallback", "fallback"])
        self.assertEqual(metrics["static_ball_rejections"], 2)
        self.assert_clean()

    def test_cli_preserves_primary_gaps_for_fair_fallback_scoring(self):
        folder = self.path.parent
        marks = folder / "marks.json"
        marks.write_text(json.dumps({
            "clip_id": "court", "frame_id": 416, "timestamp_s": 7.0, "image_size": [8, 4],
            "court_size": [7, 3], "units": "m",
            "landmarks": [{"name": str(i), "xy": [x, y], "uv": [x, 3-y]}
                          for i, (x, y) in enumerate([(0, 0), (7, 0), (7, 3), (0, 3)])]
        }))
        labels = folder / "labels.csv"
        labels.write_text("clip_id,frame_id,u,v\ncourt,416,4,2\ncourt,419,4,2\n")
        out = folder / "test"
        self.torch.cuda.get_device_name.return_value = "mock"
        self.torch.cuda.max_memory_allocated.return_value = 1
        self.torch.cuda.max_memory_reserved.return_value = 2

        def propagate(**kwargs):
            for i in range(kwargs["max_frame_num_to_track"]):
                if i == 1 and self.model.add_prompt.call_args.kwargs["text_str"] == "basketball":
                    yield i, {key: np.array([]) for key in output()}
                else:
                    yield i, output()

        self.model.propagate_in_video.side_effect = propagate
        from adapters.base_tracker import Observation
        with (patch("main.iter_frames", return_value=(f for f in self.frames)),
              patch("adapters.onnx_ball.load_ball_detector") as load, redirect_stdout(StringIO())):
            load.return_value.return_value = [Observation("court", 419, 7.05, "basketball",
                                                         (2, 1, 6, 4), "fallback", 0.9)]
            main(["track", "video", str(marks), "--tracker", "sam", "--end", "8",
                  "--checkpoint", str(self.path), "--chunk-size", "2", "--ball-labels", str(labels),
                  "--ball-model", "ball.onnx", "--appearance", "--out", str(out)])
        load.return_value.assert_called_once_with("court", self.frames[1])
        stats = json.loads((out / "summary.json").read_text())
        self.assertEqual(stats["ball_evaluation"]["primary"]["hits"], 1)
        self.assertEqual(stats["ball_evaluation"]["combined"]["hits"], 2)
        self.assertEqual(stats["frames_with_hoop"], 3)
        self.assertEqual(stats["settings"]["gpu"]["frames"], 3)
        self.assertEqual(stats["settings"]["association"]["appearance"]["image_frames"], 3)
        self.assertEqual(len(list(read_tracks(out / "tracks.parquet"))), 9)
        self.assertEqual(read_review(out / "review.html")["frames"][0]["hoops"], [[2, 1, 6, 4]])
        before = list(read_tracks(out / "tracks.parquet"))
        self.assertEqual([r.temp_track_id for r in before if r.label == "player"], ["D1"]*3)
        replay = folder / "replay"
        with redirect_stdout(StringIO()):
            main(["retrack", str(out), "--player-gap", "0.055", "--appearance", "--out", str(replay)])
        summary = json.loads((replay / "summary.json").read_text())
        self.assertEqual(summary["settings"]["association"]["appearance"]["image_frames"],
                         stats["preview_frames"])
        revised = list(read_tracks(replay / "tracks.parquet"))
        self.assertEqual([r.temp_track_id for r in revised if r.label == "player"], ["D1", "D1", "D2"])
        self.assertEqual([r for r in before if r.label != "player"],
                         [r for r in revised if r.label != "player"])
        self.assertEqual(read_review(replay / "review.html")["frames"][-1]["players"][0]["id"], "D2")
