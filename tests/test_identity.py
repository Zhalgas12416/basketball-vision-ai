"""Jersey evidence and identity continuity on synthetic images and tracks."""

from contextlib import redirect_stdout
import csv
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from adapters.base_tracker import Observation, encode_mask
from adapters.track_cache import read_tracks, write_tracks
from adapters.video import VideoFrame
from identification.jersey_ocr import load_smolvlm, match_template, number, torso, vote
from identification.track_stitcher import segment, split_track, stitch
from scripts.identify_run import check_still
from main import main
from visualization.review import read_review, review_file


def player(i, key="a", x=10):
    return Observation("game", i, i/10, "player", (x, 0, x+40, 100),
                       "synthetic", .9, key)


def confirmed(ids, key="a", x=10, team="B", digits="4"):
    return segment([player(i, key, x) for i in ids], team, {i: digits for i in ids})


class JerseyTests(unittest.TestCase):
    def test_strict_number_and_majority(self):
        for value in ["?", "", "10 or 11", "100", "1.", "-2", "3 4"]:
            self.assertIsNone(number(value))
        self.assertEqual(number(" 00\n"), "00")
        self.assertIsNone(vote({1: "4"}))
        self.assertIsNone(vote({1: "4", 2: "8"}))
        self.assertEqual(vote({1: "4", 2: "4", 3: "8", 4: "4"}), "4")
        self.assertIsNone(vote({i: "4" if i < 8 else "8" for i in range(10)}))

    def test_mask_and_cache_coordinates(self):
        image = Image.new("RGB", (80, 80), "white")
        mask = np.zeros((100, 120), bool)
        mask[:, 40:60] = True
        row = replace(player(0, x=30), mask_rle=encode_mask(mask))
        patch_image, h = torso(image, (20, 10, 100, 90), row, (120, 100))
        self.assertEqual((patch_image.size, h), ((40, 30), 100))
        self.assertEqual(patch_image.getpixel((20, 5)), (255,)*3)
        self.assertEqual(patch_image.getpixel((0, 5)), (128,)*3)
        self.assertIsNone(torso(image, (40, 10, 120, 90), row, (120, 100)))
        with self.assertRaises(ValueError):
            check_still(image, Image.new("RGB", (120, 100)), (20, 10, 100, 90), (120, 100))

    def test_equal_template_matches_abstain(self):
        patch = np.random.default_rng(4).integers(0, 255, (30, 40), dtype=np.uint8)
        glyph = patch[6:18, 10:22]
        examples = [("4", 1, glyph), ("8", 2, glyph)]
        self.assertIsNone(match_template(Image.fromarray(patch), 100, examples)[0])

    def test_local_adapter_decodes_only_generated_tokens(self):
        torch, transformers = MagicMock(), MagicMock()
        torch.inference_mode.return_value = lambda function: function
        model = transformers.AutoModelForImageTextToText.from_pretrained.return_value.eval.return_value
        processor = transformers.AutoProcessor.from_pretrained.return_value
        processor.return_value.to.return_value = {"input_ids": np.array([[1, 2], [1, 2]])}
        model.generate.return_value = np.array([[1, 2, 3], [1, 2, 4]])
        processor.batch_decode.return_value = [" 00", "unclear"]
        with patch.dict("sys.modules", {"torch": torch, "transformers": transformers}):
            read = load_smolvlm(Path("."))
            self.assertEqual(read([Image.new("RGB", (30, 40))]*2), ["00", None])
        np.testing.assert_array_equal(processor.batch_decode.call_args.args[0], [[3], [4]])
        self.assertTrue(transformers.AutoProcessor.from_pretrained.call_args.kwargs["local_files_only"])
        self.assertTrue(transformers.AutoModelForImageTextToText.from_pretrained.call_args.kwargs[
            "local_files_only"])
        self.assertTrue(transformers.BitsAndBytesConfig.call_args.kwargs["load_in_4bit"])


class StitchTests(unittest.TestCase):
    def test_opponents_teammates_and_recovery(self):
        pieces = [confirmed(range(4)), confirmed(range(5, 9), "b", 15),
                  confirmed(range(4), "c", 80, "A"), confirmed(range(4), "d", 130, digits="13")]
        mapping, conflicts = stitch(pieces, set())
        self.assertEqual(conflicts, 0)
        self.assertEqual(mapping[0, "a"], mapping[5, "b"])
        self.assertEqual(set(mapping.values()), {"B#4", "A#4", "B#13"})

    def test_unconfirmed_unknown_and_time_or_motion_gates(self):
        self.assertIsNone(segment([player(0), player(1)], None, {0: "7", 1: "7"}))
        self.assertIsNone(segment([player(0)], "B", {0: "7", 8: "7"}))
        parts = [confirmed(range(4)), confirmed(range(5, 9), "b", 210),
                 confirmed(range(30, 34), "c", 210)]
        result, _ = stitch(parts, {"B#4"})
        self.assertEqual(len(set(result.values())), 3)
        self.assertNotIn("B#4", result.values())

    def test_competing_simultaneous_evidence_withholds_both(self):
        pieces = [confirmed(range(4)), confirmed(range(2, 6), "b")]
        self.assertEqual(stitch(pieces, set()), ({}, 2))

    def test_trim_only_after_unsupported_detection_gap(self):
        first = segment([player(i) for i in (0, 1, 2, 4)], "B", {0: "4", 2: "4"})
        second = segment([player(i, "b") for i in (4, 5, 6)], "B", {5: "4", 6: "4"})
        mapping, _ = stitch([first, second], set())
        self.assertNotIn((4, "a"), mapping)
        self.assertEqual(mapping[2, "a"], mapping[4, "b"])

    def test_jump_return_and_persistent_handoff(self):
        rows = [replace(player(i, x=x), timestamp_s=i/60)
                for i, x in enumerate([10, 10, 60, 10, 60, 60, 60, 60, 60, 60])]
        parts = list(split_track(rows))
        self.assertEqual([[r.frame_id for r in p] for p in parts], [[0, 1, 3], list(range(4, 10))])


class IdentityRunTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.run = root / "tracked"
        self.run.mkdir()
        self.out = root / "identified"
        self.templates = root / "templates"
        folder = self.templates / "B" / "00"
        folder.mkdir(parents=True)
        ref = dict(clip_id="game", image_size=[160, 100], timestamp_s=0, frame_id=0,
                   court_size=[160, 100], units="px", region=[0, 0, 160, 100])
        model = dict(reference=ref, image_to_court=np.eye(3).tolist())
        (self.run / "calibration.json").write_text(json.dumps(model))
        rng = np.random.default_rng(19)
        pixels = np.full((100, 160), 30, dtype=np.uint8)
        pixels[:, :60] = 220
        pixels[24:36, 24:36] = rng.integers(0, 240, (12, 12))
        pixels[24:36, 104:116] = rng.integers(0, 240, (12, 12))
        frame = Image.fromarray(pixels).convert("RGB")
        frame.crop((24, 24, 36, 36)).save(folder / "0.png")
        self.rows = []
        with review_file(self.run / "review.html", ref, "yolox") as append:
            for i in range(12):
                people = [player(i, "a" if i < 6 else "b"), player(i, "other", 90)]
                self.rows.extend(people)
                self.rows.append(Observation("game", i, i/10, "basketball", None, "missing"))
                append(VideoFrame(i, i/10, frame),
                       [{"box": p.bbox_xyxy, "id": p.temp_track_id} for p in people], None)
        write_tracks(self.run / "tracks.parquet", self.rows)

    def test_cached_cli_stitches_and_retains_all_measurements(self):
        main(["identify", str(self.run), "--templates", str(self.templates), "--out", str(self.out)])
        stats = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(stats["links"], 1)
        self.assertEqual(stats["identified_observations"], {"B#00": 12})
        for a, b in zip(self.rows, read_tracks(self.out / "tracks.parquet"), strict=True):
            self.assertEqual(replace(a, temp_track_id="B#00") if a.temp_track_id in ("a", "b") else a, b)
        with (self.out / "identities.csv").open() as f:
            self.assertEqual(next(csv.DictReader(f))["sampled"], "False")
        review = read_review(self.out / "review.html")
        self.assertTrue(all(f["players"][0]["id"] == "B#00" for f in review["frames"]))

    def test_hybrid_preserves_templates_and_skips_low_detail(self):
        with patch("scripts.identify_run.load_smolvlm", return_value=self.fail), \
                patch("scripts.identify_run.assess", return_value=(0., "low_detail")):
            main(["identify", str(self.run), "--templates", str(self.templates),
                  "--fallback-smolvlm", "model", "--quality-filter", "--out", str(self.out)])
        stats = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(stats["identified_observations"], {"B#00": 12})
        self.assertEqual(stats["reader"], "hybrid")

    def test_hybrid_rejects_unknown_number(self):
        with patch("scripts.identify_run.load_smolvlm", return_value=lambda batch: ["10"]*len(batch)), \
                patch("scripts.identify_run.match_template", return_value=(None, .2)):
            main(["identify", str(self.run), "--templates", str(self.templates),
                  "--fallback-smolvlm", "model", "--out", str(self.out)])
        stats = json.loads((self.out / "summary.json").read_text())
        self.assertGreater(stats["smolvlm"]["inputs"], 0)
        self.assertEqual(stats["number_reads"], 0)

    def test_activity_gate_preserves_tracks_and_skips_model_inputs(self):
        with patch("scripts.identify_run.load_smolvlm", return_value=lambda batch: self.fail("unexpected OCR")), \
                patch("scripts.identify_run.decide", return_value=(.01, False, "low_activity_score")):
            main(["identify", str(self.run), "--smolvlm", "model", "--active-filter", "filter",
                  "--out", str(self.out)])
        stats = json.loads((self.out / "summary.json").read_text())
        self.assertGreater(stats["active_filter"]["skipped_crops"], 0)
        self.assertEqual(list(read_tracks(self.out / "tracks.parquet")), self.rows)
        self.assertTrue((self.out / "active_players.jsonl").is_file())

    def test_model_batches_and_unknowns(self):
        with patch("scripts.identify_run.load_smolvlm", return_value=lambda batch: [
                "7" if np.asarray(image).mean() > 128 else None for image in batch]):
            main(["identify", str(self.run), "--smolvlm", "model", "--out", str(self.out)])
        stats = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(stats["identified_observations"], {"B#7": 12})
