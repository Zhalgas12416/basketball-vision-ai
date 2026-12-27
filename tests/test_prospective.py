"""Synthetic fixtures only. No weights or private records required."""

import json
import unittest
from unittest.mock import Mock

from evaluation import prospective as p


def source(n):
    return {
        "game_id": f"league-{n}",
        "recording_id": f"camera-{n}",
        "sha256": f"{n:064x}",
        "origin": f"local:camera-{n}",
        "fixture": f"2026-12-0{n}|a|b",
    }


def ball(state="visible"):
    return (
        {"state": state, "u": 50, "v": 50}
        if state in ("visible", "partial")
        else {"state": state}
    )


class ProspectiveTests(unittest.TestCase):
    def test_cross_encoding_and_duplicates(self):
        for key in source(1):
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.independent([source(1)], [dict(source(2), **{key: source(1)[key]})])
        with self.assertRaises(ValueError):
            p.independent([source(1)], [source(2), source(2)])
        with self.assertRaises(ValueError):
            p.independent([], [source(2)])

    def test_blind_provenance(self):
        good = {
            "method": "manual",
            "blind": True,
            "model_assisted": False,
            "annotator": "human01",
        }
        p.blind(good)
        for change in [
            {"method": "predicted"},
            {"blind": False},
            {"model_assisted": True},
            {"annotator": "unknown"},
        ]:
            with self.assertRaises(ValueError):
                p.blind(good | change)

    def test_labels_required(self):
        for label in [
            None,
            {},
            {"state": "visible"},
            {"state": "skip"},
            {"state": "absent", "u": 11, "v": 20},
            {"state": "partial", "u": 1920, "v": 0},
        ]:
            with self.assertRaises(ValueError):
                p.validate_ball(label)

    def test_lock(self):
        self.assertEqual(p.P["extra_role_cut"], 0.24172594571122372)
        self.assertEqual(p.B["ebard_cut"], 0.5149248838424683)
        with self.assertRaises(ValueError):
            p.lock(dict(p.PROTOCOL, player=dict(p.P, baseline_combined=0.55)))

    def test_union_context_and_order(self):
        base = [0, 0, 10, 10, 0.6]
        half = [0, 0, 5, 10, 0.99]
        low = [15, 0, 25, 10, 0.61]
        high = [16, 0, 26, 10, 0.88]
        last = [30, 0, 40, 10, 0.7]
        callback = Mock(return_value=[0, 0.24, 0.24172594571122372])
        a, b = p.player_policy(
            [base],
            [0.6],
            [
                (half, 0.15),
                (low, 0.15),
                (high, 0.15),
                (last, 0.15),
                ([60, 0, 70, 10, 0.99], 0.149),
            ],
            callback,
        )
        callback.assert_called_once_with([base, high, last])
        self.assertEqual(a, [base])
        self.assertEqual(b, [base, last])

    def test_refs_ambiguity_and_one_to_one(self):
        truth = [
            {"role": k, "box": [x, 0, x + 8, 10], "inbound": False, "boundary": False}
            for x, k in enumerate(["player", "referee", "ambiguous"], start=0)
        ]
        boxes = [t["box"] + [0.9] for t in truth] + [truth[0]["box"] + [0.7]]
        counts, hit = p.people(truth, boxes)
        self.assertEqual(
            (
                counts["tp"],
                counts["official_fp"],
                counts["ambiguous_refs"],
                counts["predictions"],
                len(hit),
            ),
            (1, 1, 1, 4, 1),
        )

    def test_only_on_abstain(self):
        fallback = Mock(return_value=[1, 2, 0.5149248838424683])
        native = [9, 9, 0.42]
        self.assertEqual(p.route(native, fallback), (native, native))
        fallback.assert_not_called()
        self.assertEqual(p.route([9, 9, 0.419], fallback)[1], fallback.return_value)
        fallback.assert_called_once()
        self.assertEqual(p.route(None, lambda: [9, 9, 0.514])[1], None)

    def test_states(self):
        pred = [67, 50, 0.9]
        for state in ("visible", "partial"):
            c = p.balls(ball(state), pred)
            self.assertEqual((c["fp"], c["fn"], c["hit32"], c["hit16"]), (1, 1, 1, 0))
        for state in ("occluded", "unresolved"):
            c = p.balls(ball(state), pred)
            self.assertEqual((c["fp"], c["absent"], c["fn"]), (0, 0, 0))
        self.assertEqual(p.balls(ball("absent"), pred)["absent_fp"], 1)
        self.assertEqual(p.balls(ball(), None)["fn"], 1)

    def test_cli_empty(self):
        with self.assertRaises(ValueError):
            p.main(["preflight", "configs/prospective.empty.json"])

    def test_native_and_ebard_coordinates(self):
        import numpy as np

        from evaluation.prospective_capture import top

        net = Mock()
        image = np.zeros((1080, 1920, 3), np.uint8)
        result = np.zeros((1, 8400, 15), np.float32)
        result[0, 0, :6] = [40, 50, 20, 20, 0.8, 1]
        net.forward.return_value = result
        np.testing.assert_allclose(top(net, image, False), [40, 50, 0.8])
        self.assertEqual(net.forward.call_count, 6)
        net.reset_mock()
        y = np.zeros((1, 8, 10164), np.float32)
        y[0, :5, 0] = [352, 352, 12, 12, 0.75]
        net.forward.return_value = y
        np.testing.assert_allclose(top(net, image, True), [960, 540, 0.75])
        self.assertEqual(net.forward.call_count, 9)

    def test_label_alignment(self):
        g = {"game_id": "g", "sha256": "x", "selection_sha256": "y"}
        frame = {"frame": 5, "source_pts": 789, "players": True}
        sample = {"time_base": [1, 60], "frames": [frame]}
        data = dict(
            **g,
            method="manual",
            blind=True,
            model_assisted=False,
            annotator="human",
            width=1920,
            height=1080,
            time_base=[1, 60],
        )
        for row in [
            {"frame": 5, "source_pts": 789},
            {"frame": 5, "source_pts": 123, "truth": []},
        ]:
            with self.assertRaises(ValueError):
                p.validate_labels(
                    g, sample, dict(**data, labels=[dict(**row, **ball())])
                )

    def test_cli_synthetic_roundtrip(self):
        import contextlib
        import io
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from evaluation import prospective_capture as capture
        from evaluation.team_cache import digest

        def fake_video(path):
            for i in range(120):
                yield i, 10 * i, [1, 600], None

        def fake_collection(files, paths, games):
            output = []
            for g in games:
                records = []
                for r in g["frames"]:
                    d = {
                        "frame": r["frame"],
                        "source_pts": r["source_pts"],
                        "native": [50, 50, 0.8],
                    }
                    if r["players"]:
                        d.update(base=[], rescue=[[0, 0, 10, 20, 0.9]])
                    records.append(d)
                output.append({"sha256": g["sha256"], "frames": records})
            return output, {}

        Path("runs").mkdir(exist_ok=True)
        with (
            TemporaryDirectory(dir="runs") as temp,
            patch.object(p, "registry"),
            patch.object(p, "video", fake_video),
            patch.object(capture, "resources", return_value=({}, {})),
            patch.object(capture, "collect", fake_collection),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(temp)
            path = root / "manifest.json"
            cfg = p.read(Path("configs/prospective.empty.json"))
            for n in range(1, 4):
                file = root / f"input{n}"
                file.write_bytes(bytes([n]))
                cfg["games"].append(
                    {
                        "game_id": str(n),
                        "video": file.name,
                        "sha256": digest(file),
                        "player_frames": 40,
                        "ball_frames": 110,
                    }
                )
            p.write(path, cfg)
            p.main(["sample", str(path)])
            cfg["selection_sha256"] = digest(root / "selection.json")
            frames = p.read(root / "selection.json")["games"]
            for g, s in zip(cfg["games"], frames, strict=True):
                labels = []
                for i, r in enumerate(s["frames"]):
                    label = dict(
                        frame=r["frame"],
                        source_pts=r["source_pts"],
                        **ball(
                            "absent" if i < 35 else "partial" if i < 45 else "visible"
                        ),
                    )
                    if r["players"]:
                        label.update(
                            exhaustive=True,
                            truth=[
                                {
                                    "role": "player",
                                    "box": [20 * j, 0, 20 * j + 10, 20],
                                    "inbound": False,
                                    "boundary": False,
                                }
                                for j in range(9)
                            ],
                        )
                    labels.append(label)
                f = root / (g["game_id"] + ".json")
                p.write(
                    f,
                    {
                        "game_id": g["game_id"],
                        "sha256": g["sha256"],
                        "time_base": s["time_base"],
                        "selection_sha256": cfg["selection_sha256"],
                        "height": 1080,
                        "width": 1920,
                        "annotator": "synthetic-test",
                        "blind": True,
                        "method": "manual",
                        "model_assisted": False,
                        "labels": labels,
                    },
                )
                g.update(labels=f.name, labels_sha256=digest(f))
            path.write_text(json.dumps(cfg))
            for action in ("preflight", "collect", "score", "score"):
                import main

                main.main(
                    [
                        "evaluate",
                        "--diagnostic",
                        "prospective",
                        "--config",
                        str(path),
                        "--stage",
                        action,
                    ]
                )
            cache = root / ("cache-" + digest(path))
            data = p.read(cache / "result.json")
            self.assertEqual(data["pooled"]["rescue"]["tp"], 120)
            self.assertEqual(data["pooled"]["fallback"]["fallback_calls"], 0)
            self.assertEqual(data["pooled"]["native"]["absent_fp"], 105)
            (cache / "outputs.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "Digest"):
                p.main(["score", str(path)])
            f.write_text("{}")
            with self.assertRaisesRegex(ValueError, "Digest"):
                p.main(["preflight", str(path)])

    def test_cpu_collection_skips_fallback_model(self):
        from unittest.mock import patch

        from evaluation import prospective_capture as c

        files = {
            "player": "P",
            "native": "N",
            "ebard": "E",
            "policy": "r",
            "tables": "t",
        }
        frames = [{"frame": 0, "source_pts": 50, "players": True}]
        game = {"frames": frames, "sha256": "hash", "time_base": [1, 50]}
        with (
            patch.object(
                c, "read", side_effect=[{"role_model": {}}, {}, {"thresholds": [0.01]}]
            ),
            patch.object(c, "video", return_value=[(0, 50, [1, 50], Mock())]),
            patch.object(c, "digest", return_value="hash"),
            patch.object(c, "players", return_value=([], [])),
            patch.object(c, "top", return_value=[1, 2, 0.42]),
            patch.object(c.cv2.dnn, "readNetFromONNX") as load,
        ):
            rows, times = c.collect(files, ["video"], [game])
            self.assertEqual([x.args[0] for x in load.call_args_list], ["P", "N"])
            self.assertNotIn("extra", rows[0]["frames"][0])
            self.assertEqual(times["ebard"]["frames"], 0)

    def test_history_canonicalization(self):
        with self.assertRaises(ValueError):
            p.independent([source(1)], [dict(source(2), fixture="2026-12-01|B|A")])

    def test_cutoff_inclusive_and_nonfinite(self):
        for x in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                p.validate_ball({"state": "visible", "u": x, "v": 20})
        self.assertEqual(p.balls(ball(), [66, 50, 0.9])["hit16"], 1)
        self.assertEqual(p.balls(ball(), [66, 50, 0.9])["hit8"], 0)

    def test_decode_synthetic_time_base(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import av

        with TemporaryDirectory() as d:
            path = Path(d) / "tiny.mkv"
            with av.open(str(path), mode="w") as writer:
                stream = writer.add_stream("ffv1", rate=25)
                stream.codec_context.width, stream.codec_context.height = 1920, 1080
                stream.codec_context.pix_fmt = "yuv420p"
                for i in range(3):
                    frame = av.VideoFrame(1920, 1080, "yuv420p")
                    for plane in frame.planes:
                        plane.update(bytes(plane.buffer_size))
                    frame.pts = i
                    writer.mux(stream.encode(frame))
                writer.mux(stream.encode())
            rows = [(i, t, tb) for i, t, tb, _ in p.video(path)]
            self.assertEqual([i for i, t, tb in rows], [0, 1, 2])
            self.assertAlmostEqual(rows[2][1] * rows[2][2][0] / rows[2][2][1], 0.08)

    def test_missing_role_or_duplicate(self):
        with self.assertRaises(ValueError):
            p.validate_roles(None)
        row = {"box": [0, 0, 10, 20], "role": "referee"}
        with self.assertRaises(ValueError):
            p.validate_roles([row, row])

    def test_ebard_only_below_native_cut(self):
        self.assertEqual(
            p.route([0, 0, 0.419], lambda: [0, 0, 0.5149248838424682]), (None, None)
        )

    def test_five_point_gates_are_inclusive(self):
        before = {"tp": 80, "positives": 200, "absent": 100, "absent_fp": 10}
        after = {"tp": 90, "precision": 0.8, "absent_fp": 15}
        self.assertTrue(p.ball_gate(before, after))
        self.assertFalse(p.ball_gate(before, after | {"absent_fp": 16}))
        self.assertFalse(p.ball_gate(before, after | {"tp": 89}))
