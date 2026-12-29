import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation import local_demo as demo


class LocalDemo(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)/"c2an"
        self.panel = self.root.parent/"c2v/runs/c2v/review"
        self.panel.mkdir(parents=True)
        clips = {}
        cases = []
        for i in range(1, 13):
            name = f"shot-{i:03}.mp4"
            data = str(i).encode()
            (self.panel/name).write_bytes(data)
            clips[name] = dict(width=1920, height=1080, frames=120, sha256=demo.digest(data))
            cases.append(dict(clip=name, clip_first=0, clip_last=119, evidence_first=60))
        panel = json.dumps(dict(cases=cases, fps=30), sort_keys=True, separators=(",", ":")).encode()
        (self.panel/"panel.json").write_bytes(panel)
        receipt = json.dumps(dict(clips=clips, panel_sha256=demo.digest(panel))).encode()
        (self.panel/"receipt.json").write_bytes(receipt)
        self.pin = demo.digest(receipt)
        c = {"old_positive:visible:N": 460, "old_positive:partial:N": 29,
             "verified_background:absent:N": 20, "old_positive:visible:TP": 184,
             "old_positive:visible:FP": 40, "old_positive:partial:FP": 3}
        arm = dict(counts={"0.35": c})
        reports = {}
        for k, doc in [("aj", dict(control=arm, treatment=arm)),
                       ("al", dict(masked=arm, complete=arm)), ("am", arm)]:
            trial = self.root.parent/f"c2{k}/runs/c2{k}/trial"
            trial.mkdir(parents=True)
            raw = json.dumps(doc).encode()
            (trial/"report.json").write_bytes(raw)
            reports[k] = demo.digest(raw)
        pins = patch.multiple(demo, REPORTS=reports, RECEIPT=self.pin)
        pins.start()
        self.addCleanup(pins.stop)

    def test_links_and_metrics(self):
        path = demo.build(self.root)
        page = path.read_text(encoding="utf8")
        self.assertEqual(page.count('<a href='), 12)
        for link in page.split('<a href="')[1:]:
            self.assertTrue((path.parent/link.split('"')[0]).is_file())
        self.assertIn("184/227 <small>81.06%", page)
        self.assertIn("Human review only", page)
        self.assertNotIn("https:", page)
        self.assertEqual(page, demo.build(self.root).read_text(encoding="utf8"))

    def test_missing_clip_invalidates_old_page(self):
        path = demo.build(self.root)
        (self.panel/"shot-012.mp4").unlink()
        with self.assertRaises(ValueError):
            demo.build(self.root)
        self.assertFalse(path.exists())

    def test_tamper(self):
        for f in ("panel.json", "receipt.json", "shot-001.mp4"):
            path = self.panel/f
            raw = path.read_bytes()
            path.write_bytes(raw.replace(b"60", b"61") if f=="panel.json" else b"bad")
            with self.assertRaises(ValueError):
                demo.build(self.root)
            path.write_bytes(raw)

    def test_changed_report(self):
        (self.root.parent/"c2al/runs/c2al/trial/report.json").write_text("{}")
        with self.assertRaises(ValueError):
            demo.build(self.root)
