import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, PngImagePlugin
from aletheiatrace.core import make_report, inspect_image
from aletheiatrace.cli import main


class TestTriage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.image = self.root / "sample.png"
        info = PngImagePlugin.PngInfo()
        info.add_text("workflow", "<script>bad()</script>")
        info.add_text("prompt", "synthetic fixture")
        Image.new("RGB", (64, 64), (44, 80, 120)).save(self.image, pnginfo=info)

    def tearDown(self):
        self.tmp.cleanup()

    def test_hash_and_abstention(self):
        before = self.image.read_bytes()
        r = inspect_image(self.image)
        self.assertEqual(r["sha256"], hashlib.sha256(before).hexdigest())
        self.assertEqual(r["dimensions"], [64, 64])
        self.assertTrue(r["metadata"]["comfyui_hint"])
        self.assertNotIn("value", r["metadata"]["fields"]["workflow"])
        self.assertEqual(r["model_attribution"]["status"], "not-run")
        self.assertEqual(r["c2pa"]["status"], "unsupported")
        self.assertEqual(before, self.image.read_bytes())

    def test_local_match(self):
        corpus = self.root / "corpus"
        corpus.mkdir()
        (corpus / "copy.png").write_bytes(self.image.read_bytes())
        report = make_report(self.image, corpus)
        m = report["items"][0]["corpus_matches"][0]
        self.assertTrue(m["exact_bytes"])
        self.assertEqual(m["dhash_distance"], 0)
        self.assertTrue(report["review_required"])

    def test_cli_safe_html(self):
        out = self.root / "out"
        self.assertEqual(main([str(self.image), "--out", str(out),
                               "--include-metadata"]), 0)
        rendered = (out / "report.html").read_text()
        self.assertIn("&lt;script&gt;", rendered)
        self.assertNotIn("<script>", rendered)
        payload = (out / "report.json").read_text()
        self.assertNotIn(str(self.root), payload)
        self.assertEqual(json.loads(payload)["items"][0]["status"], "ok")
        self.assertEqual(main([str(self.image), "--out", str(out)]), 2)

    def test_invalid_input(self):
        bad = self.root / "bad.png"
        bad.write_bytes(b"not an image")
        report = make_report(bad)
        self.assertEqual(report["items"][0]["status"], "rejected")

    def test_multiframe_rejected(self):
        path = self.root / "animated.webp"
        first = Image.new("RGB", (16, 16), "white")
        second = Image.new("RGB", (16, 16), "black")
        first.save(path, save_all=True, append_images=[second], duration=100)
        self.assertEqual(make_report(path)["items"][0]["status"], "rejected")


if __name__ == "__main__":
    unittest.main()
