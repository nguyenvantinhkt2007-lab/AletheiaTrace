import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, PngImagePlugin
from aletheiatrace.core import inspect_image, make_report
from aletheiatrace.metadata import generation_claims


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_flat_color_collision(self):
        a = self.root / "a.png"
        b = self.root / "b.png"
        Image.new("RGB", (64, 64), "red").save(a)
        Image.new("RGB", (64, 64), "blue").save(b)
        report = make_report(a, b)
        self.assertEqual(report["items"][0]["corpus_matches"], [])

    def test_reencoded_match(self):
        a = self.root / "a.png"
        b = self.root / "b.jpg"
        im = Image.new("RGB", (256, 256), (20, 40, 100))
        d = ImageDraw.Draw(im)
        d.rectangle((30, 30, 180, 180), fill=(240, 240, 220))
        d.ellipse((80, 70, 220, 220), fill=(50, 150, 220))
        im.save(a)
        im.save(b, quality=95)
        hit = make_report(a, b)["items"][0]["corpus_matches"][0]
        self.assertFalse(hit["exact_bytes"])
        self.assertEqual(hit["kind"], "unvalidated_visual_candidate")

    def test_comfy_claims_opt_in(self):
        prompt = {"1": {"class_type": "CheckpointLoaderSimple",
                        "inputs": {"ckpt_name": "private/fake_sd15.safetensors"}},
                  "2": {"class_type": "LoraLoader",
                        "inputs": {"lora_name": "fake_lora.safetensors", "strength_model": 0.8}},
                  "3": {"class_type": "KSampler", "inputs": {"steps": 20, "seed": 123}},
                  "4": {"class_type": "PrivateNode", "inputs": {"token": "SECRET"}}}
        a = self.root / "meta.png"
        info = PngImagePlugin.PngInfo()
        info.add_text("prompt", json.dumps(prompt))
        Image.new("RGB", (64, 64), "white").save(a, pnginfo=info)
        private = inspect_image(a)["metadata"]["generation_claims"]
        self.assertNotIn("fake_sd15", json.dumps(private))
        self.assertNotIn("SECRET", json.dumps(private))
        public = inspect_image(a, True)["metadata"]["generation_claims"]
        s = public["comfyui_api_prompt"]["settings"]
        self.assertEqual(s[0]["settings"]["ckpt_name"], "fake_sd15.safetensors")
        self.assertEqual(s[1]["settings"]["strength_model"], 0.8)
        self.assertEqual(s[2]["settings"]["seed"], 123)
        self.assertNotIn("SECRET", json.dumps(public))
        self.assertEqual(public["trust"], "unverified_embedded_claim")

    def test_malformed_metadata(self):
        self.assertEqual(generation_claims({"prompt": "[" * 3000}, True)
                         ["comfyui_api_prompt"]["status"], "unparsed")
        self.assertEqual(generation_claims({"prompt": "x" * 262145}, True)
                         ["comfyui_api_prompt"]["status"], "unparsed")
        raw = "synthetic\nNegative prompt: none\nSteps: 20, Sampler: Euler, CFG scale: 7, Seed: 42, Model: fake"
        result = generation_claims({"parameters": raw}, True)
        self.assertEqual(result["a1111"]["settings"]["Model"], "fake")
        self.assertEqual(result["a1111"]["settings"]["Seed"], "42")

    def test_rejected_preserves_hash(self):
        p = self.root / "bad.png"
        p.write_bytes(b"corrupt bytes")
        result = inspect_image(p)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["sha256"], hashlib.sha256(p.read_bytes()).hexdigest())

    def test_exif_orientation(self):
        p = self.root / "rot.jpg"
        image = Image.new("RGB", (60, 30), "white")
        exif = image.getexif()
        exif[274] = 6
        image.save(p, exif=exif)
        result = inspect_image(p)
        self.assertEqual(result["dimensions"], [60, 30])
        self.assertEqual(result["display_dimensions"], [30, 60])


if __name__ == "__main__":
    unittest.main()
