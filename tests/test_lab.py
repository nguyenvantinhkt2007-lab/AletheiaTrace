import hashlib
import http.client
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from aletheiatrace.core import InputRejected
from aletheiatrace.fingerprint import build_profiles, compare
from aletheiatrace.webui import LocalServer


class LabTests(unittest.TestCase):
    def test_reference_comparison_abstains(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "a", root / "b"
            a.mkdir()
            b.mkdir()
            rng = np.random.default_rng(42)
            for j, folder in enumerate((a, b)):
                for i in range(8):
                    x = rng.integers(20, 150, (128, 128), dtype=np.uint8)
                    if j:
                        x[::4, :] += 70
                    else:
                        x[:, ::4] += 70
                    Image.fromarray(x).save(folder / f"{i}.png")
            profiles = build_profiles({"a": a, "b": b})
            x = rng.integers(20, 150, (128, 128), dtype=np.uint8)
            x[:, ::4] += 70
            target = root / "heldout.png"
            Image.fromarray(x).save(target)
            r = compare(target, profiles)
            self.assertEqual(r["verdict"], "unknown")
            self.assertEqual(len(r["reference_comparison"]), 2)
            self.assertTrue(all(-1 <= s["cosine_similarity"] <= 1
                                for s in r["reference_comparison"]))
            self.assertEqual(r["input_sha256"], hashlib.sha256(target.read_bytes()).hexdigest())
            (b / "duplicate.png").write_bytes((a / "0.png").read_bytes())
            with self.assertRaises(InputRejected):
                build_profiles({"a": a, "b": b})

    def test_loopback_ui(self):
        with LocalServer(0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                conn.request("GET", "/")
                r = conn.getresponse()
                self.assertEqual(r.status, 200)
                page = r.read()
                self.assertIn(b"AletheiaTrace", page)
                self.assertIn(server.token.encode(), page)
                conn.close()
                buffer = io.BytesIO()
                Image.new("RGB", (32, 32), "blue").save(buffer, format="PNG")
                body = buffer.getvalue()
                headers = {"Content-Type": "application/octet-stream",
                           "Origin": server.origin, "X-Local-Token": server.token}
                conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                conn.request("POST", "/inspect", body, headers)
                r = conn.getresponse()
                self.assertEqual(r.status, 200)
                self.assertEqual(json.loads(r.read())["sha256"], hashlib.sha256(body).hexdigest())
                conn.close()
                conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                conn.request("POST", "/inspect", body, {"Content-Type": "application/octet-stream"})
                r = conn.getresponse()
                self.assertEqual(r.status, 403)
                r.read()
                conn.close()
            finally:
                server.shutdown()
                thread.join(timeout=5)
