"""Deterministic geometric demo; never uses external or personal images."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, PngImagePlugin
from aletheiatrace.cli import main


def demo(out: Path):
    out.mkdir(exist_ok=False)
    inputs = out / "inputs"
    corpus = out / "corpus"
    inputs.mkdir()
    corpus.mkdir()
    im = Image.new("RGB", (256, 256), (20, 40, 100))
    draw = ImageDraw.Draw(im)
    draw.rectangle((30, 30, 180, 180), fill=(240, 240, 220))
    draw.ellipse((80, 70, 220, 220), fill=(50, 150, 220))
    meta = PngImagePlugin.PngInfo()
    meta.add_text("workflow", "{}")
    meta.add_text("prompt", json.dumps({
        "1": {"class_type": "CheckpointLoaderSimple",
              "inputs": {"ckpt_name": "SYNTHETIC_NOT_A_REAL_MODEL.safetensors"}},
        "2": {"class_type": "KSampler",
              "inputs": {"seed": 42, "steps": 20, "cfg": 7.0, "sampler_name": "euler"}}
    }))
    p = inputs / "01-original.png"
    im.save(p, pnginfo=meta)
    (corpus / "exact.png").write_bytes(p.read_bytes())
    im.save(inputs / "02-reencoded.jpg", quality=95)
    Image.new("RGB", (256, 256), "red").save(inputs / "03-unrelated.png")
    rc = main([str(inputs), "--corpus", str(corpus), "--out", str(out / "report"),
               "--include-metadata"])
    if rc != 0:
        raise RuntimeError(f"demo returned {rc}")
    report = json.loads((out / "report" / "report.json").read_text())
    first, second, third = report["items"]
    assert first["corpus_matches"][0]["exact_bytes"]
    assert second["corpus_matches"][0]["kind"] == "unvalidated_visual_candidate"
    assert not third["corpus_matches"]
    assert all(item["model_attribution"]["status"] == "not-run" for item in report["items"])
    print("Synthetic demo passed: exact, reencoded candidate, unrelated rejection, abstention.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    demo(parser.parse_args().out)
