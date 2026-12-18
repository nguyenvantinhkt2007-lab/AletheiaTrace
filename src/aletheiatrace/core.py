"""Bounded local-file image triage. No attribution classifier is enabled."""
from __future__ import annotations

import hashlib
import io
import os
import stat
import struct
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps, PngImagePlugin

from . import __version__
from .metadata import generation_claims

MAX_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_FILES = 200
MAX_META_CHARS = 8192
MIN_CONTRAST = 0.035
MAX_MEAN_COLOR_DELTA = 24.0
MAX_DHASH_DISTANCE = 6
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
FORMATS = {"PNG", "JPEG", "WEBP"}
META_KEYS = ("prompt", "workflow", "parameters", "Software", "Comment",
             "Description", "UserComment")
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
PngImagePlugin.MAX_TEXT_CHUNK = 256 * 1024
PngImagePlugin.MAX_TEXT_MEMORY = 1024 * 1024


class InputRejected(ValueError):
    """An input exceeded the supported local-file policy."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_snapshot(path: Path) -> tuple[bytes, str]:
    """Read once; hash the same bytes later decoded. Never write the source."""
    if not stat.S_ISREG(path.lstat().st_mode):
        raise InputRejected("not a regular file")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_BYTES:
            raise InputRejected("not a supported regular file or too large")
        digest = hashlib.sha256()
        data = bytearray()
        while chunk := handle.read(65536):
            data.extend(chunk)
            if len(data) > MAX_BYTES:
                raise InputRejected("file size limit exceeded")
            digest.update(chunk)
        after = os.fstat(handle.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise InputRejected("file changed during reading")
    return bytes(data), digest.hexdigest()


def metadata_inventory(image: Image.Image, include_values: bool) -> dict:
    """Allowlist generation metadata; never parse commands or run workflows."""
    entries = {}
    values = dict(image.info)
    exif = image.getexif()
    for tag, label in ((270, "Description"), (305, "Software"), (37510, "UserComment")):
        if tag in exif and label not in values:
            values[label] = exif[tag]
    for key in META_KEYS:
        if key not in values:
            continue
        value = values[key]
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        if not isinstance(value, str):
            continue
        encoded = value.encode("utf-8", errors="replace")
        item = {"sha256": hashlib.sha256(encoded).hexdigest(),
                "characters": len(value), "trust": "unverified_embedded_claim"}
        if include_values:
            item["value"] = value[:MAX_META_CHARS]
            item["truncated"] = len(value) > MAX_META_CHARS
        entries[key] = item
    return {"fields": entries,
            "comfyui_hint": "workflow" in entries and "prompt" in entries,
            "a1111_hint": "parameters" in entries,
            "raw_values_included": include_values,
            "generation_claims": generation_claims(values, include_values)}


def dhash(image: Image.Image) -> str:
    array = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = array[:, 1:] > array[:, :-1]
    value = 0
    for bit in bits.ravel():
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def describe(image: Image.Image) -> dict:
    gray = image.convert("L").resize((256, 256), Image.Resampling.LANCZOS)
    x = np.asarray(gray, dtype=np.float64) / 255.0
    smooth = np.asarray(gray.filter(ImageFilter.GaussianBlur(1.0)),
                        dtype=np.float64) / 255.0
    power = np.abs(np.fft.fftshift(np.fft.fft2(x - x.mean()))) ** 2
    y, z = np.ogrid[-128:128, -128:128]
    high = (y * y + z * z) >= 64 * 64
    total = float(power.sum())
    rgb = np.asarray(image.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float64)
    return {"sample_size": [256, 256],
            "luminance_std": float(x.std()),
            "mean_rgb": [round(float(v), 4) for v in rgb.mean(axis=(0, 1))],
            "high_frequency_energy_ratio": float(power[high].sum() / total)
            if total > 0 else 0.0,
            "residual_std": float((x - smooth).std()),
            "interpretation": "descriptive_only_not_a_classifier"}


def inspect_image(path: Path, include_metadata: bool = False) -> dict:
    data, digest = read_snapshot(path)
    observed = {"sha256": digest, "size_bytes": len(data)}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=list(sorted(FORMATS))) as first:
                width, height = first.size
                fmt = first.format
                if (fmt not in FORMATS or width * height > MAX_PIXELS
                        or getattr(first, "n_frames", 1) != 1):
                    raise InputRejected("unsupported format, dimensions or animation")
                first.verify()
            with Image.open(io.BytesIO(data), formats=list(sorted(FORMATS))) as image:
                image.load()
                meta = metadata_inventory(image, include_metadata)
                visual = ImageOps.exif_transpose(image)
                result = {"status": "ok", **observed,
                          "format": fmt, "dimensions": [width, height],
                          "display_dimensions": list(visual.size),
                          "metadata": meta, "dhash": dhash(visual),
                          "features": describe(visual),
                          "model_attribution": {"status": "not-run",
                              "reason": "No calibrated attribution adapter enabled."},
                          "c2pa": {"status": "unsupported",
                              "reason": "No signature validator enabled."}}
    except (OSError, ValueError, SyntaxError, OverflowError, TypeError,
            IndexError, struct.error, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        return {"status": "rejected", **observed,
                "error_type": type(exc).__name__}
    return result


def comparison_hint(item: dict, ref: dict) -> dict | None:
    """Conservative retrieval heuristic, not a calibrated similarity model."""
    distance = hamming(item["dhash"], ref["dhash"])
    exact = item["sha256"] == ref["sha256"]
    a, b = item["features"], ref["features"]
    color_delta = max(abs(x - y) for x, y in zip(a["mean_rgb"], b["mean_rgb"]))
    informative = min(a["luminance_std"], b["luminance_std"]) >= MIN_CONTRAST
    if not exact and not (informative and distance <= MAX_DHASH_DISTANCE
                          and color_delta <= MAX_MEAN_COLOR_DELTA):
        return None
    return {"reference_sha256": ref["sha256"], "exact_bytes": exact,
            "dhash_distance": distance, "mean_color_max_delta": color_delta,
            "kind": "exact_bytes" if exact else "unvalidated_visual_candidate"}


def candidates(root: Path) -> list[Path]:
    if root.is_symlink():
        raise InputRejected("symbolic link inputs are not supported")
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise InputRejected("input is not an existing file or directory")
    paths = []
    for p in root.iterdir():
        if p.suffix.lower() in EXTENSIONS and not p.is_symlink() and p.is_file():
            paths.append(p)
            if len(paths) > MAX_FILES:
                raise InputRejected("directory contains more than 200 candidate files")
    return sorted(paths, key=lambda p: p.name)


def examine_batch(root: Path, include_metadata: bool = False) -> list[dict]:
    results = []
    for i, path in enumerate(candidates(root), start=1):
        try:
            item = inspect_image(path, include_metadata)
        except (OSError, ValueError, SyntaxError, OverflowError,
                Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            # Do not reproduce parser error text: it may contain sensitive paths.
            item = {"status": "rejected", "error_type": type(exc).__name__}
        item["item_index"] = i
        results.append(item)
    return results


def make_report(root: Path, corpus: Path | None = None,
                include_metadata: bool = False) -> dict:
    items = examine_batch(root, include_metadata)
    refs = examine_batch(corpus) if corpus is not None else []
    for item in items:
        if item["status"] != "ok":
            continue
        matches = []
        for ref in refs:
            if ref["status"] != "ok":
                continue
            match = comparison_hint(item, ref)
            if match is not None:
                matches.append(match)
        item["corpus_matches"] = sorted(matches, key=lambda m: (
            not m["exact_bytes"], m["dhash_distance"], m["reference_sha256"]))
    return {"schema_version": "1.1", "software_version": __version__,
            "created_utc": utc_now(), "items": items,
            "reference_count": sum(ref["status"] == "ok" for ref in refs),
            "reference_rejected_count": sum(ref["status"] != "ok" for ref in refs),
            "configuration": {"max_bytes": MAX_BYTES, "max_pixels": MAX_PIXELS,
                              "max_files_per_input": MAX_FILES,
                              "dhash_retrieval_threshold": MAX_DHASH_DISTANCE,
                              "minimum_luminance_std": MIN_CONTRAST,
                              "max_mean_rgb_channel_delta": MAX_MEAN_COLOR_DELTA,
                              "include_metadata": include_metadata},
            "review_required": True,
            "limitations": ["Metadata is editable and unverified.",
                            "Descriptive statistics cannot identify an AI generator.",
                            "Visual retrieval thresholds are heuristic and uncalibrated.",
                            "A dHash match is not proof of source or identity.",
                            "No signature validation or calibrated classifier.",
                            "No automated legal or investigative decision."]}
