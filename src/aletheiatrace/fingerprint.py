"""Experimental native-patch spectral reference comparison; no identity verdict."""
from __future__ import annotations

import hashlib
import io
import json
import re
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .core import FORMATS, MAX_PIXELS, InputRejected, candidates, read_snapshot

FEATURE_VERSION = "residual-spectrum-v1"
DIM = 256
PATCH = 128
MIN_SAMPLES = 8
MAX_GROUPS = 12
LABEL = re.compile(r"[A-Za-z0-9._-]{1,48}")


def open_rgb(path: Path) -> tuple[Image.Image, str]:
    data, digest = read_snapshot(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data), formats=sorted(FORMATS)) as im:
            if im.width * im.height > MAX_PIXELS or getattr(im, "n_frames", 1) != 1:
                raise InputRejected("unsupported dimensions or animation")
            im.verify()
        with Image.open(io.BytesIO(data), formats=sorted(FORMATS)) as im:
            im.load()
            return ImageOps.exif_transpose(im).convert("RGB"), digest


def vector(image: Image.Image) -> np.ndarray:
    """Use native-scale patches, remove radial mean; content/compression can still confound."""
    gray = image.convert("L")
    w, h = gray.size
    if min(w, h) < PATCH:
        raise InputRejected("fingerprint requires both dimensions >= 128")
    spectra = []
    window = np.outer(np.hanning(PATCH), np.hanning(PATCH))
    positions = {(round((w-PATCH)*x/2), round((h-PATCH)*y/2))
                 for x in range(3) for y in range(3)}
    for left, top in sorted(positions):
        crop = gray.crop((left, top, left+PATCH, top+PATCH))
        pixels = np.asarray(crop, dtype=np.float64) / 255
        smooth = np.asarray(crop.filter(ImageFilter.GaussianBlur(1.0)),
                            dtype=np.float64) / 255
        residual = pixels - smooth
        if residual.std() < 0.003:
            continue
        transformed = np.fft.fftshift(np.fft.fft2(residual * window))
        power = abs(transformed) ** 2
        spectra.append(np.log1p(power / max(float(power.mean()), 1e-12)))
    if not spectra:
        raise InputRejected("insufficient residual texture")
    spec = np.mean(spectra, axis=0)
    yy, xx = np.ogrid[-64:64, -64:64]
    radius = np.sqrt(xx*xx + yy*yy).astype(int)
    for r in np.unique(radius):
        mask = radius == r
        spec[mask] -= spec[mask].mean()
    v = spec.reshape(16, 8, 16, 8).mean(axis=(1, 3)).ravel()
    norm = float(np.linalg.norm(v))
    if norm < 1e-8 or not np.isfinite(norm):
        raise InputRejected("non-informative residual spectrum")
    return v / norm


def build_profiles(groups: dict[str, Path]) -> dict:
    if not 2 <= len(groups) <= MAX_GROUPS:
        raise InputRejected("provide 2 to 12 independently labeled reference groups")
    profiles, seen = [], set()
    for label, root in sorted(groups.items()):
        if not LABEL.fullmatch(label) or not root.is_dir():
            raise InputRejected("invalid group label or directory")
        features, hashes = [], []
        for path in candidates(root):
            try:
                image, digest = open_rgb(path)
                feat = vector(image)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError,
                    Image.DecompressionBombWarning):
                continue
            if digest in seen:
                raise InputRejected("duplicate bytes in reference set")
            seen.add(digest)
            hashes.append(digest)
            features.append(feat)
        if len(features) < MIN_SAMPLES:
            raise InputRejected("each group requires at least 8 informative unique images")
        center = np.mean(features, axis=0)
        norm = float(np.linalg.norm(center))
        if norm < 1e-8:
            raise InputRejected("reference centroid is non-informative")
        center /= norm
        profiles.append({"label": label, "n": len(features),
                         "manifest_sha256": hashlib.sha256(
                             "\n".join(sorted(hashes)).encode()).hexdigest(),
                         "centroid": center.tolist()})
    return {"feature_version": FEATURE_VERSION,
            "status": "experimental_unvalidated", "labels": "operator_supplied",
            "profiles": profiles}


def compare(path: Path, profiles: dict) -> dict:
    if not isinstance(profiles, dict) or profiles.get("feature_version") != FEATURE_VERSION:
        raise InputRejected("unsupported fingerprint profile version")
    groups = profiles.get("profiles")
    if not isinstance(groups, list) or not 2 <= len(groups) <= MAX_GROUPS:
        raise InputRejected("invalid profile count")
    im, digest = open_rgb(path)
    v = vector(im)
    scores, labels = [], set()
    for group in groups:
        if not isinstance(group, dict):
            raise InputRejected("invalid profile")
        label = group.get("label")
        n = group.get("n")
        if (not isinstance(label, str) or not LABEL.fullmatch(label) or label in labels
                or type(n) is not int or not MIN_SAMPLES <= n <= 200):
            raise InputRejected("invalid reference label or sample count")
        labels.add(label)
        center = np.asarray(group.get("centroid"), dtype=np.float64)
        norm = np.linalg.norm(center)
        if center.shape != (DIM,) or not np.isfinite(center).all() or not 0.99 <= norm <= 1.01:
            raise InputRejected("invalid centroid")
        score = float(np.clip(np.dot(v, center) / norm, -1, 1))
        scores.append({"label": label, "cosine_similarity": score, "reference_count": n})
    return {"input_sha256": digest, "status": "experimental_unvalidated",
            "feature_version": FEATURE_VERSION, "verdict": "unknown",
            "reference_comparison": sorted(scores, key=lambda s: -s["cosine_similarity"]),
            "limitations": ["Reference labels are not independently verified.",
                            "Similarity is not a probability or model attribution.",
                            "Content, resize, compression, upscaling and unseen models may confound.",
                            "No calibrated decision threshold; independent evaluation required."]}


def load_profiles(path: Path) -> dict:
    data, _ = read_snapshot(path)
    if len(data) > 1024 * 1024:
        raise InputRejected("profile exceeds one MiB")
    return json.loads(data)
