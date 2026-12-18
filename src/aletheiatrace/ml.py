"""Optional offline Diffusers experiments with explicitly supplied trusted local weights."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .core import InputRejected
from .fingerprint import open_rgb


def require_local_model(path: Path, config: str) -> Path:
    path = path.resolve()
    if not path.is_dir() or not (path / config).is_file():
        raise InputRejected("provide a trusted local Diffusers-format model directory")
    return path


def manifest_sha256(root: Path) -> str:
    """Hash local model files; no paths or model contents are returned."""
    digest = hashlib.sha256()
    files = []
    for file in root.rglob("*"):
        if file.is_file() and file.suffix in {".safetensors", ".json", ".txt", ".model"}:
            files.append(file)
            if len(files) > 4096:
                raise InputRejected("model manifest exceeds file count limit")
    if not any(p.suffix == ".safetensors" for p in files):
        raise InputRejected("safetensors weights required")
    for file in sorted(files):
        digest.update(file.relative_to(root).as_posix().encode() + b"\0")
        part = hashlib.sha256()
        with file.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                part.update(chunk)
        digest.update(part.digest())
    return digest.hexdigest()


def _device(torch, requested: str):
    if requested not in {"cpu", "cuda"} or (requested == "cuda" and not torch.cuda.is_available()):
        raise InputRejected("requested device unavailable")
    return torch.device(requested)


def _tensor(torch, image: Image.Image, size: int, device):
    if size < 64 or size > 512 or size % 32:
        raise InputRejected("size must be 64..512 and divisible by 32")
    # Fixed square resize for comparability; distortion is explicitly reported.
    resized = image.resize((size, size), Image.Resampling.LANCZOS)
    x = np.asarray(resized, dtype=np.float32) / 127.5 - 1
    return torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)


def _metrics(torch, target, prediction):
    if prediction.shape != target.shape or not torch.isfinite(prediction).all():
        raise InputRejected("invalid reconstruction")
    a, b = (target.float()+1)/2, (prediction.float().clamp(-1, 1)+1)/2
    mse = float((a-b).square().mean().item())
    return {"mse_0_1": mse, "mae_0_1": float((a-b).abs().mean().item()),
            "psnr_db": None if mse == 0 else -10 * math.log10(mse)}


def vae_compare(path: Path, models: dict[str, Path], size: int = 256,
                device: str = "cpu") -> dict:
    import torch
    import diffusers
    from diffusers import AutoencoderKL

    if not 1 <= len(models) <= 8:
        raise InputRejected("provide 1 to 8 local VAE candidates")
    d = _device(torch, device)
    im, digest = open_rgb(path)
    x = _tensor(torch, im, size, d)
    results = []
    for label, directory in sorted(models.items()):
        root = require_local_model(directory, "config.json")
        model_hash = manifest_sha256(root)
        vae = AutoencoderKL.from_pretrained(str(root), local_files_only=True,
                                            use_safetensors=True, torch_dtype=torch.float32)
        vae.to(d).eval()
        with torch.inference_mode():
            z = vae.encode(x).latent_dist.mode()
            rec = vae.decode(z).sample
            measures = _metrics(torch, x, rec)
        results.append({"label": label, "model_manifest_sha256": model_hash,
                        "latent_shape": list(z.shape), **measures})
        del vae, z, rec
        if d.type == "cuda":
            torch.cuda.empty_cache()
    return {"status": "experimental_unvalidated", "verdict": "unknown",
            "input_sha256": digest, "device": str(d), "diffusers": diffusers.__version__,
            "torch": str(torch.__version__), "resize": [size, size],
            "method": "deterministic posterior-mode VAE reconstruction",
            "candidates": sorted(results, key=lambda r: r["mse_0_1"]),
            "limitations": ["Lower reconstruction error does not prove source VAE or model.",
                            "Shared VAEs and image postprocessing confound the comparison.",
                            "Square resizing changes the input; compare under the same protocol."]}


def invert_sd(path: Path, model: Path, prompt: str = "", steps: int = 20,
              size: int = 512, device: str = "cpu") -> dict:
    """Approximate conditional DDIM inversion and round trip for SD 1.x-style pipelines."""
    import torch
    import diffusers
    from diffusers import StableDiffusionPipeline, DDIMScheduler, DDIMInverseScheduler

    if not 2 <= steps <= 50 or len(prompt) > 2048:
        raise InputRejected("steps must be 2..50; prompt <= 2048 characters")
    root = require_local_model(model, "model_index.json")
    model_hash = manifest_sha256(root)
    d = _device(torch, device)
    dtype = torch.float16 if d.type == "cuda" else torch.float32
    im, digest = open_rgb(path)
    x = _tensor(torch, im, size, d)
    pipe = StableDiffusionPipeline.from_pretrained(
        str(root), local_files_only=True, use_safetensors=True, torch_dtype=dtype
    ).to(d)
    pipe.vae.to(dtype=torch.float32).eval()
    pipe.unet.eval()
    pipe.text_encoder.eval()
    if (pipe.unet.config.in_channels != 4
            or getattr(pipe.unet.config, "time_cond_proj_dim", None) is not None
            or getattr(pipe.vae.config, "shift_factor", None) not in (None, 0)
            or getattr(pipe.vae.config, "latents_mean", None) is not None
            or getattr(pipe.vae.config, "latents_std", None) is not None):
        raise InputRejected("only standard SD-style epsilon/v-prediction pipelines supported")
    forward = DDIMScheduler.from_config(pipe.scheduler.config, clip_sample=False,
                                         timestep_spacing="leading")
    inverse = DDIMInverseScheduler.from_config(forward.config)
    forward.set_timesteps(steps, device=d)
    inverse.set_timesteps(steps, device=d)
    scale = float(pipe.vae.config.scaling_factor)
    with torch.inference_mode():
        latent = (pipe.vae.encode(x).latent_dist.mode() * scale).to(dtype=dtype)
        emb, _ = pipe.encode_prompt(prompt, d, 1, False)
        for t in inverse.timesteps:
            pred = pipe.unet(inverse.scale_model_input(latent, t), t,
                             encoder_hidden_states=emb).sample
            latent = inverse.step(pred, t, latent).prev_sample
        if not torch.isfinite(latent).all():
            raise InputRejected("non-finite inverted latent")
        inverted = latent.float().cpu().contiguous().numpy()
        latent_digest = hashlib.sha256(inverted.astype("<f4").tobytes()).hexdigest()
        for t in forward.timesteps:
            pred = pipe.unet(forward.scale_model_input(latent, t), t,
                             encoder_hidden_states=emb).sample
            latent = forward.step(pred, t, latent, eta=0).prev_sample
        rec = pipe.vae.decode(latent.float() / scale).sample
        measures = _metrics(torch, x, rec)
    return {"status": "experimental_unvalidated", "verdict": "unknown",
            "input_sha256": digest, "model_manifest_sha256": model_hash,
            "method": "conditional DDIM inversion and deterministic round trip, guidance=1",
            "device": str(d), "diffusers": diffusers.__version__, "torch": str(torch.__version__),
            "steps": steps, "resize": [size, size],
            "supplied_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "inverted_latent_sha256": latent_digest, "latent_shape": list(inverted.shape),
            "roundtrip": measures,
            "limitations": ["Not recovery of the original seed, prompt or workflow.",
                            "The chosen candidate model and supplied prompt determine the inversion.",
                            "No attribution verdict; SDXL and FLUX pipelines are not supported."]}
