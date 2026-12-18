"""Parse bounded generation settings as unverified claims, never execute them."""
from __future__ import annotations

import json
import re

MAX_JSON_CHARS = 262144
MAX_NODES = 2000
COMFY_FIELDS = {
    "CheckpointLoaderSimple": ("ckpt_name",),
    "CheckpointLoader": ("ckpt_name",),
    "LoraLoader": ("lora_name", "strength_model", "strength_clip"),
    "LoraLoaderModelOnly": ("lora_name", "strength_model"),
    "VAELoader": ("vae_name",),
    "UNETLoader": ("unet_name", "weight_dtype"),
    "KSampler": ("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"),
    "KSamplerAdvanced": ("noise_seed", "steps", "cfg", "sampler_name", "scheduler"),
}
A1111_FIELDS = ("Steps", "Sampler", "Schedule type", "CFG scale", "Seed",
                "Size", "Model hash", "Model", "VAE", "VAE hash", "Denoising strength")
SETTINGS_PATTERN = re.compile(
    r"(?:^|,\s*)(" + "|".join(re.escape(k) for k in A1111_FIELDS)
    + r"):\s*([^,\r\n]{1,512})(?=,|$)"
)


def _value(key: str, value):
    if isinstance(value, str):
        if key in {"ckpt_name", "lora_name", "vae_name", "unet_name", "Model", "VAE"}:
            value = value.replace("\\", "/").rsplit("/", 1)[-1]
        return value[:256]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not (-1e100 <= value <= 1e100):
            return None
        if isinstance(value, int) and value.bit_length() > 128:
            return None
        return value
    return None


def generation_claims(info: dict, include_values: bool) -> dict:
    """Opt-in settings only; default output gives structure and recognized node counts."""
    out = {"trust": "unverified_embedded_claim", "values_included": include_values}
    raw = info.get("prompt")
    if isinstance(raw, str):
        summary = {"status": "unparsed", "recognized_nodes": {}}
        if len(raw) <= MAX_JSON_CHARS:
            try:
                graph = json.loads(raw)
                if isinstance(graph, dict) and len(graph) <= MAX_NODES:
                    counts = {}
                    settings = []
                    for node in graph.values():
                        if not isinstance(node, dict):
                            continue
                        kind = node.get("class_type")
                        if not isinstance(kind, str) or kind not in COMFY_FIELDS:
                            continue
                        counts[kind] = counts.get(kind, 0) + 1
                        inputs = node.get("inputs")
                        if include_values and isinstance(inputs, dict) and len(settings) < 50:
                            fields = {}
                            for key in COMFY_FIELDS[kind]:
                                value = _value(key, inputs.get(key))
                                if value is not None:
                                    fields[key] = value
                            settings.append({"node_type": kind, "settings": fields})
                    summary = {"status": "parsed", "recognized_nodes": counts}
                    if include_values:
                        summary["settings"] = settings
            except (ValueError, TypeError, RecursionError, OverflowError):
                pass
        out["comfyui_api_prompt"] = summary
    raw = info.get("parameters")
    if isinstance(raw, str):
        found = {}
        if len(raw) <= MAX_JSON_CHARS:
            lines = raw.splitlines()
            for line in reversed(lines):
                if line.lstrip().startswith("Steps:"):
                    found = {m.group(1): _value(m.group(1), m.group(2).strip())
                             for m in SETTINGS_PATTERN.finditer(line.strip())}
                    break
        out["a1111"] = {"status": "parsed" if found else "unparsed",
                        "recognized_fields": sorted(found)}
        if include_values:
            out["a1111"]["settings"] = found
    return out
