"""Optional integration smoke tests with tiny local random weights, never pretrained downloads."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

HAS_ML = all(importlib.util.find_spec(m) is not None for m in ("torch", "diffusers", "transformers"))


@unittest.skipUnless(HAS_ML, "optional ML dependencies not installed")
class MLTests(unittest.TestCase):
    def make_vae(self):
        from diffusers import AutoencoderKL
        return AutoencoderKL(
            in_channels=3, out_channels=3, latent_channels=4,
            block_out_channels=(16, 32), layers_per_block=1, norm_num_groups=8,
            down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
            up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
            sample_size=32)

    def test_tiny_local_vae(self):
        import torch
        from aletheiatrace.ml import vae_compare

        torch.set_num_threads(1)
        torch.manual_seed(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_vae().save_pretrained(root / "vae", safe_serialization=True)
            path = root / "test.png"
            Image.new("RGB", (64, 64), "gray").save(path)
            result = vae_compare(path, {"random_fixture": root / "vae"}, size=64)
            self.assertEqual(result["verdict"], "unknown")
            self.assertGreaterEqual(result["candidates"][0]["mse_0_1"], 0)
            self.assertEqual(len(result["candidates"][0]["model_manifest_sha256"]), 64)

    def test_tiny_local_ddim_roundtrip(self):
        import torch
        from diffusers import DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
        from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer
        from aletheiatrace.ml import invert_sd

        torch.set_num_threads(1)
        torch.manual_seed(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vocab = root / "vocab.json"
            merges = root / "merges.txt"
            vocab.write_text(json.dumps({"<|startoftext|>": 0, "<|endoftext|>": 1,
                                         "a</w>": 2}), encoding="utf-8")
            merges.write_text("#version: 0.2\n", encoding="utf-8")
            tokenizer = CLIPTokenizer(str(vocab), str(merges), model_max_length=16)
            encoder = CLIPTextModel(CLIPTextConfig(
                vocab_size=3, hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=16,
                bos_token_id=0, eos_token_id=1, pad_token_id=1))
            unet = UNet2DConditionModel(
                sample_size=32, in_channels=4, out_channels=4, layers_per_block=1,
                block_out_channels=(16, 32),
                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                cross_attention_dim=16, attention_head_dim=4, norm_num_groups=8)
            scheduler = DDIMScheduler(num_train_timesteps=20, clip_sample=False,
                                      steps_offset=1, prediction_type="epsilon")
            pipe = StableDiffusionPipeline(
                vae=self.make_vae(), text_encoder=encoder, tokenizer=tokenizer,
                unet=unet, scheduler=scheduler, safety_checker=None,
                feature_extractor=None, requires_safety_checker=False)
            pipe.save_pretrained(root / "pipeline", safe_serialization=True)
            path = root / "image.png"
            Image.new("RGB", (64, 64), "gray").save(path)
            result = invert_sd(path, root / "pipeline", steps=2, size=64)
            self.assertEqual(result["verdict"], "unknown")
            self.assertGreaterEqual(result["roundtrip"]["mse_0_1"], 0)
            self.assertEqual(len(result["inverted_latent_sha256"]), 64)
