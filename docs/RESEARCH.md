# Research preview

This release adds three executable methods, not validated attribution classifiers.

- Residual-spectrum reference comparison: native 128px patches, high-pass residual, windowed FFT, radial mean subtraction, pooled normalized 256-dimensional vector, labeled reference centroids and cosine comparison. This is our exploratory baseline, not an implementation or reproduction of a named published fingerprint paper. Split by original source and independently verify labels; reject exact duplicates; also manually eliminate near-duplicates and content leakage. Compare on held-out data, unseen models, compression and resize variants. No origin verdict is issued.
- VAE: local AutoencoderKL in float32, deterministic posterior mode, direct decode, common fixed square input and pixel-space MAE/MSE/PSNR. Shared VAEs and content may dominate the results. See https://huggingface.co/docs/diffusers/api/models/autoencoderkl.
- Inversion: standard StableDiffusionPipeline with local safetensors, supplied prompt (empty by default), DDIMInverseScheduler and DDIMScheduler, guidance 1, inverse and forward steps, numerical round-trip metrics. This is approximate DDIM inversion, not optimized null-text inversion or original seed recovery. See https://huggingface.co/docs/diffusers/api/schedulers/ddim_inverse. SDXL/FLUX inversion and prompt search are not implemented.

Both ML experiments report model manifest and input hashes, preprocessing size, library versions and device. Only manually selected, trusted local model directories are supported. They do not download weights, run workflows, or identify people. Hash manifests describe selected file types and are not signed custody records. The optional dependency set needs platform-specific verification; real pretrained weights and GPU workloads are not included in CI.

The UI is a single-user loopback server. It has no remote binding, network retrieval, account matching or persistent evidence store. Do not expose it through port-forwarding or a reverse proxy. Use an isolated patched host for untrusted images.

All scores require independent validation and expert interpretation. Never infer the maker of an image or criminal liability from them.
