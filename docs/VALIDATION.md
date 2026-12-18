# Validation protocol

Use only synthetic fixtures or licensed/authorized files. Keep evidence and datasets outside Git. Partition by original source and generation family so near-duplicates never cross train/test boundaries.

For future attribution: test known families and out-of-distribution generators separately. Use matched content across models, held-out checkpoints and LoRAs, and original/JPEG/WebP/recompressed/cropped/resized/upscaled variants. Report sample counts, confusion matrices, per-class false positives, AUROC/AUPRC where appropriate, uncertainty intervals, calibration and coverage under abstention. Compare against a simple baseline. Never transfer a published benchmark directly to a new corpus.

For each result record version, weight hash, corpus hash, preprocessing configuration, random seeds, hardware and license. Require independent review before operational use. No validated model accuracy is claimed for v0.1.1.

Current tests use synthetic images, verify hashing, metadata default redaction, duplicate retrieval, HTML escaping, invalid input rejection and animation rejection. Regression tests also cover low-information dHash collisions, a JPEG derivative, bounded/opt-in metadata parsing, rejected-file hashing, and EXIF orientation. The demo exercises a deterministic geometric corpus; these checks are functionality tests, not forensic accuracy benchmarks.
