# AletheiaTrace

**Offline-first AI image provenance and forensic triage / Pháp chứng nguồn gốc ảnh AI.**

Early MVP (0.1.1), for research and authorized examination of image files. Not a validated law-enforcement decision system. No personal identification, face matching, network scraping, or automated accusations.

## Tính năng

- SHA-256, file format and dimensions, bounded image decoding.
- Metadata inventory and bounded extraction of selected ComfyUI API-prompt and A1111 settings; model/LoRA names are unverified claims, never executed.
- Descriptive spectral and residual statistics; no unsupported AI/model verdict.
- Exact and perceptual duplicate comparison against an explicitly supplied, authorized local corpus; low-contrast and color-collision safeguards (heuristic, not calibrated).
- Batch processing; JSON and escaped HTML reports; no outbound network requests.
- Explicit abstention: model attribution `not-run`, C2PA verification `unsupported` until validated adapters exist.

## Quick start / Cách sử dụng

Requires Python 3.11+.

```bash
python -m venv .venv
# Activate your environment, then:
python -m pip install .
aletheiatrace ./authorized-images --out ./report-001
aletheiatrace sample.png --corpus ./authorized-reference --out ./report-002
```

Output directory must be new. A directory input scans immediate regular image files only (PNG, JPEG, WebP), at most 200. Each report contains UTC, software version, file hashes, descriptive measurements, matching hints, and limitations. Input originals are not rewritten. Metadata values are omitted by default; use `--include-metadata` only on an authorized offline system where disclosure is appropriate. This flag can expose private prompts, file paths or secrets from embedded metadata; keep such reports restricted.

```bash
python -m unittest discover -s tests -v
```

## Synthetic demo / Chạy thử

```bash
python examples/demo.py --out demo-output
```

The demo creates geometric images only, including a mock ComfyUI prompt and a JPEG derivative. It generates JSON/HTML reports and checks expected exact/approximate retrieval and abstention. In GitHub Actions, each successful CI run publishes synthetic demo reports as an artifact (no real evidence or personal images). See [Actions](../../actions).

## Giới hạn quan trọng / Limitations

No claim of SD1.5, SDXL, FLUX, checkpoint, LoRA, seed or author identity without independently validated evidence. Metadata is mutable; a matching hash is not an attribution to a person. A perceptual distance is an uncalibrated retrieval hint, not an identity proof or probability. This is not a complete chain-of-custody system, signed evidence store, certified parser sandbox or C2PA validator. Never use a report alone for detention, arrest, sanctions or other adverse decisions. Restrict evidence access and obtain qualified human review.

See [architecture](docs/ARCHITECTURE.md), [validation protocol](docs/VALIDATION.md), [security](SECURITY.md), and [roadmap](docs/ROADMAP.md).

## Project status

This source is a newly reconstructed implementation based on the research specification, not a byte-for-byte recovery of a previously reported ZIP. The CI workflow tests the present implementation; test status must be checked on GitHub Actions, not assumed from earlier reports.

MIT license. Dependencies have their own licenses.
