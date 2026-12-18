# Architecture

Local input -> bounded byte snapshot -> SHA-256 -> format/dimension validation -> image decode -> allowlisted metadata + descriptive FFT/residual features + dHash -> optional local authorized-corpus retrieval -> structured JSON + escaped HTML.

## Evidence levels

1. Observed: exact bytes, hash, format, dimensions, parser results.
2. Unverified claims: embedded generation metadata, purported model and settings.
3. Descriptive/retrieval: FFT, residual, dHash; no model label.
4. Future validated analysis: signed provenance and calibrated attribution. Disabled unless implemented and validated.

Version 0.1.1 additionally parses a bounded allowlist of ComfyUI API-prompt nodes and A1111 setting names. Raw settings are opt-in and remain unverified. EXIF display orientation is used for descriptive features; original dimensions and byte hash remain preserved. Flat-color dHash collisions are suppressed for non-exact matches using uncalibrated contrast and mean RGB thresholds.

The experimental lab is separate from baseline triage. Its spectral, VAE and DDIM comparisons output unknown verdicts and explicit limitations. The local browser server binds only to 127.0.0.1 and accepts bounded same-origin uploads with a per-process token. It is not a multi-user or remote service.

The tool deliberately abstains rather than guess a checkpoint. Model adapters should declare weight hash, software/version, class scope, calibration corpus, OOD tests, thresholds and explicit abstention. C2PA needs a real validator with trust policy; absence of credentials is not proof of manipulation. Never execute embedded ComfyUI workflows.

The report schema in this early MVP is documented by its fields in core.py and tests; a formal versioned JSON Schema, signed audit log and isolation are future work.
