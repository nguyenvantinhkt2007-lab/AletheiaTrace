# Architecture

Local input -> bounded byte snapshot -> SHA-256 -> format/dimension validation -> image decode -> allowlisted metadata + descriptive FFT/residual features + dHash -> optional local authorized-corpus retrieval -> structured JSON + escaped HTML.

## Evidence levels

1. Observed: exact bytes, hash, format, dimensions, parser results.
2. Unverified claims: embedded generation metadata, purported model and settings.
3. Descriptive/retrieval: FFT, residual, dHash; no model label.
4. Future validated analysis: signed provenance and calibrated attribution. Disabled unless implemented and validated.

The tool deliberately abstains rather than guess a checkpoint. Model adapters should declare weight hash, software/version, class scope, calibration corpus, OOD tests, thresholds and explicit abstention. C2PA needs a real validator with trust policy; absence of credentials is not proof of manipulation. Never execute embedded ComfyUI workflows.

The report schema in this early MVP is documented by its fields in core.py and tests; a formal versioned JSON Schema, signed audit log and isolation are future work.
