# Security and responsible use

Do not submit confidential evidence, personal images or credentials to GitHub issues. Report vulnerabilities privately to the repository maintainer, using a synthetic reproducer. No disclosure deadline or response SLA is promised.

## Threat model

Untrusted image bytes, oversized/decompression-heavy files, forged metadata, output disclosure, malicious HTML payloads, misleading attribution, and unauthorized corpus use.

The baseline limits file sizes and image dimensions, rejects multi-frame formats and symlink inputs, does not follow URLs or execute embedded content, redacts file paths in default reports and escapes HTML. A file decoder is still a complex attack surface: operate on copies within an isolated, patched, least-privilege environment, with CPU, memory, disk, and execution time limits. No sandbox or formal penetration test is claimed. Directory ownership and concurrent filesystem modification remain deployment concerns. Do not process active or adversarial evidence on a production host.

Raw metadata may disclose private prompts, paths, tokens, or identifiers; keep it disabled unless authorized. Store reports in access-controlled storage. Hashing is not a signed chain of custody; record acquisition, authority, operator, transfers and preservation separately.

No biometric identification, tracking, scraping people, suspect ranking, or automated coercive decisions. Human review is mandatory.
