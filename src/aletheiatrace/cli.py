"""Local CLI with non-overwriting report output."""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

from .core import InputRejected, make_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline image provenance triage")
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", required=True, type=Path,
                        help="New directory for JSON and HTML")
    parser.add_argument("--corpus", type=Path,
                        help="Explicitly authorized local comparison corpus")
    parser.add_argument("--include-metadata", action="store_true",
                        help="Include potentially sensitive raw metadata (local only)")
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        print("Output directory must not exist.", file=sys.stderr)
        return 2
    try:
        report = make_report(args.input, args.corpus, args.include_metadata)
        if not report["items"]:
            print("No supported input files.", file=sys.stderr)
            return 2
        serialized = json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False)
        args.out.mkdir(parents=False, exist_ok=False, mode=0o700)
        with (args.out / "report.json").open("x", encoding="utf-8") as f:
            f.write(serialized + "\n")
        with (args.out / "report.html").open("x", encoding="utf-8") as f:
            f.write('<!doctype html><html lang="en"><meta charset="utf-8">'
                    '<meta name="viewport" content="width=device-width,initial-scale=1">'
                    '<title>AletheiaTrace report</title><h1>AletheiaTrace report</h1>'
                    '<p>Preliminary triage. Human review required.</p><pre>'
                    + html.escape(serialized) + '</pre></html>')
    except (OSError, InputRejected) as exc:
        print(f"Operation failed: {type(exc).__name__}", file=sys.stderr)
        return 2
    rejected = sum(item["status"] != "ok" for item in report["items"])
    print(f"Report written: {len(report['items'])} item(s); {rejected} rejected.")
    return 1 if rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())
