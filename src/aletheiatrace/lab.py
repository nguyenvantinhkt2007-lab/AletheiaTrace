"""Experimental lab CLI; baseline remains independent of torch and diffusers."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import InputRejected
from .fingerprint import LABEL, build_profiles, compare, load_profiles


def groups(values: list[str]) -> dict[str, Path]:
    out = {}
    for value in values:
        label, sep, path = value.partition("=")
        if not sep or not path or not LABEL.fullmatch(label) or label in out:
            raise InputRejected("use unique LABEL=LOCAL_PATH values")
        out[label] = Path(path)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Experimental local image-origin research")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("profiles")
    p.add_argument("--group", action="append", required=True)
    p = commands.add_parser("compare")
    p.add_argument("image", type=Path)
    p.add_argument("--profiles", required=True, type=Path)
    p = commands.add_parser("vae")
    p.add_argument("image", type=Path)
    p.add_argument("--model", action="append", required=True)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p = commands.add_parser("invert")
    p.add_argument("image", type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--prompt", default="")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    for p in commands.choices.values():
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        print("Output must be new.", file=sys.stderr)
        return 2
    try:
        if args.command == "profiles":
            result = build_profiles(groups(args.group))
        elif args.command == "compare":
            result = compare(args.image, load_profiles(args.profiles))
        elif args.command == "vae":
            from .ml import vae_compare
            result = vae_compare(args.image, groups(args.model), args.size, args.device)
        else:
            from .ml import invert_sd
            result = invert_sd(args.image, args.model, args.prompt, args.steps,
                               args.size, args.device)
        encoded = json.dumps(result, indent=2, allow_nan=False)
        with args.out.open("x", encoding="utf-8") as handle:
            handle.write(encoded + "\n")
    except ImportError:
        print("Optional ML dependencies unavailable; install the ml extra.", file=sys.stderr)
        return 2
    except (InputRejected, OSError, ValueError, TypeError, RuntimeError, RecursionError) as exc:
        print("Experiment failed: " + type(exc).__name__, file=sys.stderr)
        return 2
    print("Experimental result written. Human review required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
