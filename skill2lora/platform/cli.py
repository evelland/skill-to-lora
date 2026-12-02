"""CLI preview; existing `python -m skill2lora` commands remain unchanged."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .contracts import SpecError, SpecRequest, describe, preview


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Skill-to-LoRA platform preview (no GPU/API calls)")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "preview"):
        sub = commands.add_parser(name)
        source = sub.add_mutually_exclusive_group(required=True)
        source.add_argument("file", nargs="?", help="Path to a SKILL.md file")
        source.add_argument("--harness", help="Describe the intended agent harness")
        sub.add_argument("--method", choices=("auto", "prompt", "lora", "weightspace"), default="auto")
    serve = commands.add_parser("serve", help="Start localhost-only preview API + website")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    if args.command == "serve":
        from .api import serve as start
        start(port=args.port)
        return 0
    try:
        if args.harness is not None:
            spec = SpecRequest(args.harness, kind="harness", method=args.method)
        else:
            spec = SpecRequest(Path(args.file).read_text(encoding="utf-8"), method=args.method)
        output = describe(spec) if args.command == "inspect" else preview(spec)
    except (SpecError, OSError, UnicodeError) as error:
        parser.error(str(error))
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
