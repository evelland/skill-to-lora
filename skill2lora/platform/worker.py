"""Execute local teacher distillation in a separate Python process.

Kept out of the HTTP server process because native MPS crashes are not
catchable by Python exception handlers. Inputs refer to temporary files
created by the localhost job manager, not user-supplied HTTP paths.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print("Expected one internal request file", file=sys.stderr)
        return 2
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    from skill2lora.core import distill
    distill(
        request["prompts"], request["skill_file"], request["model"],
        request["output"], request["device"], request["max_new_tokens"]
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
