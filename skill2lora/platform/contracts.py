"""Versioned, no-dependency contract for the website, API and terminal preview.

This module does not compile skills, call a model or execute harness commands.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re

CONTRACT_VERSION = "0.1"
MAX_SOURCE_CHARS = 80_000
INPUT_KINDS = ("skill", "harness")
METHODS = ("auto", "prompt", "lora", "weightspace")


class SpecError(ValueError):
    """A skill or harness request does not meet the preview contract."""


@dataclass(frozen=True)
class SpecRequest:
    source: str
    kind: str = "skill"
    method: str = "auto"

    def __post_init__(self) -> None:
        if self.kind not in INPUT_KINDS:
            raise SpecError("kind must be 'skill' or 'harness'")
        if self.method not in METHODS:
            raise SpecError("unknown specialization method")
        if not isinstance(self.source, str) or not self.source.strip():
            raise SpecError("source must be nonempty text")
        if len(self.source) > MAX_SOURCE_CHARS:
            raise SpecError("source exceeds 80,000 characters")


def _title(source: str, kind: str) -> str:
    if source.startswith("---\n"):
        section = source.split("\n---\n", 1)
        if len(section) == 2:
            for line in section[0].splitlines():
                match = re.fullmatch(r"name:\s*['\"]?([^'\"]+)['\"]?\s*", line.strip())
                if match:
                    return match.group(1)[:120].strip()
    for line in source.splitlines():
        if line.startswith("# "):
            return line[2:].strip()[:120]
    return "Untitled skill" if kind == "skill" else "Untitled harness"


def describe(spec: SpecRequest) -> dict:
    """Produce metadata only; user-provided source text is never echoed."""
    return {
        "schema_version": CONTRACT_VERSION,
        "source_kind": spec.kind,
        "name": _title(spec.source, spec.kind),
        "source_sha256": hashlib.sha256(spec.source.encode("utf-8")).hexdigest(),
        "source_chars": len(spec.source),
        "requested_method": spec.method,
        "status": "inspected_only",
        "verified": False,
        "warning": "No teacher analysis, approved data, trained adapter or agent has been created.",
    }


def preview(spec: SpecRequest) -> dict:
    result = describe(spec)
    result["status"] = "preview_only"
    result["steps"] = [
        {"id": "specify", "component": "specification", "state": "requires_review"},
        {"id": "generate", "component": "compiler", "state": "not_started"},
        {"id": "verify", "component": "compiler", "state": "not_started"},
        {"id": "benchmark_baseline", "component": "evaluation", "state": "not_started"},
        {"id": "adapt", "component": "finetuning_or_weightspace", "state": "not_started"},
        {"id": "evaluate", "component": "evaluation", "state": "not_started"},
        {"id": "deliver", "component": "delivery", "state": "not_started"},
    ]
    result["approval_gates"] = ["requirements", "training_labels", "evaluation", "release"]
    return result
