"""Import real Stage 3/3.1 source from a local checkout or archive.

This tool copies a narrow, auditable source allowlist. It does not run any
code from the source, invoke the teacher, or import generated run artifacts.
Default mode is a dry run; existing files are never silently overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 2_000_000
ALLOWED_EXTRA_MODULES = {"skillprep.py", "runbook.py", "data22.py", "train22.py", "generalization.py"}


def allowed_path(value: str) -> str | None:
    """Recognize only source, tests, scripts and explicitly approved skill fixtures."""
    if value.startswith("/") or value.startswith("\\"):
        return None
    path = PurePosixPath(value)
    if ".." in path.parts or not path.parts:
        return None
    parts = path.parts
    for index, part in enumerate(parts):
        if part not in {"skill2lora", "scripts", "tests", "skills"}:
            continue
        rel = parts[index:]
        if len(rel) == 2 and rel[0] == "skill2lora":
            name = rel[1]
            if name.startswith("stage") and name.endswith(".py"):
                return "/".join(rel)
            if name in ALLOWED_EXTRA_MODULES:
                return "/".join(rel)
        if len(rel) == 2 and rel[0] == "scripts":
            name = rel[1]
            if name.startswith("stage") and name.endswith(".sh"):
                return "/".join(rel)
        if len(rel) == 2 and rel[0] == "tests":
            name = rel[1]
            if name.startswith("test_stage") and name.endswith(".py"):
                return "/".join(rel)
        if rel in {("skills", "patch-review", "SKILL.md"),
                   ("skills", "release-runbook", "SKILL.md"),
                   ("skills", "release-runbook", "SHORT.md")}:
            return "/".join(rel)
    return None


def candidate_files(source: Path) -> dict[str, bytes]:
    """Read an archive or project tree without extracting arbitrary paths."""
    files: dict[str, bytes] = {}
    if source.is_dir():
        items = ((p.relative_to(source).as_posix(), p) for p in source.rglob("*")
                 if p.is_file() and not p.is_symlink() and
                 not set(p.relative_to(source).parts).intersection({".venv", "venv", "runs", ".git", "__pycache__"}))
        for original, path in items:
            rel = allowed_path(original)
            if rel is None:
                continue
            if path.stat().st_size > MAX_FILE_BYTES:
                raise ValueError(f"Refusing oversize file: {rel}")
            raw = path.read_bytes()
            if rel in files and files[rel] != raw:
                raise ValueError(f"Two distinct source files resolve to {rel}")
            files[rel] = raw
    elif source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            for item in archive.infolist():
                if item.is_dir():
                    continue
                # Refuse symbolic links in archives.
                if (item.external_attr >> 16) & 0o170000 == 0o120000:
                    continue
                rel = allowed_path(item.filename)
                if rel is None:
                    continue
                if item.file_size > MAX_FILE_BYTES:
                    raise ValueError(f"Refusing oversize archive entry: {rel}")
                raw = archive.read(item)
                if rel in files and files[rel] != raw:
                    raise ValueError(f"Two distinct archive entries resolve to {rel}")
                files[rel] = raw
    else:
        raise ValueError("Source must be a local checkout directory or .zip archive")
    return files


def plan(source: Path, destination: Path = ROOT) -> list[dict]:
    rows = []
    for rel, raw in sorted(candidate_files(source).items()):
        target = destination / rel
        same = target.is_file() and target.read_bytes() == raw
        rows.append({
            "path": rel,
            "action": "same" if same else "replace" if target.exists() else "add",
            "sha256": hashlib.sha256(raw).hexdigest()[:12],
            "size": len(raw),
        })
    return rows


def import_files(source: Path, destination: Path = ROOT, *, replace: bool = False) -> list[dict]:
    incoming = candidate_files(source)
    rows = plan(source, destination)
    if not incoming:
        raise ValueError("No Stage 3/3.1 source files found in this location")
    collisions = [r["path"] for r in rows if r["action"] == "replace"]
    if collisions and not replace:
        raise ValueError(
            "Refusing to overwrite different files: " + ", ".join(collisions)
            + ". Compare both versions and rerun with --replace only if intentional."
        )
    for row in rows:
        if row["action"] == "same":
            continue
        target = destination / row["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(incoming[row["path"]])
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Trusted local project root or a Stage 3.1 zip file")
    parser.add_argument("--apply", action="store_true", help="Copy inspected files into this checkout")
    parser.add_argument("--replace", action="store_true", help="Explicitly allow differing existing files")
    args = parser.parse_args(argv)
    if args.replace and not args.apply:
        parser.error("--replace must be used with --apply")
    try:
        records = (import_files(args.source, ROOT, replace=args.replace)
                   if args.apply else plan(args.source, ROOT))
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        print(f"Stage 3.1 import: {exc}", file=sys.stderr)
        return 2
    if not records:
        print("No recognized Stage 3/3.1 source files found.", file=sys.stderr)
        return 2
    for record in records:
        print(f"{record['action']:<8} {record['path']:<46} {record['sha256']}")
    print(f"{len(records)} files {'copied/checked' if args.apply else 'inspected (dry run)'}")
    if not any(r["path"] == "skill2lora/stage31.py" for r in records):
        print("WARNING: stage31.py is missing; this is only a partial archive.",
              file=sys.stderr)
    if not args.apply:
        print("No files changed. Rerun with --apply after reviewing the list.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
