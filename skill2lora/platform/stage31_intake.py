"""Read-only Stage 3.1 batch intake checks; never relabels teacher output."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


class IntakeError(ValueError):
    """Invalid source dataset or inconsistent provenance."""


def load_jsonl(path: Path, limit: int = 10_000) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        if len(rows) >= limit:
            raise IntakeError(f"More than {limit} records")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise IntakeError(f"Invalid JSON on line {line_number}") from error
        if not isinstance(row, dict):
            raise IntakeError(f"Line {line_number} must be an object")
        rows.append(row)
    if not rows:
        raise IntakeError("Input contains no records")
    return rows


def audit(checked: Path, plan: Path | None = None) -> dict:
    rows = load_jsonl(checked)
    plan_data = None
    plan_hash = None
    rule_ids = set()
    if plan is not None:
        plan_bytes = plan.read_bytes()
        plan_hash = hashlib.sha256(plan_bytes).hexdigest()
        try:
            plan_data = json.loads(plan_bytes)
        except json.JSONDecodeError as exc:
            raise IntakeError("Invalid plan JSON") from exc
        if not isinstance(plan_data, dict) or not isinstance(plan_data.get("rules"), list):
            raise IntakeError("Plan must include a rules array")
        rule_ids = {r.get("id") for r in plan_data["rules"] if isinstance(r, dict)}
        rule_ids.discard(None)
    seen = set()
    buckets = Counter()
    outcomes = Counter()
    pairs = Counter()
    groups = {}
    issues = []
    for index, row in enumerate(rows, 1):
        rid = row.get("id")
        if not isinstance(rid, str) or not rid.strip():
            raise IntakeError(f"Row {index}: missing string id")
        if rid in seen:
            raise IntakeError(f"Duplicate row id: {rid}")
        seen.add(rid)
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise IntakeError(f"Row {rid}: empty prompt")
        if not isinstance(row.get("response"), str) or not row["response"].strip():
            raise IntakeError(f"Row {rid}: empty response")
        if plan_hash is not None and row.get("plan_sha256") != plan_hash:
            raise IntakeError(f"Row {rid}: plan SHA-256 mismatch")
        if plan_data is not None and row.get("skill_sha256") != plan_data.get("skill_sha256"):
            raise IntakeError(f"Row {rid}: skill SHA-256 mismatch")
        refs = row.get("rule_ids", [])
        if not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs):
            raise IntakeError(f"Row {rid}: malformed rule_ids")
        if plan_data is not None and not set(refs).issubset(rule_ids):
            raise IntakeError(f"Row {rid}: unknown plan rule_ids")
        verifier = row.get("verifier")
        if verifier is not None and (not isinstance(verifier, dict)
                                     or not isinstance(verifier.get("passed"), bool)):
            raise IntakeError(f"Row {rid}: verifier.passed must be boolean")
        human = row.get("human_review")
        if human is not None and (not isinstance(human, dict)
                                  or not isinstance(human.get("approved"), bool)):
            raise IntakeError(f"Row {rid}: invalid human_review")
        if human and human.get("approved") and (not verifier or not verifier.get("passed")
                  or (isinstance(row.get("quality_screen"), dict)
                      and row["quality_screen"].get("passed") is False)):
            raise IntakeError(f"Row {rid}: cannot approve unverified/failed candidate")
        tag = row.get("pair_tag") or ""
        if tag and not isinstance(tag, str):
            raise IntakeError(f"Row {rid}: invalid pair_tag")
        if tag:
            pairs[tag] += 1
        group = row.get("origin_group")
        if group is not None and not isinstance(group, str):
            raise IntakeError(f"Row {rid}: origin_group must be a string")
        if tag and group:
            groups.setdefault(tag, set()).add(group)
        buckets[str(row.get("bucket", "unspecified"))] += 1
        state = ("human_approved" if human and human.get("approved") else
                 "machine_checked" if verifier and verifier.get("passed") else
                 "failed_or_unverified")
        outcomes[state] += 1
    for tag, n in pairs.items():
        if n != 2:
            issues.append(f"Pair tag {tag!r} has {n} rows (expected two in a complete batch)")
    return {
        "source_file": checked.name,
        "source_sha256": hashlib.sha256(checked.read_bytes()).hexdigest(),
        "plan_sha256": plan_hash,
        "count": len(rows),
        "buckets": dict(sorted(buckets.items())),
        "statuses": dict(sorted(outcomes.items())),
        "counterfactual_pairs": len(pairs),
        "origin_groups_per_pair": {tag: len(groups.get(tag, ())) for tag in sorted(pairs)},
        "warnings": issues,
        "note": "A passed machine verifier is not human approval or independent task ground truth.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect Stage 3.1 output provenance")
    parser.add_argument("--checked", required=True, type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(audit(args.checked, args.plan), indent=2, sort_keys=True))
    except (OSError, IntakeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
