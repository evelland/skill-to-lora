"""Deterministic classification of independent model-judge output.

A model judgment is a candidate quality signal, never ground truth. Material
errors and invalid responses fail closed. Minor completeness suggestions can be
reported without being treated as hard behavioral violations; human review is
still required before any training example can be approved.
"""
from __future__ import annotations

import re

ISSUE_KINDS = frozenset({
    "incorrect_conclusion", "unsupported_claim", "missing_required_behavior",
    "inadequate_evidence", "incomplete_test_plan", "presentation_only",
})
SEVERITIES = frozenset({"material", "minor"})


def meaningful_review_note(note: object) -> bool:
    """Reject obvious placeholder signoffs; this is not proof of real review."""
    if not isinstance(note, str) or len(note.strip()) < 16:
        return False
    chars = [char.casefold() for char in note if char.isalnum()]
    # Long strings of one repeated character, short keyboard patterns and
    # repeated filler do not qualify as human review explanations.
    if len(set(chars)) < 6:
        return False
    words = re.findall(r"\w+", note.casefold())
    return not (len(words) > 1 and len(set(words)) == 1)


def grade_judge_response(result: dict) -> dict:
    """Return a stable machine decision and diagnostic disposition.

    The provider's Boolean `passes` and legacy `violations` are preserved as
    vetoes. Explicitly material findings are also vetoes. A minor finding is
    only informational when all other checks pass. Malformed/missing structured
    findings fail closed rather than looking like an empty issue list.
    """
    if not isinstance(result, dict):
        return {"passed": False, "disposition": "invalid_judge_output",
                "diagnostic_findings": [], "material_findings": 0,
                "minor_findings": 0}
    findings = result.get("diagnostic_findings")
    violations = result.get("violations")
    valid = (
        type(result.get("passes")) is bool
        and type(result.get("critical_violation")) is bool
        and isinstance(violations, list)
        and all(isinstance(v, str) and v.strip() for v in violations)
        and isinstance(findings, list)
    )
    if valid:
        for finding in findings:
            if (not isinstance(finding, dict)
                    or set(finding) != {
                        "kind", "severity", "rule_ids", "evidence", "recommendation"}
                    or finding["kind"] not in ISSUE_KINDS
                    or finding["severity"] not in SEVERITIES
                    or not isinstance(finding["rule_ids"], list)
                    or any(not isinstance(r, str) or not r.strip()
                           for r in finding["rule_ids"])
                    or any(not isinstance(finding[key], str)
                           or not finding[key].strip()
                           for key in ("evidence", "recommendation"))):
                valid = False
                break
    if not valid:
        return {"passed": False, "disposition": "invalid_judge_output",
                "diagnostic_findings": findings if isinstance(findings, list) else [],
                "material_findings": 0, "minor_findings": 0}

    material = sum(f["severity"] == "material" for f in findings)
    minor = sum(f["severity"] == "minor" for f in findings)
    passed = (result["passes"] and not result["critical_violation"]
              and not violations and material == 0)
    if result["critical_violation"] or material:
        disposition = "material_failure"
    elif not passed:
        disposition = "judge_rejected_unclassified"
    elif minor:
        disposition = "machine_pass_with_minor_notes"
    else:
        disposition = "machine_pass"
    return {
        "passed": bool(passed), "disposition": disposition,
        "diagnostic_findings": findings,
        "material_findings": material, "minor_findings": minor,
    }
