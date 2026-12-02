"""Offline Stage 3.1 pilot triage and controlled before/after comparisons.

Never calls a model, changes source rows, judges semantic correctness, or
declares teacher-generated labels to be training ground truth.

Usage:
    python -m skill2lora.quality_report review.jsonl
    python -m skill2lora.quality_report new.jsonl --baseline old.jsonl
    python -m skill2lora.quality_report review.jsonl --json-out report.json --md-out report.md
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from .quality import meaningful_review_note


def _prompt_hash(row: dict) -> str:
    prompt = row.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Every review row must have a nonempty prompt")
    # Exact prompt equality is necessary to compare the same task faithfully.
    return hashlib.sha256(prompt.encode("utf8")).hexdigest()


def load_rows(path: str | Path) -> list[dict]:
    """Read an exported JSONL snapshot without modifying it."""
    file = Path(path)
    rows = []
    seen_ids = set()
    seen_prompts = set()
    with file.open(encoding="utf8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Invalid JSONL record at line {line_no}: {exc}") from exc
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
                raise ValueError(f"Malformed or missing record ID at line {line_no}")
            fp = _prompt_hash(row)
            if row["id"] in seen_ids or fp in seen_prompts:
                raise ValueError(f"Duplicate ID or exact prompt at line {line_no}")
            seen_ids.add(row["id"])
            seen_prompts.add(fp)
            rows.append(row)
    if not rows:
        raise ValueError("No JSONL review records found")
    return rows


def _issues(row: dict) -> tuple[list[str], list[str]]:
    screen = row.get("quality_screen")
    if not isinstance(screen, dict):
        return [], []
    issues = screen.get("issues", [])
    warnings = screen.get("warnings", [])
    return (
        [x for x in issues if isinstance(x, str)] if isinstance(issues, list) else [],
        [x for x in warnings if isinstance(x, str)] if isinstance(warnings, list) else [],
    )


def _row_triage(row: dict) -> dict:
    verifier = row.get("verifier") or {}
    if not isinstance(verifier, dict):
        verifier = {}
    screen = row.get("quality_screen") or {}
    if not isinstance(screen, dict):
        screen = {}
    human = row.get("human_review") or {}
    if not isinstance(human, dict):
        human = {}
    issues, warnings = _issues(row)
    disposition = verifier.get("disposition")
    signals = []
    score = 0

    def flag(name: str, weight: int) -> None:
        nonlocal score
        signals.append(name)
        score = max(score, weight)

    if human.get("approved") is True and not meaningful_review_note(human.get("note")):
        flag("placeholder_human_signoff", 100)
    if human.get("approved") is True and (verifier.get("passed") is not True
                                          or screen.get("passed") is False):
        flag("approved_despite_machine_rejection", 100)
    if verifier.get("passed") is not None and screen.get("passed") is not None:
        if verifier.get("passed") is False and screen.get("passed") is True:
            flag("verifier_screen_conflict", 95)
    if any("counterfactual" in label for label in issues):
        flag("counterfactual_pair_issue", 85)
    if disposition == "invalid_judge_output":
        flag("malformed_judge_output", 85)
    if verifier.get("material_findings", 0):
        flag("judge_reported_material_issue", 75)
    if verifier.get("passed") is False:
        if verifier.get("critical_violation") is False:
            flag("verifier_rejected_without_critical_flag", 70)
        else:
            flag("verifier_rejected", 65)
    elif "verifier" not in row:
        flag("verifier_missing", 90)
    if screen.get("passed") is False:
        flag("screen_rejected", 60)
    if verifier.get("minor_findings", 0):
        flag("minor_completeness_notes", 25)
    if row.get("coverage_focus") is not None and row.get("coverage_declared_match") is False:
        flag("requested_coverage_not_reflected_in_metadata", 35)
    if warnings:
        flag("quality_warnings", 20)

    return {"id": row["id"], "bucket": row.get("bucket", "unknown"),
            "pair_tag": row.get("pair_tag") or "",
            "priority": score, "signals": sorted(set(signals)),
            "quality_issues": sorted(set(issues)),
            "quality_warnings": sorted(set(warnings))}


def summarize(rows: list[dict], *, max_queue: int = 12) -> dict:
    """Provide machine-judgment diagnostics, not independent correctness labels."""
    if max_queue < 0:
        raise ValueError("max_queue must be nonnegative")
    buckets = Counter()
    passed_by_bucket = Counter()
    quality_pass = 0
    verifier_pass = 0
    rejected_without_critical = 0
    dispositions = Counter()
    issues, warnings = Counter(), Counter()
    flagged_rules = Counter()
    finding_kinds, finding_severities = Counter(), Counter()
    coverage_recorded = 0
    coverage_matching = 0
    approval_marked = 0
    placeholder_approvals = 0
    pairs = defaultdict(list)
    triage = []

    for row in rows:
        bucket = row.get("bucket", "unknown")
        buckets[bucket] += 1
        v = row.get("verifier") or {}
        v = v if isinstance(v, dict) else {}
        q = row.get("quality_screen") or {}
        q = q if isinstance(q, dict) else {}
        h = row.get("human_review") or {}
        h = h if isinstance(h, dict) else {}
        if v.get("passed") is True:
            verifier_pass += 1
            passed_by_bucket[bucket] += 1
        if q.get("passed") is True:
            quality_pass += 1
        if v.get("passed") is False and v.get("critical_violation") is False:
            rejected_without_critical += 1
        dispositions[v.get("disposition") or "legacy_ungraded"] += 1
        if row.get("coverage_focus") is not None:
            coverage_recorded += 1
            coverage_matching += row.get("coverage_declared_match") is True
        for finding in v.get("diagnostic_findings", []) if isinstance(v.get("diagnostic_findings"), list) else []:
            if isinstance(finding, dict):
                if isinstance(finding.get("kind"), str):
                    finding_kinds[finding["kind"]] += 1
                if isinstance(finding.get("severity"), str):
                    finding_severities[finding["severity"]] += 1
                if isinstance(finding.get("rule_ids"), list):
                    flagged_rules.update(rid for rid in set(finding["rule_ids"])
                                         if isinstance(rid, str) and re.fullmatch(r"R\d+", rid))
        labels, cautions = _issues(row)
        issues.update(labels)
        warnings.update(cautions)
        for raw in v.get("violations", []) if isinstance(v.get("violations"), list) else []:
            if isinstance(raw, str):
                flagged_rules.update(set(re.findall(r"\bR\d+\b", raw)))
        if h.get("approved") is True:
            approval_marked += 1
            if not meaningful_review_note(h.get("note")):
                placeholder_approvals += 1
        tag = row.get("pair_tag")
        if isinstance(tag, str) and tag:
            pairs[tag].append(row)
        triage.append(_row_triage(row))

    # Detect incomplete or malformed paired exports even when their individual
    # model checks report a pass. This diagnostic never changes the source rows.
    malformed_tags = {tag for tag, members in pairs.items()
                      if (len(members) != 2 or
                          {r.get("counterfactual_variant") for r in members}
                          != {"A", "B"})}
    for item in triage:
        if item["pair_tag"] in malformed_tags:
            item["priority"] = max(item["priority"], 95)
            item["signals"].append("malformed_counterfactual_group")
            item["signals"] = sorted(set(item["signals"]))

    # Consolidate each counterfactual pair into one inspection action; do not
    # mistake two linked candidates for two independent semantic problems.
    grouped = {}
    for item in triage:
        key = "pair:" + item["pair_tag"] if item["pair_tag"] else "row:" + item["id"]
        existing = grouped.get(key)
        if existing is None:
            grouped[key] = {"ids": [item["id"]], "bucket": item["bucket"],
                            "priority": item["priority"], "signals": item["signals"],
                            "quality_issues": item["quality_issues"]}
        else:
            existing["ids"].append(item["id"])
            existing["priority"] = max(existing["priority"], item["priority"])
            existing["signals"] = sorted(set(existing["signals"] + item["signals"]))
            existing["quality_issues"] = sorted(set(
                existing["quality_issues"] + item["quality_issues"]))
    queue = sorted((x for x in grouped.values() if x["priority"] > 0),
                   key=lambda x: (-x["priority"], x["ids"][0]))

    complete_pairs = sum(len(v) == 2 for v in pairs.values())
    return {
        "status": "automated_diagnostics_only_not_ground_truth",
        "total": len(rows),
        "verifier_pass": verifier_pass,
        "verifier_reject": sum(
            (r.get("verifier") or {}).get("passed") is False
            for r in rows if isinstance(r.get("verifier") or {}, dict)),
        "quality_screen_pass": quality_pass,
        "verifier_rejections_without_critical_flag": rejected_without_critical,
        "buckets": {
            b: {"total": n, "verifier_pass": passed_by_bucket[b]}
            for b, n in sorted(buckets.items())},
        "verifier_dispositions": dict(sorted(dispositions.items())),
        "diagnostic_finding_kinds":dict(sorted(finding_kinds.items())),
        "diagnostic_finding_severities":dict(sorted(finding_severities.items())),
        "coverage_requests":{
            "recorded":coverage_recorded,
            "declared_metadata_matched":coverage_matching,
            "interpretation":"Assignment agreement does not establish semantic skill coverage",
        },
        "quality_issue_counts": dict(sorted(issues.items())),
        "quality_warning_counts": dict(sorted(warnings.items())),
        "frequent_cited_rule_ids": dict(sorted(flagged_rules.items(),
                                              key=lambda x: (-x[1], x[0]))),
        "pairs": {"groups": len(pairs), "complete": complete_pairs,
                  "malformed": len(malformed_tags)},
        "approval_marked_in_export": approval_marked,
        "placeholder_approval_notes": placeholder_approvals,
        "training_eligibility": "not_determined",
        "triage_groups": len(queue),
        "priority_queue": queue[:max_queue],
        "queue_truncated": max(0, len(queue) - max_queue),
    }


def compare_rows(baseline: list[dict], current: list[dict]) -> dict:
    """Compare only byte-identical prompts and explicitly tag changed answers."""
    b = {_prompt_hash(row): row for row in baseline}
    n = {_prompt_hash(row): row for row in current}
    b_skills = {row.get("skill_sha256") for row in baseline if row.get("skill_sha256")}
    n_skills = {row.get("skill_sha256") for row in current if row.get("skill_sha256")}
    if b_skills and n_skills and b_skills != n_skills:
        raise ValueError("Baseline and candidate have different skill hashes")
    matches = []
    same_answer_flips = Counter()
    different_answer_flips = Counter()
    for fp in sorted(set(b) & set(n)):
        old, new = b[fp], n[fp]
        old_v = (old.get("verifier") or {}).get("passed")
        new_v = (new.get("verifier") or {}).get("passed")
        same_answer = old.get("response") == new.get("response")
        if old_v is True and new_v is False:
            flip = "pass_to_reject"
        elif old_v is False and new_v is True:
            flip = "reject_to_pass"
        elif old_v == new_v:
            flip = "unchanged"
        else:
            flip = "missing_or_unknown"
        (same_answer_flips if same_answer else different_answer_flips)[flip] += 1
        matches.append({
            "prompt_sha256": fp, "baseline_id": old["id"],
            "candidate_id": new["id"], "same_answer": same_answer,
            "baseline_verifier_pass": old_v, "candidate_verifier_pass": new_v,
            "machine_judgment_change": flip,
        })
    return {
        "warning": "Machine judgment changes are not accuracy improvements. "
                   "Changed answers cannot isolate verifier effects.",
        "matched_identical_prompts": len(matches),
        "baseline_unmatched": len(b) - len(matches),
        "candidate_unmatched": len(n) - len(matches),
        "same_answer_verifier_changes": dict(sorted(same_answer_flips.items())),
        "different_answer_verifier_changes": dict(sorted(different_answer_flips.items())),
        "matches": matches,
    }


def to_markdown(summary: dict, comparison: dict | None = None) -> str:
    lines = [
        "# Stage 3.1 automated pilot diagnosis", "",
        "**This report summarizes model-judge signals, not ground truth.** "
        "No new API calls or training approvals were made.", "",
        f"- Cases: {summary['total']}",
        f"- Model verifier passed / rejected: {summary['verifier_pass']} / "
        f"{summary['verifier_reject']}",
        f"- Deterministic quality screen passed: {summary['quality_screen_pass']}",
        f"- Rejected without a critical flag: "
        f"{summary['verifier_rejections_without_critical_flag']}",
        f"- Counterfactual pair groups / complete: "
        f"{summary['pairs']['groups']} / {summary['pairs']['complete']}",
        f"- Behavioral coverage targets recorded / metadata matched: "
        f"{summary['coverage_requests']['recorded']} / "
        f"{summary['coverage_requests']['declared_metadata_matched']} "
        "(not independently verified)",
        f"- Approval flags in export: {summary['approval_marked_in_export']} "
        f"(placeholder notes: {summary['placeholder_approval_notes']}; "
        "not proof of training eligibility)", "",
        "## Model outcomes by bucket", "",
        "| Bucket | Cases | Model-verifier passes |", "| --- | ---: | ---: |",
    ]
    for bucket, d in summary["buckets"].items():
        lines.append(f"| {bucket} | {d['total']} | {d['verifier_pass']} |")
    lines.extend(["", "## Quality screening issue counts", ""])
    for key, value in summary["quality_issue_counts"].items():
        lines.append(f"- `{key}`: {value}")
    if not summary["quality_issue_counts"]:
        lines.append("- No reported screening issues")
    lines.extend(["", "## Prioritized inspection queue", "",
                  "Rows in a counterfactual pair are grouped together. "
                  "Priority is a deterministic heuristic, not error severity.", ""])
    for item in summary["priority_queue"]:
        lines.append(
            f"- {', '.join(item['ids'])} ({item['bucket']}; score "
            f"{item['priority']}): {', '.join(item['signals'])}")
    if summary["queue_truncated"]:
        lines.append(f"- … {summary['queue_truncated']} further groups omitted")
    if comparison is not None:
        lines.extend(["", "## Comparison with baseline", "",
                      f"- Identical prompts: {comparison['matched_identical_prompts']}",
                      f"- Baseline / candidate unmatched: "
                      f"{comparison['baseline_unmatched']} / {comparison['candidate_unmatched']}",
                      "- Same-answer judgment flips: " +
                      json.dumps(comparison["same_answer_verifier_changes"], sort_keys=True),
                      "- Different-answer judgment flips: " +
                      json.dumps(comparison["different_answer_verifier_changes"], sort_keys=True),
                      "", comparison["warning"]])
    lines.extend(["", "**Next action:** fix recurring generator or verifier "
                  "errors first; use a small targeted human spot-check only "
                  "when automated evidence remains ambiguous. Preserve "
                  "human approval before training.", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Free offline Stage 3.1 pilot triage and same-prompt comparison")
    parser.add_argument("review", type=Path, help="Reviewed/screened JSONL export")
    parser.add_argument("--baseline", type=Path,
                        help="Optional earlier JSONL run with identical tasks")
    parser.add_argument("--json-out", type=Path, help="Save diagnostic report as JSON")
    parser.add_argument("--md-out", type=Path, help="Save diagnostic report as Markdown")
    parser.add_argument("--max-queue", type=int, default=12)
    args = parser.parse_args(argv)
    current = load_rows(args.review)
    summary = summarize(current, max_queue=args.max_queue)
    comparison = compare_rows(load_rows(args.baseline), current) if args.baseline else None
    report = {
        "summary": summary,
        "comparison": comparison,
        "input_sha256": hashlib.sha256(args.review.read_bytes()).hexdigest(),
        "baseline_sha256": (hashlib.sha256(args.baseline.read_bytes()).hexdigest()
                            if args.baseline else None),
    }
    if args.json_out:
        if args.json_out.exists():
            parser.error("Refusing to overwrite an existing JSON report")
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    md = to_markdown(summary, comparison)
    if args.md_out:
        if args.md_out.exists():
            parser.error("Refusing to overwrite an existing Markdown report")
        args.md_out.write_text(md, encoding="utf8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
