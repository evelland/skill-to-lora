"""Source-grounded learning blueprint and semantic coverage requests for Stage 3.1.

This module is intentionally model-free. It represents what the approved skill
plan and behavioral dimensions *claim*, not what execution or an independent
oracle proves. A coverage target is a synthesis objective, not a verified label.
No API, GPU, network, or automatic training approval is involved.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from itertools import combinations
from pathlib import Path

from . import core, stage3_data


def _assignments(row: dict) -> dict[str, str]:
    assignments = row.get("dimension_values")
    if not isinstance(assignments, list):
        return {}
    result = {}
    for item in assignments:
        if isinstance(item, dict):
            did, vid = item.get("dimension_id"), item.get("value_id")
            if isinstance(did, str) and isinstance(vid, str):
                result[did] = vid
    return result


def build_blueprint(plan: dict, dimensions: dict, rows=(), *,
                    plan_sha256: str | None = None,
                    dimensions_sha256: str | None = None,
                    capability_assessment: dict | None = None) -> dict:
    """Build the requirements/coverage layer without claiming semantic proof.

    Input plan/dimensions must already be validated and approved by the caller.
    Source quotes and rule IDs are copied from the approved plan; model-derived
    candidate rule/value annotations remain explicitly *declared* coverage.
    """
    rules = plan["rules"]
    dims = dimensions["dimensions"]
    rule_ids = [r["id"] for r in rules]
    if len(set(rule_ids)) != len(rule_ids):
        raise ValueError("Duplicate approved rule IDs")
    valid = set(rule_ids)
    universal = set(dimensions["universal_requirements"])
    if universal - valid:
        raise ValueError("Unknown universal rule IDs")
    axis_refs: dict[str, list[str]] = {rid: [] for rid in rule_ids}
    for dim in dims:
        for rid in dim["rule_ids"]:
            if rid not in valid:
                raise ValueError("Dimension references unknown rule")
            axis_refs[rid].append(dim["id"])

    rows = list(rows)
    bucket_counts = Counter()
    rule_counts = Counter()
    value_counts = Counter()
    pair_counts = Counter()
    for row in rows:
        bucket_counts[row.get("bucket", "unknown")] += 1
        for rid in set(row.get("rule_ids") or []):
            if rid in valid:
                rule_counts[rid] += 1
        values = _assignments(row)
        for did, vid in values.items():
            value_counts[(did, vid)] += 1
        for left, right in combinations(sorted(values.items()), 2):
            pair_counts[(left, right)] += 1

    requirements = []
    for rule in rules:
        rid = rule["id"]
        roles = (["universal"] if rid in universal else []) + (
            ["varying"] if axis_refs[rid] else [])
        requirements.append({
            "rule_id": rid, "source_quote": rule["source_quote"],
            "requirement": rule["requirement"],
            "role": "+".join(roles) if roles else "not_modeled_by_dimensions",
            "dimension_ids": sorted(set(axis_refs[rid])),
            "declared_examples": rule_counts[rid],
            # Ground-truth feasibility needs actual oracle/runtime discovery.
            "verification_method": "not_assessed",
            "execution_support": "not_assessed",
        })
    axes = []
    for dim in dims:
        axes.append({
            "id": dim["id"], "name": dim["name"],
            "rule_ids": dim["rule_ids"],
            "values": [
                {"id": value["id"], "description": value["description"],
                 "declared_examples": value_counts[(dim["id"], value["id"])]}
                for value in dim["values"]
            ],
        })
    gaps = [r["rule_id"] for r in requirements
            if r["role"] == "not_modeled_by_dimensions"]
    missing = [r["rule_id"] for r in requirements
               if r["declared_examples"] == 0]
    if capability_assessment is None:
        runtime_fit = "not_assessed"
        capability_status = "not_assessed"
        capability_details = None
    else:
        from .capability_router import compile_assessment
        # Never trust a supplied routing/approval flag. Rebuild from
        # source-grounded per-rule proposals against the current plan.
        proposal = {"capabilities": [
            {k: r.get(k) for k in (
                "rule_id", "supervision_unit", "dependencies",
                "oracle_candidate", "rationale")}
            for r in capability_assessment.get("requirements", [])
        ]}
        assessment = compile_assessment(
            plan, proposal,
            proposal_origin=capability_assessment.get("proposal_origin",
                                                    "external_proposal"),
            plan_sha256=plan_sha256)
        capability_details = assessment["routing"]
        runtime_fit = capability_details["status"]
        capability_status = assessment["status"]
    return {
        "blueprint_version": 1,
        "skill_sha256": plan["skill_sha256"],
        "plan_sha256": plan_sha256,
        "dimensions_sha256": dimensions_sha256,
        "status": "source_grounded_design_not_verified_training_data",
        "supported_current_supervision_unit": "single_turn_text_response",
        "tool_trajectory_training_supported": False,
        "multi_turn_training_supported": False,
        "executable_oracle_automatically_available": False,
        "skill_runtime_fit": runtime_fit,
        "capability_assessment_status": capability_status,
        "capability_routing": capability_details,
        "requirements": requirements,
        "behavioral_axes": axes,
        "universal_rule_ids": sorted(universal),
        "coverage": {
            "candidate_count": len(rows),
            "bucket_counts": dict(sorted(bucket_counts.items())),
            "declared_rule_counts": {rid: rule_counts[rid] for rid in rule_ids},
            "missing_declared_rules": missing,
            "unmodeled_rules": gaps,
            "declared_value_counts": {
                f"{axis['id']}:{v['id']}": v["declared_examples"]
                for axis in axes for v in axis["values"]},
            "distinct_declared_interactions": len(pair_counts),
            "interpretation": "Metadata coverage is not verified behavioral coverage",
        },
    }


def choose_coverage_focus(plan: dict, dims: dict, rows: list[dict], bucket: str) -> dict:
    """Choose a low-coverage behavioral objective, without guessing outcomes.

    Universal rules are not treated as values to sample. We first prioritize
    the *behavioral axes* and their interactions, and only then linked
    nonuniversal rule IDs. The model is free to report that a requested target
    was infeasible: target mismatch is an audit signal, not a paid retry trigger.
    """
    if bucket not in ("normal", "paraphrase", "composition", "boundary",
                      "override", "counterfactual"):
        raise ValueError("Unknown generation bucket")
    rows = list(rows)
    values_count = Counter((x.get("dimension_id"), x.get("value_id"))
                           for row in rows for x in row.get("dimension_values", [])
                           if isinstance(x, dict))
    universal = set(dims["universal_requirements"])
    sorted_axes = sorted(dims["dimensions"], key=lambda d: d["id"])
    possibilities = sorted(
        ((values_count[(dim["id"], val["id"])],
          dim["id"], val["id"], val["description"])
         for dim in sorted_axes for val in dim["values"]),
        key=lambda item: (item[0], item[1], item[2]))
    if not possibilities:
        raise ValueError("At least one behavioral value is required")
    if bucket == "counterfactual":
        # Counterfactual pairs require >=2 distinct values of ONE dimension.
        options = []
        for dim in sorted_axes:
            for a, b in combinations(sorted(dim["values"], key=lambda v:v["id"]), 2):
                score = (max(values_count[(dim["id"], a["id"])],
                             values_count[(dim["id"], b["id"])]),
                         sum((values_count[(dim["id"], a["id"])],
                              values_count[(dim["id"], b["id"])])),
                         dim["id"], a["id"], b["id"])
                options.append((score, dim, a, b))
        if not options:
            raise ValueError("Counterfactual coverage needs two values in one dimension")
        _, dim, a, b = min(options, key=lambda item:item[0])
        selected = [
            {"dimension_id": dim["id"], "value_id": v["id"],
             "value_description": v["description"]} for v in (a,b)
        ]
    else:
        first = possibilities[0]
        selected = [
            {"dimension_id":first[1], "value_id":first[2],
             "value_description":first[3]}
        ]
        if bucket == "composition":
            # Request two different axes; prefer an interaction missing from
            # the candidate set over another already common pairing.
            existing_pairs = Counter()
            for row in rows:
                values = _assignments(row)
                for pair in combinations(sorted(values.items()), 2):
                    existing_pairs[pair] += 1
            first_pair = (first[1], first[2])
            others = [option for option in possibilities if option[1] != first[1]]
            if not others:
                raise ValueError("Composition needs at least two distinct dimensions")
            second = min(others, key=lambda option: (
                existing_pairs[tuple(sorted((first_pair, (option[1],option[2]))))],
                option[0], option[1], option[2]))
            selected.append({
                "dimension_id": second[1], "value_id": second[2],
                "value_description": second[3],
            })
    chosen_dims = {item["dimension_id"] for item in selected}
    linked = {
        rid for dim in sorted_axes if dim["id"] in chosen_dims
        for rid in dim["rule_ids"] if rid not in universal
    }
    rule_counts = Counter(rid for row in rows for rid in set(row.get("rule_ids", [])))
    # Dimensions need not cover every behavioral rule. Preserve independent
    # exposure of such source-grounded requirements instead of silently
    # forgetting about them during value-axis sampling.
    nonuniversal = {r["id"] for r in plan["rules"]} - universal
    represented = {rid for dim in sorted_axes for rid in dim["rule_ids"]}
    unmodeled = nonuniversal - represented
    ranked_linked = sorted(linked, key=lambda rid: (rule_counts[rid], rid))
    ranked_unmodeled = sorted(unmodeled, key=lambda rid: (rule_counts[rid], rid))
    target_rules = (ranked_linked[:2] + ranked_unmodeled[:1])[:3]
    if not target_rules:
        target_rules = sorted(nonuniversal, key=lambda rid: (rule_counts[rid], rid))[:3]
    return {
        "bucket": bucket,
        "dimension_values": selected,
        "rule_ids": target_rules,
        "status": "requested_semantic_coverage_unverified",
        "note": "Metadata assignments and rule citations cannot prove that the task exercises a behavior",
    }


def declared_focus_match(candidate: dict, focus: dict, *, counterfactual=False) -> bool:
    """A metadata-only check; a matching assignment does not prove semantics."""
    expected = {(item["dimension_id"], item["value_id"])
                for item in focus["dimension_values"]}
    if counterfactual:
        dim = focus["dimension_values"][0]["dimension_id"]
        values = {item["value_id"] for item in focus["dimension_values"]}
        return (candidate.get("changed_dimension_id") == dim and
                {candidate.get("value_a"), candidate.get("value_b")} == values)
    actual = {(item.get("dimension_id"), item.get("value_id"))
              for item in candidate.get("dimension_values", [])
              if isinstance(item, dict)}
    return expected <= actual


def from_files(skill: str | Path, plan_path: str | Path,
               dimensions_path: str | Path, cases_path: str | Path | None = None,
               assessment_path: str | Path | None = None) -> dict:
    from . import stage31_data
    dims, plan = stage31_data._load_dimensions(
        dimensions_path, skill, plan_path)
    rows = (core.rows_from(cases_path, require_response=False)
            if cases_path is not None else [])
    assessment = None
    if assessment_path is not None:
        from .capability_router import load_assessment
        assessment = load_assessment(assessment_path, plan, plan_path)
    return build_blueprint(
        plan, dims, rows, plan_sha256=core.sha256_file(plan_path),
        dimensions_sha256=core.sha256_file(dimensions_path),
        capability_assessment=assessment)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline Stage 3.1 learning/coverage blueprint")
    parser.add_argument("--skill", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--dimensions", required=True)
    parser.add_argument("--cases", help="Optional scenario JSONL for declared coverage")
    parser.add_argument("--assessment", help="Optional validated capability assessment JSON")
    parser.add_argument("--out", help="Save an explicit JSON snapshot (no overwriting)")
    args = parser.parse_args(argv)
    blueprint = from_files(args.skill, args.plan, args.dimensions,
                           args.cases, args.assessment)
    if args.out:
        stage3_data.write_json(args.out, blueprint)
    print(json.dumps(blueprint, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
