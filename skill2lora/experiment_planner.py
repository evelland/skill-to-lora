"""Deterministic, provider-free experiment allocation for arbitrary skill metadata.

This is a *diagnostic* set-cover heuristic, not expected student learning gain.
It favors distinct source rules, behavioral values, combinations and failure
categories per planned API request. No semantic judgment or model call occurs.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations


MODES = ("verifier_only", "teacher_and_verifier")
FEATURE_WEIGHTS = {
    "bucket": 2, "rule": 2, "dimension": 3,
    "interaction": 4, "screen_issue": 2, "verifier_signal": 1,
}


def _features(row: dict, signal: dict | None) -> set[tuple[str, str]]:
    """Only use declared metadata; it does not prove real behavioral coverage."""
    out = set()
    bucket = row.get("bucket")
    if isinstance(bucket, str) and bucket:
        out.add(("bucket", bucket))
    for rule in row.get("rule_ids", []):
        if isinstance(rule, str) and rule:
            out.add(("rule", rule))
    values = set()
    for item in row.get("dimension_values", []):
        if (isinstance(item, dict)
                and isinstance(item.get("dimension_id"), str)
                and isinstance(item.get("value_id"), str)):
            values.add((item["dimension_id"], item["value_id"]))
    for dim, val in values:
        out.add(("dimension", dim + ":" + val))
    for a, b in combinations(sorted(values), 2):
        if a[0] != b[0]:
            out.add(("interaction", a[0] + ":" + a[1] + "|" +
                     b[0] + ":" + b[1]))
    if signal:
        screen = signal.get("quality_screen") or {}
        verifier = signal.get("verifier") or {}
        for issue in (screen.get("issues", []) if isinstance(screen, dict) else []):
            if isinstance(issue, str) and issue:
                # Diagnostic categories, not inferred correctness labels.
                out.add(("screen_issue", issue.split(":", 1)[0]))
        if isinstance(verifier, dict) and verifier.get("passed") is False:
            out.add(("verifier_signal", str(verifier.get(
                "disposition") or "machine_reject")))
    return out


def _units(rows: list[dict]) -> list[list[dict]]:
    """Counterfactual variants form an atomic selection unit."""
    seen = set()
    groups = {}
    units = []
    for row in rows:
        rid = row.get("id")
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ValueError("Experiment scenarios require distinct nonempty IDs")
        seen.add(rid)
        tag = row.get("pair_tag")
        if tag:
            if not isinstance(tag, str):
                raise ValueError("Invalid counterfactual tag")
            if tag not in groups:
                groups[tag] = []
                units.append(groups[tag])
            groups[tag].append(row)
        else:
            units.append([row])
    for tag, group in groups.items():
        if len(group) != 2 or {r.get("counterfactual_variant") for r in group} != {
                "A", "B"}:
            raise ValueError("Malformed counterfactual pair: " + tag)
    return units


def _signal_map(rows: list[dict], screened: list[dict] | None):
    if screened is None:
        return {}, False
    if len(screened) != len(rows):
        return {}, False
    index = {}
    for row in screened:
        rid = row.get("id")
        if not isinstance(rid, str) or rid in index:
            return {}, False
        index[rid] = row
    if (set(index) != {r["id"] for r in rows} or
            any(index[r["id"]].get("prompt") != r.get("prompt")
                or any(index[r["id"]].get(k) != r.get(k) for k in (
                    "skill_sha256", "plan_sha256", "dimensions_sha256"))
                for r in rows)):
        return {}, False
    return index, True


def plan_selection(rows: list[dict], *, mode: str = "verifier_only",
                   sample_size: int | None = None,
                   call_budget: int | None = None,
                   screened: list[dict] | None = None) -> dict:
    """Pick a reproducible debug set under an exact count OR call budget.

    Reuse original row order and group IDs; never copy model responses into
    the result. A single pair is preferred when the budget permits, but
    selection is always marked diagnostic-only, never held-out evaluation.
    """
    if mode not in MODES:
        raise ValueError("Invalid replay mode")
    if (sample_size is None) == (call_budget is None):
        raise ValueError("Provide exactly one of sample_size or call_budget")
    if not rows:
        raise ValueError("Empty scenario set")
    if sample_size is not None and (type(sample_size) is not int or
                                    not 4 <= sample_size <= len(rows)):
        raise ValueError("Replay sample size must be 4 through the source count")
    if call_budget is not None and (type(call_budget) is not int or
                                    call_budget < 1):
        raise ValueError("Call budget must be a positive integer")
    units = _units(rows)
    hints, used_hints = _signal_map(rows, screened)
    index = {r["id"]: i for i, r in enumerate(rows)}
    per_row = 1 if mode == "verifier_only" else 2

    def cost(unit):
        return per_row * len(unit) + (1 if len(unit) == 2 else 0)

    def traits(unit):
        result = set()
        for row in unit:
            result.update(_features(row, hints.get(row["id"])))
        return result

    def order_key(unit, seen_features):
        new = traits(unit) - seen_features
        gain = sum(FEATURE_WEIGHTS[typ] for typ, _ in new)
        # Deterministic integer ratios avoid opaque floating weights.
        # Tie-break by absolute gain, then original source ordering.
        return (-gain / cost(unit), -gain, index[unit[0]["id"]])

    chosen = []
    covered = set()
    remaining_rows = sample_size
    remaining_calls = call_budget

    pairs = [unit for unit in units if len(unit) == 2]
    # Preserve a complete pair when the budget can actually afford it,
    # rather than silently charging for only one counterfactual variant.
    if pairs:
        cheapest_pair = cost(pairs[0])
        permitted = ((remaining_rows is not None and remaining_rows >= 2)
                     or (remaining_calls is not None and
                         remaining_calls >= cheapest_pair))
        if permitted:
            selected_pair = min(pairs, key=lambda unit: order_key(unit, covered))
            chosen.append(selected_pair)
            covered.update(traits(selected_pair))
            if remaining_rows is not None:
                remaining_rows -= 2
            if remaining_calls is not None:
                remaining_calls -= cost(selected_pair)

    while True:
        candidates = [
            unit for unit in units if unit not in chosen and
            (remaining_rows is None or len(unit) <= remaining_rows) and
            (remaining_calls is None or cost(unit) <= remaining_calls)
        ]
        if not candidates:
            break
        selected = min(candidates, key=lambda unit: order_key(unit, covered))
        # If the user supplies a maximum call budget, stop paying once there
        # are no new metadata features/signals. Never pretend this establishes
        # marginal *learning* value, which requires student evaluation.
        new_features = traits(selected) - covered
        if remaining_calls is not None and not new_features:
            break
        chosen.append(selected)
        covered.update(traits(selected))
        if remaining_rows is not None:
            remaining_rows -= len(selected)
        if remaining_calls is not None:
            remaining_calls -= cost(selected)
        if remaining_rows == 0 or remaining_calls == 0:
            break
    if remaining_rows not in (None, 0):
        raise ValueError("Requested sample size cannot be selected without splitting pairs")
    selected_ids = {r["id"] for unit in chosen for r in unit}
    selected = [r for r in rows if r["id"] in selected_ids]
    pair_tags = sorted({r["pair_tag"] for r in selected if r.get("pair_tag")})
    projected_calls = len(selected) * per_row + len(pair_tags)
    reason = ("Fixed-size diagnostic sample; selection is not evidence of "
              "generalization" if sample_size is not None else
              "Call-budget-limited diagnostic sample; unused budget is not a "
              "reason to repeat already represented metadata")
    return {
        "planner_version": 1,
        "status": "metadata_balanced_diagnostic_not_validated_learning_gain",
        "mode": mode,
        "sample_size_requested": sample_size,
        "call_budget_requested": call_budget,
        "selected_ids": [r["id"] for r in selected],
        "selected_pair_tags": pair_tags,
        "projected_paid_calls": projected_calls,
        "unused_call_budget": (remaining_calls if call_budget is not None else None),
        "selected_feature_counts": dict(sorted(Counter(
            typ for typ, _ in covered).items())),
        "screen_hints_matched_source": used_hints,
        "selected_bucket_counts": dict(sorted(Counter(
            r.get("bucket", "unknown") for r in selected).items())),
        "note": reason,
        "limitations": [
            "Rule/dimension coverage is based on candidate metadata, not proven behavior",
            "Model verification failures are triage signals, not correct/incorrect labels",
            "Only independent held-out student evaluation can establish learning gain",
            "This is an offline planner and never invokes a provider",
        ],
    }
