"""Offline token/cost forecast using observed calls and user-supplied prices.

No provider prices or claims of hard billing limits are embedded. The report is
a planning proxy; current prompt revisions, hidden reasoning, retry behavior,
cached tokens, and unreported provider usage can change actual charges.
"""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path


def _tokens(usage):
    if not isinstance(usage, dict):
        return None
    a, b = usage.get("input_tokens"), usage.get("output_tokens")
    if (type(a) is not int or type(b) is not int or a < 0 or b < 0):
        return None
    return a, b


def observed_tokens(root: str | Path) -> dict:
    """Extract reported per-example token counts, not inferred billable costs."""
    root = Path(root)
    items = defaultdict(lambda: {"calls_with_usage": 0, "input_tokens": 0,
                                 "output_tokens": 0})
    missing = defaultdict(int)
    specs = (
        ("demonstrations", "demonstrations.jsonl", lambda r: r.get("label_api_usage")),
        ("verification", "checked.jsonl", lambda r: (r.get("verifier") or {}).get("api_usage")),
        ("pair_review", "pairs_checked.jsonl", lambda r: r.get("api_usage")),
    )
    for phase, filename, extractor in specs:
        file = root / filename
        if not file.exists():
            continue
        for line in file.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            result = _tokens(extractor(row))
            if result is None:
                missing[phase] += 1
                continue
            item = items[phase]
            item["calls_with_usage"] += 1
            item["input_tokens"] += result[0]
            item["output_tokens"] += result[1]
    return {
        "phases": dict(items),
        "missing_usage": dict(missing),
        "warning": "Reported per-example tokens exclude failed/inflight calls and may differ on replay",
    }


def validate_rate_card(rates: dict) -> dict[str, tuple[Decimal, Decimal]]:
    """Prices in USD per one million *reported* input/output tokens."""
    if not isinstance(rates, dict):
        raise ValueError("Rate card must be an object of provider:model to prices")
    result = {}
    for model, prices in rates.items():
        if (not isinstance(model, str) or not model or
                not isinstance(prices, dict) or set(prices) != {
                    "input_usd_per_million", "output_usd_per_million"}):
            raise ValueError("Each model needs exact input/output USD-per-million rates")
        values = []
        for key in ("input_usd_per_million", "output_usd_per_million"):
            raw = prices[key]
            if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
                raise ValueError("Prices must be nonnegative decimal values")
            try:
                price = Decimal(str(raw))
            except InvalidOperation as exc:
                raise ValueError("Invalid decimal price") from exc
            if not price.is_finite() or price < 0:
                raise ValueError("Prices must be finite and nonnegative")
            values.append(price)
        result[model] = tuple(values)
    return result


def forecast_replay(source_root: str | Path, *, mode: str, teacher_identity: str,
                    judge_identity: str, count: int, pairs: int,
                    rate_card: dict | None = None) -> dict:
    """Estimate only the phases replayed; never invent missing token usage."""
    if mode not in ("verifier_only", "teacher_and_verifier"):
        raise ValueError("Unknown replay mode")
    if count < 1 or pairs < 0 or pairs * 2 > count:
        raise ValueError("Invalid replay scenario/pair count")
    samples = observed_tokens(source_root)
    required = {
        "verification": count, "pair_review": pairs,
        **({"demonstrations": count} if mode == "teacher_and_verifier" else {}),
    }
    roles = {
        "demonstrations": teacher_identity,
        "verification": judge_identity,
        "pair_review": judge_identity,
    }
    prices = validate_rate_card(rate_card or {})
    lines = []
    missing = []
    total = Decimal(0)
    for phase in ("demonstrations", "verification", "pair_review"):
        if phase not in required or required[phase] == 0:
            continue
        n = required[phase]
        measured = samples["phases"].get(phase, {})
        observed_calls = measured.get("calls_with_usage", 0)
        model = roles[phase]
        if observed_calls == 0:
            missing.append(phase + ":historical_usage")
            lines.append({"phase": phase, "projected_calls": n,
                          "model": model, "estimated_input_tokens": None,
                          "estimated_output_tokens": None, "estimated_usd": None})
            continue
        # Ceil to avoid fractional token quantities. These are still proxy
        # estimates from a potentially different prompt/schema/model.
        input_tokens = (measured["input_tokens"] * n + observed_calls - 1) // observed_calls
        output_tokens = (measured["output_tokens"] * n + observed_calls - 1) // observed_calls
        rate = prices.get(model)
        estimated = None
        if rate is None:
            missing.append(phase + ":price_for_" + model)
        else:
            estimated = (Decimal(input_tokens) * rate[0] +
                         Decimal(output_tokens) * rate[1]) / Decimal(1_000_000)
            total += estimated
        lines.append({"phase": phase, "projected_calls": n, "model": model,
                      "estimated_input_tokens": input_tokens,
                      "estimated_output_tokens": output_tokens,
                      "estimated_usd": str(estimated) if estimated is not None else None})
    return {
        "status": "historical_token_proxy_not_a_quote_or_hard_cap",
        "mode": mode, "projected_paid_calls": sum(required.values()),
        "generation_calls_saved": "not_quantified",
        "phases": lines,
        "estimated_total_usd_if_fully_priced": str(total) if not missing else None,
        "missing_estimate_components": missing,
        "source_usage": samples,
        "caveats": [
            "Rates are user-provided, not fetched or guaranteed current",
            "Actual provider charges may include retries, hidden reasoning, cached token tiers, and unreported attempts",
            "Input/output token volumes may change with different teacher/judge models or prompt versions",
            "This estimate does not enforce a dollar spending limit; explicit call and reported-token caps remain",
        ],
    }


def load_rates(path: str | Path | None) -> dict | None:
    if path is None:
        return None
    rates = json.loads(Path(path).read_text(encoding="utf8"))
    validate_rate_card(rates)
    return rates
