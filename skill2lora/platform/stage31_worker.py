"""Isolated Stage 3.1 research worker. Only the local manager supplies paths and phases.

Unlike the legacy local-model worker, this calls the actual Stage 3/3.1
research functions. A model response cannot approve a plan/dimensions or
human-review records. API billing is gated by the manager and a call ledger.
"""
from __future__ import annotations

import fcntl
import json
import hashlib
import os
from pathlib import Path
import sys

from skill2lora import stage3_data, stage31_data
from skill2lora.platform.provider_teacher import ProviderTeacher

PHASES = ("plan", "dimensions", "scenarios", "demonstrations",
          "verification", "pair_review", "screen")
# Bound response and reasoning token usage by task. Limits must accommodate
# structured JSON; failures remain visible rather than silently retried.
PHASE_OUTPUT_CAPS = {
    "plan": 12000, "dimensions": 12000, "scenarios": 5000,
    "demonstrations": 1800, "verification": 1200,
    "pair_review": 1400,
}


class BudgetedTeacher:
    """Fail before excess model calls; record *reported* token usage per call.

    Not a guaranteed monetary cap: unknown input sizes, retries inside the
    transport, and provider accounting can make actual charges differ.
    """
    def __init__(self, model: str, config: dict, ledger: Path,
                 transport_factory=ProviderTeacher, *, phase="plan", provider="openai"):
        self.model = f"{provider}:{model}"
        self.provider = provider
        self._ledger = ledger
        self._config = config
        self._phase = phase
        requested_limit = (config.get("analysis_max_output_tokens", 8000)
                           if phase in ("plan", "dimensions")
                           else config["max_output_tokens"])
        cap = min(requested_limit, PHASE_OUTPUT_CAPS.get(phase, 3000))
        self._output_cap = cap
        self._teacher = transport_factory(
            provider=provider, model=model,
            effort=config.get("reasoning_effort", "low"), max_output_tokens=cap)
        self.last_usage: dict = {}

    def ask(self, **kwargs) -> dict:
        counts = json.loads(self._ledger.read_text(encoding="utf8"))
        if counts["calls"] >= self._config["max_api_calls"]:
            raise RuntimeError("Stage 3.1 model-call limit reached. No further request sent.")
        if counts["reported_tokens"] + self._output_cap > self._config["max_total_tokens"]:
            raise RuntimeError("Stage 3.1 reported-token allowance exhausted. No further request sent.")
        # Reserve one call before submitting, so failed requests aren't free retries.
        counts["calls"] += 1
        self._ledger.write_text(json.dumps(counts), encoding="utf8")
        try:
            result = self._teacher.ask(**kwargs)
        except Exception:
            # Preserve the malformed completion for local-only diagnosis.
            # Never echo its content into the HTTP error response or log.
            bad = getattr(self._teacher, "invalid_output", None)
            if bad is not None:
                digest = hashlib.sha256(bad.encode("utf8")).hexdigest()[:12]
                path = self._ledger.parent / f"{self._phase}.invalid-{digest}.txt"
                if not path.exists():
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "w", encoding="utf8") as file:
                        file.write(bad)
            # Incomplete, invalid, and rejected completions can still be billed.
            self._record_usage(counts)
            raise
        self._record_usage(counts)
        if counts["reported_tokens"] > self._config["max_total_tokens"]:
            raise RuntimeError("Stage 3.1 token allowance exceeded by the completed request")
        return result

    def _record_usage(self, counts: dict):
        self.last_usage = dict(self._teacher.last_usage)
        usage = self.last_usage
        if not usage:
            counts["unreported_calls"] = counts.get("unreported_calls", 0) + 1
        reported = usage.get("total_tokens")
        if not isinstance(reported, int):
            reported = (usage.get("input_tokens", 0) or 0) + (usage.get("output_tokens", 0) or 0)
        if not isinstance(reported, int) or reported < 0:
            counts["unreported_calls"] = counts.get("unreported_calls", 0) + 1
            reported = 0
        counts["reported_tokens"] += reported
        by_model = counts.setdefault("by_model", {})
        totals = by_model.setdefault(
            self.model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        totals["calls"] += 1
        totals["input_tokens"] += usage.get("input_tokens", 0) or 0
        totals["output_tokens"] += usage.get("output_tokens", 0) or 0
        self._ledger.write_text(json.dumps(counts), encoding="utf8")


def run_phase(root: Path, phase: str, teacher_factory=BudgetedTeacher) -> dict:
    if phase not in PHASES:
        raise ValueError("Unsupported Stage 3.1 phase")
    root = Path(root)
    config = json.loads((root / "config.json").read_text(encoding="utf8"))
    ledger = root / "calls.json"
    skill = root / "SKILL.md"
    plan = root / "plan.json"
    dims = root / "dimensions.json"
    scenarios = root / "scenarios.jsonl"
    demos = root / "demonstrations.jsonl"
    checked = root / "checked.jsonl"
    pairs = root / "pairs_checked.jsonl"
    screened = root / "screened.jsonl"
    def teacher(role: str):
        return teacher_factory(
            config[role + "_model"], config, ledger, phase=phase,
            provider=config.get(role + "_provider", "openai"),
        )
    if phase == "plan":
        return stage3_data.analyze(skill, plan, teacher("analysis"))
    if phase == "dimensions":
        return stage31_data.dimensions(skill, plan, dims, teacher("analysis"))
    if phase == "scenarios":
        return stage31_data.propose(skill, plan, dims, scenarios,
                                    teacher("scenario"),
                                    # Prioritize single, complete examples in the
                                    # 20-case research pilot; paired cases still
                                    # generate two variants in a single request.
                                    count=config["count"],
                                    per_batch=1 if config["count"] <= 20 else 2,
                                    resume=True)
    if phase == "demonstrations":
        return stage3_data.demonstrate(skill, plan, scenarios, demos,
                                       teacher("teacher"), resume=True)
    if phase == "verification":
        return stage3_data.verify(skill, plan, demos, checked,
                                  teacher("judge"), resume=True)
    if phase == "pair_review":
        return stage31_data.verify_pairs(skill, plan, dims, checked, pairs,
                                         teacher("judge"), resume=True)
    if phase == "screen":
        result = stage31_data.screen_checked(skill, plan, dims, checked, screened,
                                             pair_reviews=pairs)
        result["audit"] = stage31_data.audit(screened, dims, out=root / "audit.json")
        return result
    raise AssertionError("Unreachable phase")


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("Expected a trusted job directory and one phase", file=sys.stderr)
        return 2
    root, phase = Path(args[0]), args[1]
    # A subprocess may outlive a crashed localhost parent. Hold the lock in
    # the worker process (not the parent) so recovery cannot submit overlapping
    # paid requests to the same run while the previous worker is still active.
    fd = os.open(root / ".worker.lock", os.O_WRONLY | os.O_CREAT, 0o600)
    with os.fdopen(fd, "w") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Job worker already active; no additional request submitted.",
                  file=sys.stderr)
            return 3
        try:
            result = run_phase(root, phase)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            return 0
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    raise SystemExit(main())
