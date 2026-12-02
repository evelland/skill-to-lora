"""Frozen-task, manually authorized Stage 3.1 replay experiments.

The original job is never modified. A verifier-only run copies the original
teacher demonstrations; a teacher-and-verifier run reuses only the scenarios.
No model call occurs during prepare/inspect. Each paid phase is separately
authorized, serialized with the worker lock, and bounded by a new ledger.
"""
from __future__ import annotations

import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil

from . import core, stage3_data, stage31_data
from .cost_model import forecast_replay, load_rates
from .platform.provider_teacher import PROVIDER_ENV_KEYS
from .platform.stage31_worker import run_phase

MODES = ("verifier_only", "teacher_and_verifier")
PHASES = ("demonstrations", "verification", "pair_review", "screen")
INPUT_FILES = ("SKILL.md", "plan.json", "dimensions.json", "scenarios.jsonl")
MODEL_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,120}$")


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _write_private(path: Path, value) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    # No provider credentials, private source text or generated answers in the
    # stdout report. Source files stay owner-readable in the replay directory.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf8") as output:
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return value


def _check_models(config: dict, source_demos: list[dict] | None = None):
    for role in ("teacher", "judge"):
        if config.get(role + "_provider") not in PROVIDER_ENV_KEYS:
            raise ValueError(f"Unknown {role} provider")
        model = config.get(role + "_model")
        if not isinstance(model, str) or not MODEL_RE.fullmatch(model):
            raise ValueError(f"Invalid {role} model")
    teacher_id = config["teacher_provider"] + ":" + config["teacher_model"]
    judge_id = config["judge_provider"] + ":" + config["judge_model"]
    if teacher_id == judge_id:
        raise ValueError("Independent verifier cannot be the same provider/model")
    if source_demos is not None and any(
            r.get("label_model") == judge_id for r in source_demos):
        raise ValueError("Verifier identity matches the frozen labeler")


def _check_scenario_snapshot(root: Path) -> tuple[list[dict], int]:
    skill, plan_path, dims_path = (root / name for name in
                                  ("SKILL.md", "plan.json", "dimensions.json"))
    dims, plan = stage31_data._load_dimensions(dims_path, skill, plan_path)
    dims["_file_hash"] = _hash(dims_path)
    scenarios, _ = stage31_data._read_cases(
        root / "scenarios.jsonl", dims, plan)
    if not scenarios:
        raise ValueError("Cannot replay an empty scenario set")
    tags = {r.get("pair_tag") for r in scenarios if r.get("pair_tag")}
    return scenarios, len(tags)


def _check_demonstrations(scenarios: list[dict], demos: list[dict]):
    if len(demos) != len(scenarios):
        raise ValueError("Frozen demonstrations differ in count")
    for a, b in zip(scenarios, demos):
        if a["id"] != b.get("id") or a["prompt"] != b.get("prompt"):
            raise ValueError("Frozen demonstrations are not aligned to scenario order")
        for key in ("skill_sha256", "plan_sha256", "dimensions_sha256"):
            if a.get(key) != b.get(key):
                raise ValueError("Frozen demonstration provenance mismatch")
        if (not isinstance(b.get("response"), str) or not b["response"].strip()
                or not isinstance(b.get("label_model"), str) or
                not b["label_model"].strip()):
            raise ValueError("Frozen demonstration missing response/model")


def _source_inputs(source: Path, mode: str):
    if mode not in MODES:
        raise ValueError("Unknown replay mode")
    if not source.is_dir() or source.is_symlink():
        raise ValueError("Source job directory does not exist or is a symlink")
    names = INPUT_FILES + (("demonstrations.jsonl",) if mode == "verifier_only" else ())
    for name in names + ("config.json", "manifest.json"):
        file = source / name
        if not file.is_file() or file.is_symlink():
            raise ValueError(f"Missing or unsafe source job artifact: {name}")
    source_manifest = _json(source / "manifest.json")
    if (source_manifest.get("schema_version") != 1
            or source_manifest.get("status") != "completed"):
        raise ValueError("Replay requires a completed Stage 3.1 job snapshot")
    for phase in ("plan", "dimensions", "scenarios"):
        artifact = source / ({
            "plan": "plan.json", "dimensions": "dimensions.json",
            "scenarios": "scenarios.jsonl"}[phase])
        if (source_manifest.get("approvals", {}).get(phase, {})
                .get("sha256") != _hash(artifact)):
            raise ValueError(f"Source job lacks intact {phase} approval")
    if source_manifest.get("source_sha256") != _hash(source / "SKILL.md"):
        raise ValueError("Source skill SHA256 mismatch")
    if _json(source / "config.json") != source_manifest.get("config"):
        raise ValueError("Source config/manifest mismatch")
    scenarios, pairs = _check_scenario_snapshot(source)
    if len(scenarios) != source_manifest["config"]["count"]:
        raise ValueError("Source scenario count mismatch")
    demos = None
    if mode == "verifier_only":
        demos = core.rows_from(source / "demonstrations.jsonl")
        _check_demonstrations(scenarios, demos)
    return names, scenarios, pairs, demos


def plan_replay(source_job: str | Path, *, mode: str,
                sample_size: int | None = None,
                call_budget: int | None = None) -> dict:
    """Free, deterministic selection preview; no model calls or file writes."""
    from .experiment_planner import plan_selection
    src = Path(source_job).expanduser()
    _, rows, _, _ = _source_inputs(src, mode)
    screens = src / "screened.jsonl"
    hints = None
    if screens.is_file() and not screens.is_symlink():
        # Screening is an optional prioritization hint, never the source of
        # task identity or training truth. A malformed or mismatched screen
        # snapshot must not block read-only planning.
        try:
            hints = core.rows_from(screens)
        except (ValueError, KeyError, TypeError, OSError):
            hints = None
    result = plan_selection(rows, mode=mode, sample_size=sample_size,
                            call_budget=call_budget, screened=hints)
    return {
        **result, "source_scenarios_sha256": _hash(src / "scenarios.jsonl"),
    }


def prepare_replay(source_job: str | Path, out: str | Path, *, mode: str,
                   judge_provider: str, judge_model: str,
                   teacher_provider: str | None = None,
                   teacher_model: str | None = None,
                   max_api_calls: int | None = None,
                   max_total_tokens: int = 80000,
                   reasoning_effort: str = "low",
                   rates: dict | None = None,
                   sample_size: int | None = None,
                   call_budget: int | None = None) -> dict:
    """Freeze inputs and create a fresh cost ledger. Does not use API keys."""
    src = Path(source_job).expanduser()
    dest = Path(out).expanduser()
    names, original_rows, original_pairs, original_demos = _source_inputs(src, mode)
    if sample_size is not None and call_budget is not None:
        raise ValueError("Choose sample_size OR call_budget, not both")
    selection = (
        plan_replay(src, mode=mode, sample_size=sample_size,
                    call_budget=call_budget)
        if sample_size is not None or call_budget is not None else None)
    selected = set(selection["selected_ids"]) if selection else set()
    if selection is not None and not selected:
        raise ValueError("Call budget did not select a useful diagnostic sample")
    rows = ([r for r in original_rows if r["id"] in selected]
            if selection is not None else original_rows)
    pairs = len({r["pair_tag"] for r in rows if r.get("pair_tag")})
    demos = (None if original_demos is None else [
        row for row in original_demos if row["id"] in {r["id"] for r in rows}])
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Replay destination exists; use a new experiment directory")
    if dest.resolve().is_relative_to(src.resolve()):
        raise ValueError("Replay directory cannot be inside the source job")
    original = _json(src / "config.json")
    provider = teacher_provider or original["teacher_provider"]
    model = teacher_model or original["teacher_model"]
    config = {key: original[key] for key in (
        "analysis_model", "analysis_provider", "scenario_model", "scenario_provider",
        "max_output_tokens", "analysis_max_output_tokens")}
    config.update({
        "teacher_provider": provider, "teacher_model": model,
        "judge_provider": judge_provider, "judge_model": judge_model,
        "count": len(rows), "reasoning_effort": reasoning_effort,
        "max_total_tokens": max_total_tokens,
    })
    expected = len(rows) * (2 if mode == "teacher_and_verifier" else 1) + pairs
    config["max_api_calls"] = expected if max_api_calls is None else max_api_calls
    if mode == "verifier_only" and (teacher_model is not None or teacher_provider is not None):
        raise ValueError("Cannot change teacher identity when replaying frozen demonstrations")
    if reasoning_effort not in ("none", "low", "medium"):
        raise ValueError("Invalid reasoning effort")
    if (type(config["max_api_calls"]) is not int or
            not expected <= config["max_api_calls"] <= 120):
        raise ValueError(f"Replay needs at least {expected} budgeted calls (max 120)")
    if (type(max_total_tokens) is not int or
            not 15000 <= max_total_tokens <= 500000):
        raise ValueError("Replay token ceiling must be 15,000–500,000")
    _check_models(config, demos)
    source_config = _json(src / "config.json")
    if mode == "verifier_only":
        # Refuse an apparent model switch whose identity disagrees with saved
        # labels, even when the older source config is stale.
        identities = {row["label_model"] for row in demos}
        if len(identities) != 1:
            raise ValueError("Frozen demonstrations contain mixed label models")
        config["teacher_provider"], config["teacher_model"] = (
            next(iter(identities)).split(":", 1)
            if ":" in next(iter(identities)) else
            (source_config["teacher_provider"], source_config["teacher_model"]))
        _check_models(config, demos)
    forecast = forecast_replay(
        src, mode=mode,
        teacher_identity=config["teacher_provider"] + ":" + config["teacher_model"],
        judge_identity=config["judge_provider"] + ":" + config["judge_model"],
        count=len(rows), pairs=pairs, rate_card=rates,
    )
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        os.chmod(dest, 0o700)
        for name in names:
            source_file = src / name
            target = dest / name
            if selection is not None and name == "scenarios.jsonl":
                target.write_text(
                    "".join(stage3_data.canonical(r) + "\n" for r in rows),
                    encoding="utf8")
            elif selection is not None and name == "demonstrations.jsonl":
                target.write_text(
                    "".join(stage3_data.canonical(r) + "\n" for r in demos),
                    encoding="utf8")
            else:
                target.write_bytes(source_file.read_bytes())
            os.chmod(target, 0o600)
        _write_private(dest / "config.json", config)
        _write_private(dest / "calls.json", {
            "calls": 0, "reported_tokens": 0})
        frozen = {name: _hash(dest / name) for name in names}
        manifest = {
            "experiment_version": 1,
            "mode": mode,
            "status": "prepared_not_billed",
            "source_job": str(src.resolve()),
            "source_job_manifest_sha256": _hash(src / "manifest.json"),
            "source_scenarios_sha256": _hash(src / "scenarios.jsonl"),
            "selection": {
                "kind": "diagnostic_subset_not_holdout" if selection is not None
                        else "all_frozen_scenarios",
                "selected_ids": [r["id"] for r in rows],
                "original_count": len(original_rows),
                "planner": selection,
            },
            "frozen_files": frozen,
            "config_sha256": _hash(dest / "config.json"),
            "scenario_count": len(rows), "pair_count": pairs,
            "phases": [
                phase for phase in (PHASES if mode == "teacher_and_verifier"
                                    else PHASES[1:])
                if phase != "pair_review" or pairs > 0
            ],
            "completed_phases": [],
            "completed_output_hashes": {},
            "training_approved": False,
            "source_and_prompts_frozen": True,
        }
        _write_private(dest / "replay_manifest.json", manifest)
    except Exception:
        shutil.rmtree(dest)
        raise
    return {"path": str(dest), "status": manifest["status"],
            "mode": mode, "scenario_count": len(rows),
            "pair_count": pairs, "forecast": forecast,
            "selection": manifest["selection"]}


def _inspect(root: Path):
    manifest = _json(root / "replay_manifest.json")
    if manifest.get("experiment_version") != 1:
        raise ValueError("Invalid replay experiment version")
    config = _json(root / "config.json")
    if _hash(root / "config.json") != manifest["config_sha256"]:
        raise ValueError("Replay config altered after preparation")
    for name, expected in manifest["frozen_files"].items():
        path = root / name
        if not path.is_file() or path.is_symlink() or _hash(path) != expected:
            raise ValueError(f"Frozen replay input was changed: {name}")
    _check_models(config)
    for completed_phase in manifest["completed_phases"]:
        output = {
            "demonstrations":"demonstrations.jsonl",
            "verification":"checked.jsonl",
            "pair_review":"pairs_checked.jsonl",
            "screen":"screened.jsonl",
        }[completed_phase]
        if (manifest.get("completed_output_hashes", {}).get(completed_phase)
                != _hash(root / output)):
            raise ValueError("Completed replay output changed: " + completed_phase)
    scenarios, pairs = _check_scenario_snapshot(root)
    if len(scenarios) != manifest["scenario_count"] or pairs != manifest["pair_count"]:
        raise ValueError("Frozen scenario count/pair integrity mismatch")
    if manifest["mode"] == "verifier_only":
        demos = core.rows_from(root / "demonstrations.jsonl")
        _check_demonstrations(scenarios, demos)
        _check_models(config, demos)
    expected_phases = [
        phase for phase in (
            PHASES if manifest["mode"] == "teacher_and_verifier"
            else PHASES[1:])
        if phase != "pair_review" or manifest["pair_count"] > 0
    ]
    if (manifest["phases"] != expected_phases or
            manifest["completed_phases"] !=
            manifest["phases"][:len(manifest["completed_phases"])]):
        raise ValueError("Replay phase ledger corrupted")
    ledger = _json(root / "calls.json")
    if (type(ledger.get("calls")) is not int or
            type(ledger.get("reported_tokens")) is not int or
            min(ledger["calls"], ledger["reported_tokens"]) < 0 or
            ledger["calls"] > config["max_api_calls"] or
            ledger["reported_tokens"] > config["max_total_tokens"]):
        raise ValueError("Invalid replay API usage ledger")
    return manifest, config, ledger


def inspect_replay(root: str | Path, rates: dict | None = None) -> dict:
    root = Path(root).expanduser()
    manifest, config, ledger = _inspect(root)
    return {
        "status": manifest["status"], "mode": manifest["mode"],
        "next_phase": (manifest["phases"][len(manifest["completed_phases"])]
                       if len(manifest["completed_phases"]) < len(manifest["phases"])
                       else None),
        "completed_phases": manifest["completed_phases"],
        "usage": ledger, "budget": {
            "max_api_calls": config["max_api_calls"],
            "max_total_tokens": config["max_total_tokens"]},
        "forecast": forecast_replay(
            manifest["source_job"], mode=manifest["mode"],
            teacher_identity=config["teacher_provider"] + ":" + config["teacher_model"],
            judge_identity=config["judge_provider"] + ":" + config["judge_model"],
            count=manifest["scenario_count"], pairs=manifest["pair_count"],
            rate_card=rates),
    }


def run_replay_phase(root: str | Path, phase: str, *,
                     authorize_billing: bool = False,
                     resume_partial: bool = False, runner=None) -> dict:
    """Run exactly one phase under lock; no hidden chained paid phases."""
    root = Path(root).expanduser()
    if phase not in PHASES:
        raise ValueError("Unknown replay phase")
    fd = os.open(root / ".worker.lock", os.O_WRONLY | os.O_CREAT, 0o600)
    with os.fdopen(fd, "w") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another worker is active for this experiment") from None
        try:
            manifest, config, before = _inspect(root)
            next_index = len(manifest["completed_phases"])
            if next_index >= len(manifest["phases"]) or manifest["phases"][next_index] != phase:
                raise ValueError("Phase must be the next incomplete experiment step")
            output_name = {
                "demonstrations": "demonstrations.jsonl",
                "verification": "checked.jsonl",
                "pair_review": "pairs_checked.jsonl",
                "screen": "screened.jsonl",
            }[phase]
            if phase != "screen":
                if authorize_billing is not True:
                    raise ValueError("Paid replay phase requires --authorize-billing")
                provider = config[("teacher" if phase == "demonstrations" else "judge") +
                                  "_provider"]
                if not os.environ.get(PROVIDER_ENV_KEYS[provider], "").strip() and runner is None:
                    raise ValueError("Model API credential not set in environment")
                if before["calls"] >= config["max_api_calls"]:
                    raise ValueError("Replay call budget already exhausted")
            partial_exists = (root / output_name).exists()
            if partial_exists and not resume_partial:
                raise FileExistsError(
                    "Partial output exists; inspect it, then rerun explicitly "
                    "with --resume-partial so completed example records are reused")
            if resume_partial and (not partial_exists or phase == "screen"):
                raise ValueError(
                    "--resume-partial requires an existing paid-stage prefix; "
                    "the screen artifact is not automatically rewritten")
            if phase == "screen" and manifest["pair_count"] == 0 and runner is None:
                # No pair file exists for a zero-counterfactual diagnostic
                # subset. Do not invoke the standard worker's unconditional
                # pair_review path.
                result = stage31_data.screen_checked(
                    root / "SKILL.md", root / "plan.json",
                    root / "dimensions.json", root / "checked.jsonl",
                    root / "screened.jsonl", pair_reviews=None)
                result["audit"] = stage31_data.audit(
                    root / "screened.jsonl", root / "dimensions.json",
                    out=root / "audit.json")
            else:
                executor = run_phase if runner is None else runner
                result = executor(root, phase)
            # Validate only the minimal shape; the stage implementations
            # enforce full response/verifier/quality-screen contracts.
            if phase == "screen":
                screened = core.rows_from(root / "screened.jsonl")
                if len(screened) != manifest["scenario_count"] or any(
                        (r.get("human_review") or {}).get("approved") is True
                        for r in screened):
                    raise ValueError("Malformed screened replay output")
            elif phase == "pair_review":
                # Pair reviews are metadata, not training examples: they have
                # a tag and verdict, but intentionally have no prompt/response.
                pairs = stage31_data._read_metadata_jsonl(
                    root / "pairs_checked.jsonl")
                checked = core.rows_from(root / "checked.jsonl")
                expected_tags = {r["pair_tag"] for r in checked
                                 if r.get("pair_tag")}
                actual_tags = [r.get("tag") for r in pairs]
                checked_sha = _hash(root / "checked.jsonl")
                if (len(pairs) != manifest["pair_count"]
                        or len(actual_tags) != len(set(actual_tags))
                        or set(actual_tags) != expected_tags
                        or any(type(r.get("passed")) is not bool
                               or r.get("source_sha256") != checked_sha
                               for r in pairs)):
                    raise ValueError(
                        "Replay pair reviews have missing/duplicate tags, "
                        "invalid verdicts or incorrect checked-data provenance")
            else:
                rows = core.rows_from(root / output_name)
                if len(rows) != manifest["scenario_count"]:
                    raise ValueError("Incomplete replay phase output")
            manifest["completed_phases"].append(phase)
            manifest["completed_output_hashes"][phase] = _hash(root / output_name)
            manifest["status"] = ("complete_candidates_not_training_approved"
                                  if phase == "screen" else "in_progress")
            _write_private(root / "replay_manifest.json", manifest)
            return {"status": manifest["status"], "completed_phase": phase,
                    "next_phase": (manifest["phases"][next_index + 1]
                                   if next_index + 1 < len(manifest["phases"])
                                   else None),
                    "api_usage": _json(root / "calls.json"),
                    "result": result}
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Freeze Stage 3.1 tasks and replay only the selected expensive phases")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", help="Free: fork validated frozen tasks into new job")
    p.add_argument("--from-job", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=MODES, default="verifier_only")
    p.add_argument("--judge-provider", required=True, choices=sorted(PROVIDER_ENV_KEYS))
    p.add_argument("--judge-model", required=True)
    p.add_argument("--teacher-provider", choices=sorted(PROVIDER_ENV_KEYS))
    p.add_argument("--teacher-model")
    p.add_argument("--max-calls", type=int)
    selection_args = p.add_mutually_exclusive_group()
    selection_args.add_argument("--sample-size", type=int,
                   help="Optional 4+ case metadata-balanced diagnostic subset")
    selection_args.add_argument("--call-budget", type=int,
                   help="Maximum planned paid model calls for diagnostic sampling")
    p.add_argument("--max-tokens", type=int, default=80000)
    p.add_argument("--effort", default="low", choices=("none", "low", "medium"))
    p.add_argument("--rates", help="Optional local user-maintained rate-card JSON")
    p = commands.add_parser("plan", help="Free: preview coverage-balanced diagnostic selection")
    p.add_argument("--from-job", required=True)
    p.add_argument("--mode", choices=MODES, default="verifier_only")
    selection_args = p.add_mutually_exclusive_group(required=True)
    selection_args.add_argument("--sample-size", type=int)
    selection_args.add_argument("--call-budget", type=int)
    p = commands.add_parser("inspect", help="Free: inspect usage and estimated cost")
    p.add_argument("--root", required=True)
    p.add_argument("--rates")
    p = commands.add_parser("run", help="Run exactly one phase, with explicit consent")
    p.add_argument("--root", required=True)
    p.add_argument("--phase", required=True, choices=PHASES)
    p.add_argument("--authorize-billing", action="store_true")
    p.add_argument("--resume-partial", action="store_true",
                   help="Explicit paid-stage recovery using validated output prefix")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare_replay(
            args.from_job, args.out, mode=args.mode,
            judge_provider=args.judge_provider, judge_model=args.judge_model,
            teacher_provider=args.teacher_provider, teacher_model=args.teacher_model,
            max_api_calls=args.max_calls, max_total_tokens=args.max_tokens,
            reasoning_effort=args.effort, rates=load_rates(args.rates),
            sample_size=args.sample_size, call_budget=args.call_budget)
    elif args.command == "plan":
        result = plan_replay(args.from_job, mode=args.mode,
                             sample_size=args.sample_size,
                             call_budget=args.call_budget)
    elif args.command == "inspect":
        result = inspect_replay(args.root, rates=load_rates(args.rates))
    else:
        result = run_replay_phase(args.root, args.phase,
                                  authorize_billing=args.authorize_billing,
                                  resume_partial=args.resume_partial)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
