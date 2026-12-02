"""Bounded, gated localhost Stage 3.1 compilation jobs.

The source, paths, model names and trusted phases are resolved on the server.
No browser-provided paths, shell snippets or teacher-generated commands execute.
All artifacts are temporary and disappear when the server shuts down.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import uuid

from .contracts import SpecRequest
from .provider_teacher import PROVIDER_ENV_KEYS

PHASES = ("plan", "dimensions", "scenarios", "demonstrations",
          "verification", "pair_review", "screen")
ARTIFACTS = {"plan": "plan.json", "dimensions": "dimensions.json",
             "scenarios": "scenarios.jsonl", "audit": "audit.json"}
MODEL_RE = re.compile(r"^[a-zA-Z0-9._:/-]{1,120}$")
MAX_JOBS = 4


class Stage31Error(ValueError):
    """Invalid request, unavailable artifact or incorrect approval transition."""


def validate_request(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise Stage31Error("Expected a JSON request")
    req = SpecRequest(source=payload.get("source", ""),
                      kind=payload.get("kind", "skill"), method="lora")
    if req.kind != "skill" or len(req.source.strip()) < 100:
        raise Stage31Error("Stage 3.1 requires a SKILL.md with at least 100 characters")
    if payload.get("acknowledge_api_billing") is not True:
        raise Stage31Error("Explicit API billing acknowledgement is required")
    teacher = payload.get("teacher_model")
    judge = payload.get("judge_model")
    if not isinstance(teacher, str) or not MODEL_RE.fullmatch(teacher):
        raise Stage31Error("Explicit valid teacher_model required")
    if not isinstance(judge, str) or not MODEL_RE.fullmatch(judge):
        raise Stage31Error("Explicit valid judge_model required")
    providers = {}
    for role in ("analysis", "scenario", "teacher", "judge"):
        provider = payload.get(role + "_provider", "openai")
        if not isinstance(provider, str) or provider not in PROVIDER_ENV_KEYS:
            raise Stage31Error(f"Unsupported {role}_provider")
        providers[role + "_provider"] = provider
    if teacher == judge and providers["teacher_provider"] == providers["judge_provider"]:
        raise Stage31Error("Independent judge must use a different provider/model pair")
    analysis = payload.get("analysis_model", teacher)
    scenario = payload.get("scenario_model", teacher)
    for role, value in (("analysis_model", analysis), ("scenario_model", scenario)):
        if not isinstance(value, str) or not MODEL_RE.fullmatch(value):
            raise Stage31Error(f"Invalid {role}")
    effort = payload.get("reasoning_effort", "low")
    if effort not in ("none", "low", "medium"):
        raise Stage31Error("reasoning_effort must be none, low or medium")
    count = payload.get("count", 20)
    if isinstance(count, bool) or not isinstance(count, int) or not 20 <= count <= 60:
        raise Stage31Error("Stage 3.1 count must be 20–60")
    calls = payload.get("max_api_calls", 72)
    if isinstance(calls, bool) or not isinstance(calls, int) or not 20 <= calls <= 120:
        raise Stage31Error("max_api_calls must be between 20 and 120")
    token_limit = payload.get("max_total_tokens", 80000)
    if isinstance(token_limit, bool) or not isinstance(token_limit, int) or not 15000 <= token_limit <= 500000:
        raise Stage31Error("max_total_tokens must be between 15,000 and 500,000")
    max_output = payload.get("max_output_tokens", 3000)
    if isinstance(max_output, bool) or not isinstance(max_output, int) or not 1000 <= max_output <= 6000:
        raise Stage31Error("max_output_tokens must be between 1,000 and 6,000")
    analysis_output = payload.get("analysis_max_output_tokens", 8000)
    if (isinstance(analysis_output, bool) or not isinstance(analysis_output, int)
            or not 3000 <= analysis_output <= 12000):
        raise Stage31Error("analysis_max_output_tokens must be between 3,000 and 12,000")
    return {"teacher_model": teacher, "judge_model": judge,
            "analysis_model": analysis, "scenario_model": scenario,
            **providers, "reasoning_effort": effort,
            "count": count, "max_api_calls": calls,
            "max_total_tokens": token_limit, "max_output_tokens": max_output,
            "analysis_max_output_tokens": analysis_output,
            "source": req.source}


class Stage31Jobs:
    """Single-concurrency, in-memory, fail-closed job manager."""

    def __init__(self, runner=None):
        self._runner = runner
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stage31")
        self._lock = Lock()
        self._jobs: dict[str, dict] = {}
        # Credentials exist only in memory and the one child-process environment.
        # Never persist them in config.json or return them in API responses.
        self._credentials: dict[str, dict[str, str]] = {}

    def _select_keys(self, payload: dict, config: dict) -> dict:
        incoming = payload.get("api_keys", {})
        if not isinstance(incoming, dict) or any(
            name not in PROVIDER_ENV_KEYS or not isinstance(value, str) or
            len(value) > 4096 for name, value in incoming.items()
        ):
            raise Stage31Error("api_keys must contain only OpenAI/DeepSeek credential strings")
        needed = {config[role + "_provider"] for role in
                  ("analysis", "scenario", "teacher", "judge")}
        secrets = {PROVIDER_ENV_KEYS[name]: value.strip()
                   for name, value in incoming.items()
                   if name in needed and value.strip()}
        if self._runner is None and any(
            not (secrets.get(PROVIDER_ENV_KEYS[p]) or os.environ.get(PROVIDER_ENV_KEYS[p]))
            for p in needed
        ):
            raise Stage31Error("Missing API credential for a selected provider")
        return secrets

    def submit(self, payload: dict) -> dict:
        request = validate_request(payload)
        secrets = self._select_keys(payload, request)
        with self._lock:
            if len(self._jobs) >= MAX_JOBS:
                raise Stage31Error("Local Stage 3.1 job limit reached; restart the worker")
            if sum(row["status"] in ("queued", "running") for row in self._jobs.values()) >= 2:
                raise Stage31Error("Local Stage 3.1 worker is busy")
            temp = TemporaryDirectory(prefix="skill2lora-stage31-")
            root = Path(temp.name)
            (root / "SKILL.md").write_text(request.pop("source"), encoding="utf8")
            (root / "config.json").write_text(json.dumps(request), encoding="utf8")
            (root / "calls.json").write_text(json.dumps({"calls": 0, "reported_tokens": 0}), encoding="utf8")
            imported_plan = payload.get("existing_plan")
            plan_text = payload.get("existing_plan_text")
            if plan_text is not None:
                # Preserve exact original plan.json bytes on recovery, rather
                # than reserializing JSON and changing its provenance digest.
                if not isinstance(plan_text, str) or len(plan_text.encode("utf8")) > 180000:
                    temp.cleanup()
                    raise Stage31Error("Original plan.json text must be UTF-8 under 180KB")
                try:
                    original_plan = json.loads(plan_text)
                except (TypeError, ValueError):
                    temp.cleanup()
                    raise Stage31Error("Original plan.json text is not valid JSON")
                if (not isinstance(original_plan, dict) or
                        (imported_plan is not None and imported_plan != original_plan)):
                    temp.cleanup()
                    raise Stage31Error("Original plan file and selected plan object differ")
                imported_plan = original_plan
            if imported_plan is not None:
                try:
                    if (not isinstance(imported_plan, dict) or
                            len(json.dumps(imported_plan)) > 160000):
                        raise ValueError("Malformed or oversized existing_plan")
                    # Old jobs may have been exported with different whitespace.
                    # Trust the JSON structure only after exact skill/quote checks.
                    canonical_plan = (
                        json.dumps(imported_plan, ensure_ascii=False,
                                   sort_keys=True, indent=2) + "\n")
                    if plan_text is None:
                        plan_text = canonical_plan
                    else:
                        # Earlier UI exports lost the original JSON whitespace.
                        # If the canonical research writer recreates EXACTLY the
                        # archived draft digest, prefer its bytes. Never accept
                        # a plan merely because its contents seem similar.
                        prior_draft = payload.get("existing_dimensions_draft")
                        original_hash = (prior_draft.get("plan_sha256")
                                         if isinstance(prior_draft, dict) else None)
                        if (isinstance(original_hash, str)
                                and sha256(plan_text.encode("utf8")).hexdigest()
                                != original_hash
                                and sha256(canonical_plan.encode("utf8")).hexdigest()
                                == original_hash):
                            plan_text = canonical_plan
                    (root / "plan.json").write_text(plan_text, encoding="utf8")
                    from skill2lora.stage3_data import load_plan
                    load_plan(root / "plan.json", root / "SKILL.md")
                except (ValueError, TypeError, KeyError, OSError):
                    temp.cleanup()
                    raise Stage31Error(
                        "Imported plan failed skill/quote validation; use the exact original SKILL.md")
            imported_draft = payload.get("existing_dimensions_draft")
            if imported_draft is not None:
                if imported_plan is None:
                    temp.cleanup()
                    raise Stage31Error("Import the matching plan before a rejected dimensions draft")
                # Match the research pipeline's *decoded text* skill hash,
                # including Python's universal newline normalization.
                from skill2lora.stage3_data import sha_text
                expected_skill = sha_text((root / "SKILL.md").read_text(encoding="utf8"))
                expected_plan = sha256((root / "plan.json").read_bytes()).hexdigest()
                if (not isinstance(imported_draft, dict)
                        or len(json.dumps(imported_draft)) > 240000
                        or imported_draft.get("status") != "rejected_unverified"
                        or not isinstance(imported_draft.get("candidate"), dict)):
                    temp.cleanup()
                    raise Stage31Error(
                        "Rejected draft is not a valid unverified dimensions candidate")
                if imported_draft.get("skill_sha256") != expected_skill:
                    old_skill = imported_draft.get("skill_sha256")
                    temp.cleanup()
                    raise Stage31Error(
                        "Rejected draft SKILL.md hash differs from the selected skill "
                        f"(draft {str(old_skill)[:12]}, selected {expected_skill[:12]}). "
                        "Use the SKILL.md from the same original run.")
                if imported_draft.get("plan_sha256") != expected_plan:
                    old_plan = imported_draft.get("plan_sha256")
                    temp.cleanup()
                    raise Stage31Error(
                        "Rejected draft plan.json hash differs from the selected plan "
                        f"(draft {str(old_plan)[:12]}, selected {expected_plan[:12]}). "
                        "Use the exact original plan.json file from the draft's job; "
                        "different JSON formatting or a different run changes the hash.")
                draft_path = root / "dimensions.rejected-imported.json"
                draft_path.write_text(
                    json.dumps(imported_draft, ensure_ascii=False), encoding="utf8")
                request["repair_dimensions_draft"] = draft_path.name
                (root / "config.json").write_text(
                    json.dumps(request), encoding="utf8")
            job_id = uuid.uuid4().hex
            self._credentials[job_id] = secrets
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": "awaiting_plan_approval" if imported_plan is not None else "queued",
                "phase": "plan",
                "completed_phases": ["plan"] if imported_plan is not None else [],
                "created_at": datetime.now(timezone.utc).isoformat(),
                "source_sha256": sha256((root / "SKILL.md").read_bytes()).hexdigest(),
                "config": request, "temp": temp, "root": root,
                "error": None, "approvals": {}, "rows": None,
                "cancel_requested": False, "process": None,
            }
        if imported_plan is None:
            self._pool.submit(self._run, job_id, ("plan",))
        return self.status(job_id)

    def _job(self, job_id: str) -> dict:
        if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise Stage31Error("Invalid job ID")
        with self._lock:
            if job_id not in self._jobs:
                raise Stage31Error("Stage 3.1 job not found")
            return self._jobs[job_id]

    def _execute(self, job: dict, phase: str) -> None:
        root = job["root"]
        if self._runner is not None:
            self._runner(root, phase)
            return
        log = root / (phase + ".log")
        with log.open("w+", encoding="utf8") as output:
            with self._lock:
                if job["cancel_requested"]:
                    return
                # Selected BYOK credentials travel to the worker only through env,
                # never through command arguments or a file on disk.
                environment = os.environ.copy()
                # Only give the child credentials for providers actually used.
                for variable in PROVIDER_ENV_KEYS.values():
                    environment.pop(variable, None)
                required = {job["config"][role + "_provider"] for role in
                            ("analysis", "scenario", "teacher", "judge")}
                for provider in required:
                    variable = PROVIDER_ENV_KEYS[provider]
                    key = self._credentials.get(job["job_id"], {}).get(variable)
                    if key is None:
                        key = os.environ.get(variable)
                    if key:
                        environment[variable] = key
                process = subprocess.Popen(
                    [sys.executable, "-m", "skill2lora.platform.stage31_worker", str(root), phase],
                    stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                    env=environment,
                )
                job["process"] = process
            try:
                code = process.wait(timeout=1800)
            except subprocess.TimeoutExpired as exc:
                process.kill()
                process.wait()
                raise RuntimeError(f"Stage {phase} exceeded its 30-minute limit") from exc
            finally:
                with self._lock:
                    job["process"] = None
        if job["cancel_requested"]:
            return
        if code:
            if code < 0:
                raise RuntimeError(f"Stage {phase} worker terminated by signal {-code}")
            tail = log.read_text(encoding="utf8", errors="replace")[-450:]
            for secret in self._credentials.get(job["job_id"], {}).values():
                tail = tail.replace(secret, "[REDACTED]")
            raise RuntimeError(f"Stage {phase} worker exited {code}: {tail}")

    def _validate_outputs(self, job: dict, phase: str):
        from skill2lora import stage3_data, stage31_data
        root = job["root"]
        skill, plan, dims = root / "SKILL.md", root / "plan.json", root / "dimensions.json"
        if phase == "plan":
            stage3_data.load_plan(plan, skill)
        elif phase == "dimensions":
            stage31_data._load_dimensions(dims, skill, plan)
        elif phase == "screen":
            rows = [json.loads(line) for line in
                    (root / "screened.jsonl").read_text(encoding="utf8").splitlines() if line.strip()]
            if not rows or len(rows) != job["config"]["count"]:
                raise RuntimeError("Screening returned an incorrect number of candidates")
            for row in rows:
                if (not isinstance(row, dict) or not isinstance(row.get("id"), str) or
                    not isinstance(row.get("prompt"), str) or not isinstance(row.get("response"), str) or
                    not isinstance((row.get("verifier") or {}).get("passed"), bool) or
                    not isinstance((row.get("quality_screen") or {}).get("passed"), bool) or
                    (row.get("human_review") or {}).get("approved") is True):
                    raise RuntimeError("Malformed, unverified or prematurely approved candidate")
            stage31_data.audit(root / "screened.jsonl", dims)
            job["rows"] = rows

    def _run(self, job_id: str, phases: tuple[str, ...]):
        try:
            for phase in phases:
                with self._lock:
                    job = self._jobs[job_id]
                    if job["cancel_requested"]:
                        return
                    job.update(status="running", phase=phase)
                self._execute(job, phase)
                with self._lock:
                    if job["cancel_requested"]:
                        return
                self._validate_outputs(job, phase)
                with self._lock:
                    if job["cancel_requested"]:
                        return
                    job["completed_phases"].append(phase)
                    if phase == "plan":
                        job.update(status="awaiting_plan_approval")
                    elif phase == "dimensions":
                        job.update(status="awaiting_dimensions_approval")
                    elif phase == "scenarios":
                        job.update(status="awaiting_scenarios_approval")
                    elif phase == "screen":
                        job.update(status="completed")
                        self._credentials.pop(job_id, None)
            return
        except Exception as exc:
            with self._lock:
                job = self._jobs[job_id]
                if not job["cancel_requested"]:
                    detail = str(exc)
                    for secret in self._credentials.get(job_id, {}).values():
                        detail = detail.replace(secret, "[REDACTED]")
                    job.update(status="failed", error=detail[-550:])
                    self._credentials.pop(job_id, None)

    def status(self, job_id: str) -> dict:
        job = self._job(job_id)
        try:
            usage = json.loads((job["root"] / "calls.json").read_text(encoding="utf8"))
        except (OSError, json.JSONDecodeError):
            usage = {"calls": None, "reported_tokens": None}
        with self._lock:
            return {
                "job_id": job_id, "status": job["status"], "phase": job["phase"],
                "completed_phases": list(job["completed_phases"]),
                "source_sha256": job["source_sha256"],
                "teacher_model": job["config"]["teacher_model"],
                "judge_model": job["config"]["judge_model"],
                "analysis_model": job["config"]["analysis_model"],
                "scenario_model": job["config"]["scenario_model"],
                "providers": {role: job["config"][role + "_provider"]
                              for role in ("analysis", "scenario", "teacher", "judge")},
                "count": job["config"]["count"],
                "max_api_calls": job["config"]["max_api_calls"],
                "max_total_tokens": job["config"]["max_total_tokens"],
                "usage": usage, "created_at": job["created_at"],
                "error": job["error"],
            }

    def artifact(self, job_id: str, name: str) -> dict:
        if name not in ARTIFACTS:
            raise Stage31Error("Unknown artifact")
        job = self._job(job_id)
        required = {"plan": "plan", "dimensions": "dimensions",
                    "scenarios": "scenarios", "audit": "screen"}[name]
        with self._lock:
            if required not in job["completed_phases"]:
                raise Stage31Error("Artifact is not yet ready")
        path = job["root"] / ARTIFACTS[name]
        content = path.read_text(encoding="utf8")
        value = ([json.loads(line) for line in content.splitlines() if line.strip()]
                 if name == "scenarios" else json.loads(content))
        return {"job_id": job_id, "name": name, "sha256": sha256(path.read_bytes()).hexdigest(),
                "data": value}

    def approve(self, job_id: str, body: dict) -> dict:
        if not isinstance(body, dict) or body.get("confirm") is not True:
            raise Stage31Error("Approval requires confirm: true")
        phase = body.get("phase")
        expected = body.get("sha256")
        if phase not in ("plan", "dimensions", "scenarios") or not isinstance(expected, str):
            raise Stage31Error("Phase and SHA-256 are required")
        required = "awaiting_" + phase + "_approval"
        job = self._job(job_id)
        with self._lock:
            if job["status"] != required:
                raise Stage31Error("Approval is not available in the current state")
            path = job["root"] / ARTIFACTS[phase]
            actual = sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise Stage31Error("Approval hash mismatch; reload and review the artifact")
            job["approvals"][phase] = {"sha256": actual,
                                        "at": datetime.now(timezone.utc).isoformat()}
            (job["root"] / "approvals.json").write_text(json.dumps(job["approvals"]), encoding="utf8")
            job.update(status="queued")
        phases = (("dimensions",) if phase == "plan" else
                  ("scenarios",) if phase == "dimensions" else PHASES[3:])
        self._pool.submit(self._run, job_id, phases)
        return self.status(job_id)

    def retry(self, job_id: str, body: dict) -> dict:
        """Explicitly retry only a failed plan/dimensions phase.

        Paid calls are never retried by the worker without a fresh user action.
        Prior plan approval is preserved when retrying dimensions. Because
        credentials are discarded on failure, BYOK keys must be reentered or
        available from the local server environment.
        """
        if not isinstance(body, dict) or body.get("acknowledge_api_billing") is not True:
            raise Stage31Error("Retry requires explicit API billing acknowledgement")
        job = self._job(job_id)
        with self._lock:
            if job["status"] != "failed" or job["phase"] not in ("plan", "dimensions"):
                raise Stage31Error("Only a failed plan or dimensions phase may be retried")
            phase = job["phase"]
            if phase == "dimensions" and "plan" not in job["completed_phases"]:
                raise Stage31Error("No validated plan to preserve")
            if (job["root"] / ARTIFACTS[phase]).exists():
                raise Stage31Error("Validated artifact already exists; cannot overwrite it")
            changes = {}
            for key in ("analysis_provider", "analysis_model", "reasoning_effort",
                        "analysis_max_output_tokens"):
                if key in body:
                    changes[key] = body[key]
            payload = {**job["config"], **changes,
                       "source": (job["root"] / "SKILL.md").read_text(encoding="utf8"),
                       "acknowledge_api_billing": True}
            new_config = validate_request(payload)
            secrets = self._select_keys(body, new_config)
            new_config.pop("source")
            use_draft = body.get("repair_rejected_draft", True)
            if not isinstance(use_draft, bool):
                raise Stage31Error("repair_rejected_draft must be a boolean")
            if phase == "dimensions" and use_draft:
                # Always use the most recently rejected local candidate;
                # no arbitrary filenames or client-provided paths.
                rejected = sorted(
                    job["root"].glob("dimensions.rejected-*.json"),
                    key=lambda f: (f.stat().st_mtime_ns, f.name),
                )
                if rejected:
                    new_config["repair_dimensions_draft"] = rejected[-1].name
            else:
                new_config.pop("repair_dimensions_draft", None)
            # Preserve previous call/token accounting and all approved artifacts.
            (job["root"] / "config.json").write_text(
                json.dumps(new_config), encoding="utf8")
            job["config"] = new_config
            self._credentials[job_id] = secrets
            job.update(status="queued", error=None, cancel_requested=False)
        self._pool.submit(self._run, job_id, (phase,))
        return self.status(job_id)

    def cancel(self, job_id: str) -> dict:
        job = self._job(job_id)
        with self._lock:
            if job["status"] in ("completed", "failed", "cancelled"):
                raise Stage31Error("Job has already ended")
            job["cancel_requested"] = True
            job["status"] = "cancelled"
            self._credentials.pop(job_id, None)
            child = job.get("process")
            if child is not None and child.poll() is None:
                child.terminate()
        return self.status(job_id)

    def candidates(self, job_id: str) -> dict:
        job = self._job(job_id)
        with self._lock:
            if job["status"] != "completed":
                raise Stage31Error("Screened data is not yet ready")
            return {"job_id": job_id, "label_status": "screened_not_human_approved",
                    "rows": list(job["rows"])}

    def shutdown(self):
        self._pool.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            for job in self._jobs.values():
                job["temp"].cleanup()
            self._credentials.clear()


STAGE31_MANAGER = Stage31Jobs()
