"""Bounded, gated localhost Stage 3.1 compilation jobs.

The source, paths, model names and trusted phases are resolved on the server.
No browser-provided paths, shell snippets or teacher-generated commands execute.
Production-local jobs and their provenance are stored in private directories.
Credentials are never stored. Resuming requires new billing authorization.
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
from tempfile import TemporaryDirectory, mkdtemp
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
    max_output = payload.get("max_output_tokens", 5000)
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
    """Single-worker localhost manager with private, resumable run manifests.

    The real server defaults to ~/.skill2lora/stage31-jobs. The injected fake
    test runner retains ephemeral behavior unless an explicit storage_dir is
    supplied. Stored jobs never contain API credentials.
    """

    def __init__(self, runner=None, storage_dir=None):
        self._runner = runner
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stage31")
        self._lock = Lock()
        self._jobs: dict[str, dict] = {}
        # Credentials exist only in memory and the one child-process environment.
        self._credentials: dict[str, dict[str, str]] = {}
        self._storage = (Path(storage_dir).expanduser() if storage_dir is not None
                         else (Path(os.environ.get("SKILL2LORA_STAGE31_RUNS_DIR",
                                                   "~/.skill2lora/stage31-jobs")).expanduser()
                               if runner is None else None))
        if self._storage is not None:
            if self._storage.is_symlink():
                raise Stage31Error("Stage 3.1 storage path must not be a symlink")
            self._storage.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(self._storage, 0o700)
            self._restore_jobs()

    @staticmethod
    def _write_private(path: Path, data: dict) -> None:
        """Atomic, owner-readable-only manifest write; never stores credentials."""
        target = path.with_name(path.name + ".tmp")
        fd = os.open(target, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf8") as stream:
            json.dump(data, stream, ensure_ascii=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(target, path)
        os.chmod(path, 0o600)

    def _persist(self, job: dict) -> None:
        if self._storage is None:
            return
        payload = {field: job[field] for field in (
            "job_id", "status", "phase", "completed_phases", "created_at",
            "source_sha256", "config", "error", "approvals")}
        payload["schema_version"] = 1
        self._write_private(job["root"] / "manifest.json", payload)

    def _restore_jobs(self) -> None:
        """Do not restart paid work when recovering a previous server process."""
        for root in sorted(self._storage.glob("*")):
            if not root.is_dir() or root.is_symlink() or not re.fullmatch(
                    r"[0-9a-f]{32}", root.name):
                continue
            try:
                data = json.loads((root / "manifest.json").read_text(encoding="utf8"))
                if (data.get("schema_version") != 1 or data.get("job_id") != root.name
                        or data.get("status") not in (
                            "queued", "running", "failed", "interrupted", "cancelled",
                            "completed", "awaiting_plan_approval",
                            "awaiting_dimensions_approval", "awaiting_scenarios_approval")
                        or data.get("phase") not in PHASES
                        or not isinstance(data.get("config"), dict)
                        or not isinstance(data.get("completed_phases"), list)
                        or data["completed_phases"] !=
                            list(PHASES[:len(data["completed_phases"])])):
                    continue
                job = {**data, "root": root, "temp": None,
                       "cancel_requested": False, "process": None, "rows": None}
                if job["status"] in ("running", "queued"):
                    job["status"] = "interrupted"
                    job["error"] = ("Previous server stopped before this phase completed. "
                                    "Resume only after confirming no old worker is active.")
                    self._persist(job)
                if job["status"] == "completed":
                    try:
                        self._validate_outputs(job, "screen")
                    except (OSError, ValueError, KeyError, TypeError):
                        job["status"] = "interrupted"
                        job["error"] = "Saved screen artifact could not be verified"
                        self._persist(job)
                self._jobs[job["job_id"]] = job
            except (OSError, ValueError, KeyError, TypeError):
                # Corrupt manifests are not promoted into runnable jobs.
                continue

    def _validate_recovery(self, job: dict) -> None:
        """Fail closed on altered source, config, approvals, or call ledger."""
        from skill2lora import stage3_data, stage31_data
        root = job["root"]
        try:
            if sha256((root / "SKILL.md").read_bytes()).hexdigest() != job["source_sha256"]:
                raise Stage31Error("Source hash mismatch; cannot resume")
            on_disk = json.loads((root / "config.json").read_text(encoding="utf8"))
            if on_disk != job["config"]:
                raise Stage31Error("Run configuration changed; cannot resume")
            ledger = json.loads((root / "calls.json").read_text(encoding="utf8"))
            if any(not isinstance(ledger.get(k), int) or ledger[k] < 0
                   for k in ("calls", "reported_tokens")):
                raise Stage31Error("Invalid saved call ledger")
            if (ledger["calls"] > job["config"]["max_api_calls"] or
                ledger["reported_tokens"] > job["config"]["max_total_tokens"]):
                raise Stage31Error("Existing usage exceeds the run budget")
            approved = job["approvals"]
            if not isinstance(approved, dict):
                raise Stage31Error("Malformed saved approvals")
            for phase in ("plan", "dimensions", "scenarios"):
                if phase not in approved:
                    continue
                if phase not in job["completed_phases"]:
                    raise Stage31Error("Approval references an unfinished phase")
                artifact = root / ARTIFACTS[phase]
                if sha256(artifact.read_bytes()).hexdigest() != approved[phase]["sha256"]:
                    raise Stage31Error(f"{phase} approval hash mismatch; cannot resume")
            if "plan" in job["completed_phases"]:
                stage3_data.load_plan(root / "plan.json", root / "SKILL.md")
            if "dimensions" in job["completed_phases"]:
                stage31_data._load_dimensions(root / "dimensions.json",
                                               root / "SKILL.md", root / "plan.json")
            if "scenarios" in job["completed_phases"]:
                dims, plan = stage31_data._load_dimensions(
                    root / "dimensions.json", root / "SKILL.md", root / "plan.json")
                dims["_file_hash"] = sha256((root / "dimensions.json").read_bytes()).hexdigest()
                rows, _ = stage31_data._read_cases(root / "scenarios.jsonl", dims, plan)
                if len(rows) != job["config"]["count"]:
                    raise Stage31Error("Approved scenario set is incomplete")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if isinstance(exc, Stage31Error):
                raise
            raise Stage31Error(f"Saved run cannot be verified: {exc}") from None

    def resume(self, job_id: str, body: dict) -> dict:
        """Explicit authorization for the remaining work; never reset usage."""
        if not isinstance(body, dict) or body.get("acknowledge_api_billing") is not True:
            raise Stage31Error("Renewed API billing authorization is required to resume")
        job = self._job(job_id)
        with self._lock:
            if job["status"] not in (
                "failed", "interrupted", "awaiting_plan_approval",
                "awaiting_dimensions_approval", "awaiting_scenarios_approval"):
                raise Stage31Error("This job cannot be resumed in its current state")
            if body.get("source_sha256") != job["source_sha256"]:
                raise Stage31Error("Provide the matching original source SHA-256 to resume")
            self._validate_recovery(job)
            creds = self._select_keys(body, job["config"])
            # Do not modify job state or add keys until all preconditions pass.
            phases_to_run = None
            finished_phase = None
            if not job["status"].startswith("awaiting_"):
                next_index = len(job["completed_phases"])
                if next_index >= len(PHASES):
                    raise Stage31Error("No unfinished phase to resume")
                next_phase = PHASES[next_index]
                required_approval = ("plan" if next_phase == "dimensions" else
                                     "dimensions" if next_phase == "scenarios" else
                                     "scenarios" if next_index >= 3 else None)
                if required_approval and required_approval not in job["approvals"]:
                    raise Stage31Error(f"Missing {required_approval} approval for recovery")
                if next_phase in ("plan", "dimensions", "screen"):
                    candidate = (job["root"] / ARTIFACTS[next_phase] if
                                 next_phase in ARTIFACTS else job["root"] / "screened.jsonl")
                    if candidate.exists():
                        try:
                            self._validate_outputs(job, next_phase)
                            if next_phase == "screen":
                                audit = job["root"] / "audit.json"
                                if audit.exists():
                                    if not isinstance(json.loads(audit.read_text()), dict):
                                        raise ValueError("Malformed audit artifact")
                                else:
                                    from skill2lora import stage31_data
                                    stage31_data.audit(job["root"] / "screened.jsonl",
                                                       job["root"] / "dimensions.json",
                                                       out=audit)
                        except (OSError, ValueError, KeyError, TypeError):
                            raise Stage31Error(
                                f"Existing invalid {next_phase} artifact needs manual review")
                        finished_phase = next_phase
                if finished_phase is None:
                    phases_to_run = ((next_phase,) if next_index < 3
                                     else tuple(PHASES[next_index:]))
            self._credentials[job_id] = creds
            job["error"] = None
            if finished_phase is not None:
                job["completed_phases"].append(finished_phase)
                job.update(status=("completed" if finished_phase == "screen"
                                   else f"awaiting_{finished_phase}_approval"),
                           phase=finished_phase)
                if finished_phase == "screen":
                    self._credentials.pop(job_id, None)
            elif phases_to_run is not None:
                job.update(status="queued", phase=phases_to_run[0],
                           cancel_requested=False)
            self._persist(job)
            if phases_to_run is not None:
                self._pool.submit(self._run, job_id, phases_to_run)
        return self.status(job_id)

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
            if sum(row["status"] in ("queued", "running") for row in self._jobs.values()) >= MAX_JOBS:
                raise Stage31Error("Local Stage 3.1 active job limit reached")
            if sum(row["status"] in ("queued", "running") for row in self._jobs.values()) >= 2:
                raise Stage31Error("Local Stage 3.1 worker is busy")
            job_id = uuid.uuid4().hex
            temp = (TemporaryDirectory(prefix="skill2lora-stage31-")
                    if self._storage is None else None)
            root = (Path(temp.name) if temp is not None else self._storage / job_id)
            if temp is None:
                root.mkdir(mode=0o700)
                os.chmod(root, 0o700)
            (root / "SKILL.md").write_text(request.pop("source"), encoding="utf8")
            (root / "config.json").write_text(json.dumps(request), encoding="utf8")
            (root / "calls.json").write_text(json.dumps({"calls": 0, "reported_tokens": 0}), encoding="utf8")
            # Optional free reuse of a source-validated approved plan. No
            # rejected-draft imports, digest workarounds or repair state.
            plan_text = payload.get("existing_plan_text")
            if plan_text is not None:
                try:
                    if (not isinstance(plan_text, str) or not plan_text.strip()
                            or len(plan_text.encode("utf8")) > 180000):
                        raise ValueError("Saved plan must be UTF-8 JSON under 180KB")
                    plan_object = json.loads(plan_text)
                    if not isinstance(plan_object, dict):
                        raise ValueError("Saved plan must be a JSON object")
                    (root / "plan.json").write_text(plan_text, encoding="utf8")
                    from skill2lora.stage3_data import load_plan
                    load_plan(root / "plan.json", root / "SKILL.md")
                except (ValueError, TypeError, KeyError, OSError):
                    if temp is not None:
                        temp.cleanup()
                    raise Stage31Error(
                        "Saved plan does not match the selected SKILL.md or is invalid")
            self._credentials[job_id] = secrets
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": "awaiting_plan_approval" if plan_text is not None else "queued",
                "phase": "plan",
                "completed_phases": ["plan"] if plan_text is not None else [],
                "created_at": datetime.now(timezone.utc).isoformat(),
                "source_sha256": sha256((root / "SKILL.md").read_bytes()).hexdigest(),
                "config": request, "temp": temp, "root": root,
                "error": None, "approvals": {}, "rows": None,
                "cancel_requested": False, "process": None,
            }
            self._persist(self._jobs[job_id])
        if plan_text is None:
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
                    self._persist(job)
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
                    self._persist(job)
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
                    self._persist(job)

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
                "resumable": job["status"] in ("failed", "interrupted") or (
                    job["status"].startswith("awaiting_") and
                    job_id not in self._credentials),
                "accepted_scenarios": (
                    sum(1 for line in (job["root"] / "scenarios.jsonl").read_text(
                        encoding="utf8").splitlines() if line.strip())
                    if (job["root"] / "scenarios.jsonl").exists() else 0),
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
            # A restored job has no in-memory billing authorization, even if
            # credentials are available as server environment variables.
            if job_id not in self._credentials:
                raise Stage31Error("Reauthorize billing using Resume before approving")
            job["approvals"][phase] = {"sha256": actual,
                                        "at": datetime.now(timezone.utc).isoformat()}
            self._write_private(job["root"] / "approvals.json", job["approvals"])
            job.update(status="queued")
            self._persist(job)
        phases = (("dimensions",) if phase == "plan" else
                  ("scenarios",) if phase == "dimensions" else PHASES[3:])
        self._pool.submit(self._run, job_id, phases)
        return self.status(job_id)

    def edit_dimensions(self, job_id: str, body: dict) -> dict:
        """Review-stage JSON edits only; source quotes and provenance are server-owned."""
        from skill2lora import stage3_data, stage31_data
        if not isinstance(body, dict) or not isinstance(body.get("sha256"), str):
            raise Stage31Error("Current dimensions SHA-256 is required")
        candidate = body.get("data")
        if not isinstance(candidate, dict):
            raise Stage31Error("Edited dimensions must be a JSON object")
        if len(json.dumps(candidate, ensure_ascii=False)) > 160000:
            raise Stage31Error("Edited dimensions are too large")
        job = self._job(job_id)
        with self._lock:
            if job["status"] != "awaiting_dimensions_approval":
                raise Stage31Error("Dimensions may only be edited at their review gate")
            root = job["root"]
            path = root / "dimensions.json"
            if sha256(path.read_bytes()).hexdigest() != body["sha256"]:
                raise Stage31Error("Dimensions changed; reload before editing")
            original = json.loads(path.read_text(encoding="utf8"))
            plan = stage3_data.load_plan(root / "plan.json", root / "SKILL.md")
            # Ignore all client-provided provenance, generated quotes, and
            # review fields. Accept only the three human-editable structures.
            edited = {key: candidate.get(key) for key in
                      ("dimensions", "universal_requirements", "coverage_risks")}
            try:
                stage31_data.assign_dimension_ids(edited)
                stage31_data.ground_dimension_quotes(edited, plan)
                stage31_data.validate_dimensions(
                    edited, stage3_data.read_skill(root / "SKILL.md"), plan)
            except (ValueError, TypeError, KeyError) as exc:
                raise Stage31Error(f"Edited dimensions failed structural validation: {exc}") from None
            original.update(edited)
            original["review_warnings"] = stage31_data.dimension_warnings(edited)
            original["human_edited"] = True
            original["status"] = "teacher_proposal_not_human_approved"
            # Atomic replacement and SHA-bound approvals prevent approving a
            # stale version. Nothing else changes until explicit approval.
            staged = root / "dimensions.edit.tmp"
            staged.write_text(
                json.dumps(original, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                encoding="utf8")
            staged.replace(path)
            self._persist(job)
        return self.artifact(job_id, "dimensions")

    def cancel(self, job_id: str) -> dict:
        job = self._job(job_id)
        with self._lock:
            if job["status"] in ("completed", "failed", "cancelled"):
                raise Stage31Error("Job has already ended")
            job["cancel_requested"] = True
            job["status"] = "cancelled"
            self._credentials.pop(job_id, None)
            self._persist(job)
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
                if job["temp"] is not None:
                    job["temp"].cleanup()
            self._credentials.clear()


STAGE31_MANAGER = Stage31Jobs()
