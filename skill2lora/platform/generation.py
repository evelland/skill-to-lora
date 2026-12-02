"""Bounded localhost teacher-generation jobs backed by the existing core.distill.

This is an in-process development adapter, not a durable public job service.
No arbitrary shell commands, filesystem paths, or user-supplied code are executed.
Stage 3.1 verification is not included in this adapter.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import json
import uuid

from .contracts import SpecRequest

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_PROMPTS = 64
MAX_PROMPT_CHARS = 5_000
MAX_PROMPT_TOTAL_CHARS = 100_000
MAX_JOBS = 12
MAX_PENDING_JOBS = 2
ALLOWED_DEVICES = {"auto", "mps", "cpu", "cuda"}


class JobError(ValueError):
    """Invalid request or missing job."""


def validate_generation(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise JobError("Expected a JSON object")
    req = SpecRequest(source=payload.get("source", ""),
                      kind=payload.get("kind", "skill"), method="lora")
    if req.kind != "skill":
        raise JobError("Teacher distillation currently requires a SKILL.md input")
    prompts = payload.get("prompts")
    if not isinstance(prompts, list) or not (1 <= len(prompts) <= MAX_PROMPTS):
        raise JobError("Provide 1–64 prompt records")
    seen, clean, total_chars = set(), [], 0
    for idx, row in enumerate(prompts):
        if not isinstance(row, dict) or not isinstance(row.get("prompt"), str):
            raise JobError(f"Prompt {idx + 1} requires a prompt string")
        prompt = row["prompt"]
        if not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
            raise JobError(f"Prompt {idx + 1} must be 1–5,000 characters")
        id_value = row.get("id", f"candidate-{idx + 1}")
        if not isinstance(id_value, str) or not id_value.strip() or len(id_value) > 100:
            raise JobError(f"Prompt {idx + 1} has an invalid ID")
        if id_value in seen:
            raise JobError("Duplicate prompt IDs")
        seen.add(id_value)
        total_chars += len(prompt)
        clean.append({"id": id_value, "prompt": prompt})
    if total_chars > MAX_PROMPT_TOTAL_CHARS:
        raise JobError("Combined prompts exceed 100,000 characters")
    model = payload.get("model", DEFAULT_MODEL)
    if not isinstance(model, str) or not (1 <= len(model) <= 200) or any(c.isspace() for c in model):
        raise JobError("Invalid model identifier")
    device = payload.get("device", "cpu")
    if device not in ALLOWED_DEVICES:
        raise JobError("Device must be auto, mps, cuda, or cpu")
    tokens = payload.get("max_new_tokens", 256)
    if isinstance(tokens, bool) or not isinstance(tokens, int) or not (16 <= tokens <= 512):
        raise JobError("max_new_tokens must be between 16 and 512")
    return {"source": req.source, "prompts": clean, "model": model,
            "device": device, "max_new_tokens": tokens}


class GenerationJobs:
    """Single-worker, memory-only jobs; clients poll for completion."""

    def __init__(self, distill_fn=None):
        self._distill_fn = distill_fn
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="skill2lora-generation")
        self._lock = Lock()
        self._jobs: dict[str, dict] = {}

    def submit(self, payload: dict) -> dict:
        request = validate_generation(payload)
        with self._lock:
            active = sum(job["status"] in ("queued", "running") for job in self._jobs.values())
            if active >= MAX_PENDING_JOBS:
                raise JobError("Local worker is busy; try again after a job finishes")
            if len(self._jobs) >= MAX_JOBS:
                for key in list(self._jobs):
                    if self._jobs[key]["status"] in ("completed", "failed"):
                        del self._jobs[key]
                        break
                if len(self._jobs) >= MAX_JOBS:
                    raise JobError("Local job limit reached; restart the preview server")
            job_id = uuid.uuid4().hex
            job = {"job_id": job_id, "status": "queued", "count": len(request["prompts"]),
                   "skill_sha256": sha256(request["source"].encode("utf-8")).hexdigest(),
                   "model": request["model"], "backend": "legacy_teacher_distill",
                   "created_at": datetime.now(timezone.utc).isoformat(), "error": None,
                   "rows": None}
            self._jobs[job_id] = job
        self._executor.submit(self._run, job_id, request)
        return self.status(job_id)

    def _run(self, job_id: str, request: dict):
        with self._lock:
            self._jobs[job_id]["status"] = "running"
        try:
            with TemporaryDirectory(prefix="skill2lora-gen-") as root:
                folder = Path(root)
                skill_path = folder / "SKILL.md"
                prompt_path = folder / "prompts.jsonl"
                output_path = folder / "unverified.jsonl"
                skill_path.write_text(request["source"], encoding="utf-8")
                prompt_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                               for row in request["prompts"]), encoding="utf-8")
                if self._distill_fn is not None:
                    # Tests inject a fake teacher and don't need heavyweight ML deps.
                    self._distill_fn(str(prompt_path), str(skill_path), request["model"],
                                     str(output_path), request["device"], request["max_new_tokens"])
                else:
                    # A native MPS/Metal NSException aborts Python without raising a
                    # catchable exception. Isolate model execution in a child process.
                    work = folder / "request.json"
                    work.write_text(json.dumps({
                        "prompts": str(prompt_path), "skill_file": str(skill_path),
                        "output": str(output_path), "model": request["model"],
                        "device": request["device"],
                        "max_new_tokens": request["max_new_tokens"]
                    }), encoding="utf-8")
                    log_path = folder / "worker.log"
                    try:
                        with log_path.open("w+", encoding="utf-8") as logfile:
                            result = subprocess.run(
                                [sys.executable, "-m", "skill2lora.platform.worker", str(work)],
                                stdin=subprocess.DEVNULL, stdout=logfile,
                                stderr=subprocess.STDOUT, timeout=3600, check=False)
                    except subprocess.TimeoutExpired as error:
                        raise RuntimeError("Model worker exceeded 60 minutes") from error
                    if result.returncode != 0:
                        if result.returncode < 0:
                            raise RuntimeError(
                                f"Model worker terminated by signal {-result.returncode}. "
                                "If using MPS, retry with CPU; check macOS/PyTorch compatibility."
                            )
                        log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-240:]
                        raise RuntimeError(
                            f"Model worker exited with code {result.returncode}: {log_tail}"
                        )
                rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()
                        if line.strip()]
            if len(rows) != len(request["prompts"]):
                raise ValueError("Teacher returned a different number of records")
            for i, row in enumerate(rows):
                if (not isinstance(row, dict) or row.get("id") != request["prompts"][i]["id"]
                    or row.get("prompt") != request["prompts"][i]["prompt"]
                    or not isinstance(row.get("response"), str) or not row["response"].strip()):
                    raise ValueError(f"Teacher output {i + 1} is malformed")
                row["label_status"] = "proposed_unverified"
                row["skill_sha256"] = self._jobs[job_id]["skill_sha256"]
                row["label_model"] = request["model"]
                # Do not fabricate verifier.passed; Stage 3.1 verifier is not yet imported.
            with self._lock:
                self._jobs[job_id].update(status="completed", rows=rows)
        except Exception as exc:
            with self._lock:
                self._jobs[job_id].update(status="failed", error=str(exc)[:350], rows=None)

    def _get(self, job_id: str) -> dict:
        if not isinstance(job_id, str) or len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
            raise JobError("Invalid job ID")
        with self._lock:
            if job_id not in self._jobs:
                raise JobError("Job not found")
            return dict(self._jobs[job_id])

    def status(self, job_id: str) -> dict:
        row = self._get(job_id)
        return {key: row[key] for key in ("job_id", "status", "count", "skill_sha256",
                                           "model", "backend", "created_at", "error")}

    def candidates(self, job_id: str) -> dict:
        row = self._get(job_id)
        if row["status"] != "completed":
            raise JobError("Job is not completed")
        return {"job_id": job_id, "backend": row["backend"],
                "label_status": "proposed_unverified", "rows": row["rows"]}

    def shutdown(self):
        self._executor.shutdown(wait=True, cancel_futures=True)


JOB_MANAGER = GenerationJobs()
