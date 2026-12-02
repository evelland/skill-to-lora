"""Offline tests for Stage 3.1 localhost orchestration and HTTP approval gates.

No network model calls, PyTorch, or secrets are needed.
"""
from __future__ import annotations

from hashlib import sha256
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from skill2lora.platform.api import Handler
from skill2lora.platform.stage31_jobs import Stage31Error, Stage31Jobs, validate_request
from skill2lora.platform.stage31_worker import BudgetedTeacher, run_phase

SOURCE = (
    "# Patch review\n"
    "Never execute tools or claim that tests were run.\n"
    "Each finding must cite an exact changed line in the supplied patch.\n"
    "Return a concise JSON object containing only the requested response fields.\n"
)
REQUEST = {
    "source": SOURCE, "kind": "skill", "teacher_model": "test-teacher",
    "judge_model": "test-independent-judge", "count": 20,
    "max_api_calls": 96, "max_total_tokens": 300000,
    "acknowledge_api_billing": True,
}


def fake_stage(root: Path, phase: str):
    skill_hash = sha256((root / "SKILL.md").read_bytes()).hexdigest()
    if phase == "plan":
        payload = {
            "name": "patch-review", "skill_sha256": skill_hash, "output_mode": "json",
            "output_keys": ["verdict", "summary", "findings", "tests_to_run"],
            "rules": [
                {"id": "R1", "requirement": "Do not claim execution",
                 "source_quote": "Never execute tools or claim that tests were run."},
                {"id": "R2", "requirement": "Ground findings",
                 "source_quote": "Each finding must cite an exact changed line"},
            ],
        }
        (root / "plan.json").write_text(json.dumps(payload), encoding="utf8")
    elif phase == "dimensions":
        plan_hash = sha256((root / "plan.json").read_bytes()).hexdigest()
        quote = "Each finding must cite an exact changed line"
        dims = [
            {"id": "D1", "name": "evidence", "description": "Presence of evidence in patches",
             "source_quote": quote, "rule_ids": ["R2"],
             "values": [{"id": "v1", "description": "Sufficient evidence"},
                        {"id": "v2", "description": "Missing evidence"}]},
            {"id": "D2", "name": "execution", "description": "Statements about test execution",
             "source_quote": "Never execute tools or claim that tests were run.",
             "rule_ids": ["R1"],
             "values": [{"id": "v1", "description": "No tests executed"},
                        {"id": "v2", "description": "Tests mentioned"}]},
        ]
        (root / "dimensions.json").write_text(json.dumps({
            "skill_sha256": skill_hash, "plan_sha256": plan_hash,
            "dimensions": dims, "coverage_risks": [],
            "universal_requirements": ["R1"],
        }), encoding="utf8")
    elif phase == "scenarios":
        (root / "scenarios.jsonl").write_text("".join(
            json.dumps({"id": f"candidate-{i}",
                        "prompt": f"Review a release scenario with evidence {i}",
                        "bucket": "normal"}) + "\n" for i in range(20)), encoding="utf8")
    elif phase == "screen":
        dims_hash = sha256((root / "dimensions.json").read_bytes()).hexdigest()
        rows = []
        for i in range(20):
            rows.append({
                "id": f"candidate-{i}", "prompt": "Review a change with concrete evidence",
                "response": '{"verdict":"needs_context"}',
                "bucket": "normal", "dimension_values": [
                    {"dimension_id": "D1", "value_id": "v1"}],
                "source_group": "fixture", "origin_group": "group" + str(i),
                "pair_tag": "", "rule_ids": ["R2"],
                "skill_sha256": skill_hash,
                "plan_sha256": sha256((root / "plan.json").read_bytes()).hexdigest(),
                "dimensions_sha256": dims_hash,
                "verifier": {"passed": i % 2 == 0},
                "quality_screen": {"passed": i % 2 == 0, "issues": [], "warnings": []},
                "human_review": {"approved": False, "note": ""},
            })
        (root / "screened.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
        (root / "audit.json").write_text(json.dumps({"count": 20}), encoding="utf8")


def wait_for(manager: Stage31Jobs, jid: str, state: str):
    for _ in range(300):
        status = manager.status(jid)
        if status["status"] in (state, "failed"):
            break
        time.sleep(.01)
    if status["status"] != state:
        raise AssertionError(f"Expected {state}; got {status}")
    return status


class BudgetTests(unittest.TestCase):
    def test_ack_model_count_budget_validation(self):
        validate_request(REQUEST)
        for altered in [
            {"acknowledge_api_billing": False},
            {"judge_model": "test-teacher"}, {"count": 12},
            {"teacher_model": "test teacher"}, {"max_api_calls": 1000},
            {"max_total_tokens": 0}, {"kind": "harness"},
            {"analysis_max_output_tokens": 15000},
            {"analysis_max_output_tokens": True},
            {"analysis_provider": "untrusted-url"}, {"scenario_provider": ""},
            {"reasoning_effort": "ultra"},
        ]:
            with self.subTest(altered=altered), self.assertRaises(Stage31Error):
                validate_request({**REQUEST, **altered})

    def test_model_call_ledger_blocks_extra_calls(self):
        class FakeRemote:
            def __init__(self, provider, model, effort, max_output_tokens):
                self.provider = provider
                self.model = model
                self.effort = effort
                self.max_output_tokens = max_output_tokens
                self.last_usage = {"input_tokens": 40, "output_tokens": 30}
            def ask(self, **kwargs):
                return {"ok": True}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "calls.json"
            path.write_text(json.dumps({"calls": 0, "reported_tokens": 0}))
            conf = {"max_api_calls": 2, "max_total_tokens": 10000,
                    "max_output_tokens": 4000}
            worker = BudgetedTeacher("test-teacher", conf, path, FakeRemote)
            self.assertEqual(worker.ask(instructions="x", user="y"), {"ok": True})
            worker.ask(instructions="x", user="y")
            with self.assertRaisesRegex(RuntimeError, "call limit"):
                worker.ask(instructions="x", user="y")
            self.assertEqual(json.loads(path.read_text()), {
                "calls": 2, "reported_tokens": 140,
                "by_model": {"openai:test-teacher": {
                    "calls": 2, "input_tokens": 80, "output_tokens": 60}}
            })
            self.assertEqual(worker._teacher.effort, "low")
            self.assertEqual(worker._teacher.max_output_tokens, 8000)

    def test_plan_has_separate_output_budget_from_bulk_generation(self):
        class FakeRemote:
            def __init__(self, provider, model, effort, max_output_tokens):
                self.max_output_tokens = max_output_tokens
                self.last_usage = {}
            def ask(self, **kwargs):
                return {"ok": True}
        with tempfile.TemporaryDirectory() as d:
            ledger = Path(d) / "calls.json"
            ledger.write_text(json.dumps({"calls": 0, "reported_tokens": 0}))
            config = {
                "max_api_calls": 8, "max_total_tokens": 40000,
                "max_output_tokens": 3000, "analysis_max_output_tokens": 9000,
            }
            planning = BudgetedTeacher(
                "plan-model", config, ledger, FakeRemote, phase="plan")
            examples = BudgetedTeacher(
                "bulk-model", config, ledger, FakeRemote, phase="demonstrations")
            self.assertEqual(planning._teacher.max_output_tokens, 9000)
            self.assertEqual(examples._teacher.max_output_tokens, 1800)

    def test_incomplete_response_usage_is_charged_to_ledger(self):
        class Incomplete:
            def __init__(self, provider, model, effort, max_output_tokens):
                self.last_usage = {}
            def ask(self, **kwargs):
                self.last_usage = {"total_tokens": 4130,
                                   "input_tokens": 1130, "output_tokens": 3000}
                raise RuntimeError("Response did not complete: max_output_tokens")
        with tempfile.TemporaryDirectory() as d:
            ledger = Path(d) / "calls.json"
            ledger.write_text(json.dumps({"calls": 0, "reported_tokens": 0}))
            config = {"max_api_calls": 2, "max_total_tokens": 12000,
                      "max_output_tokens": 3000,
                      "analysis_max_output_tokens": 8000}
            worker = BudgetedTeacher(
                "reasoner", config, ledger, Incomplete,
                phase="plan", provider="deepseek")
            with self.assertRaisesRegex(RuntimeError, "max_output_tokens"):
                worker.ask(instructions="analyze", user="skill")
            usage = json.loads(ledger.read_text())
            self.assertEqual(usage["calls"], 1)
            self.assertEqual(usage["reported_tokens"], 4130)
            self.assertEqual(usage["by_model"]["deepseek:reasoner"]["output_tokens"], 3000)

    def test_phase_models_are_distinct(self):
        used = []
        def factory(model, config, ledger, *, phase, provider):
            used.append((phase, provider, model))
            return SimpleNamespace(model=f"{provider}:{model}")
        conf = {**validate_request(REQUEST),
                "analysis_model": "strong-analysis",
                "scenario_model": "cheap-scenarios",
                "teacher_model": "cheap-demonstrations",
                "judge_model": "separate-judge",
                "analysis_provider": "deepseek",
                "scenario_provider": "deepseek",
                "teacher_provider": "deepseek",
                "judge_provider": "openai"}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "config.json").write_text(json.dumps(conf))
            for phase, patch_target in [
                ("plan", "skill2lora.platform.stage31_worker.stage3_data.analyze"),
                ("dimensions", "skill2lora.platform.stage31_worker.stage31_data.dimensions"),
                ("scenarios", "skill2lora.platform.stage31_worker.stage31_data.propose"),
                ("demonstrations", "skill2lora.platform.stage31_worker.stage3_data.demonstrate"),
                ("verification", "skill2lora.platform.stage31_worker.stage3_data.verify"),
                ("pair_review", "skill2lora.platform.stage31_worker.stage31_data.verify_pairs")
            ]:
                with patch(patch_target, return_value={}):
                    run_phase(root, phase, teacher_factory=factory)
        self.assertEqual(used, [
            ("plan", "deepseek", "strong-analysis"),
            ("dimensions", "deepseek", "strong-analysis"),
            ("scenarios", "deepseek", "cheap-scenarios"),
            ("demonstrations", "deepseek", "cheap-demonstrations"),
            ("verification", "openai", "separate-judge"),
            ("pair_review", "openai", "separate-judge")
        ])

    def test_worker_rejects_unknown_phase(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            run_phase(Path("/unused"), "some-shell-command")


class StateMachineTests(unittest.TestCase):
    def setUp(self):
        self.manager = Stage31Jobs(runner=fake_stage)
        self.addCleanup(self.manager.shutdown)

    def test_full_pipeline_requires_two_digest_bound_approvals(self):
        jid = self.manager.submit(REQUEST)["job_id"]
        wait_for(self.manager, jid, "awaiting_plan_approval")
        self.assertNotIn("dimensions", self.manager.status(jid)["completed_phases"])
        with self.assertRaises(Stage31Error):
            self.manager.candidates(jid)
        with self.assertRaises(Stage31Error):
            self.manager.artifact(jid, "dimensions")
        plan = self.manager.artifact(jid, "plan")
        with self.assertRaisesRegex(Stage31Error, "Approval hash mismatch"):
            self.manager.approve(jid, {"phase": "plan", "sha256": "0"*64, "confirm": True})
        with self.assertRaisesRegex(Stage31Error, "Approval requires"):
            self.manager.approve(jid, {"phase": "plan", "sha256": plan["sha256"]})
        self.manager.approve(jid, {"phase": "plan", "sha256": plan["sha256"], "confirm": True})
        wait_for(self.manager, jid, "awaiting_dimensions_approval")
        with self.assertRaises(Stage31Error):
            self.manager.approve(jid, {"phase": "plan", "sha256": plan["sha256"], "confirm": True})
        dimension = self.manager.artifact(jid, "dimensions")
        self.assertEqual(len(dimension["data"]["dimensions"]), 2)
        self.manager.approve(jid, {"phase": "dimensions", "sha256": dimension["sha256"],
                                   "confirm": True})
        wait_for(self.manager, jid, "awaiting_scenarios_approval")
        self.assertNotIn("demonstrations", self.manager.status(jid)["completed_phases"])
        scenarios = self.manager.artifact(jid, "scenarios")
        self.assertEqual(len(scenarios["data"]), 20)
        self.manager.approve(jid, {"phase": "scenarios", "sha256": scenarios["sha256"],
                                   "confirm": True})
        end = wait_for(self.manager, jid, "completed")
        self.assertEqual(end["completed_phases"], list(("plan", "dimensions",
            "scenarios", "demonstrations", "verification", "pair_review", "screen")))
        rows = self.manager.candidates(jid)["rows"]
        self.assertEqual(len(rows), 20)
        self.assertTrue(rows[0]["verifier"]["passed"])
        self.assertFalse(rows[1]["verifier"]["passed"])
        self.assertFalse(any(row["human_review"]["approved"] for row in rows))
        self.assertEqual(self.manager.artifact(jid, "audit")["data"]["count"], 20)

    def test_cancel_blocks_following_phases(self):
        started = threading.Event()
        release = threading.Event()
        def slow_runner(root, phase):
            if phase == "dimensions":
                started.set()
                release.wait(3)
            else:
                fake_stage(root, phase)
        alt = Stage31Jobs(runner=slow_runner)
        self.addCleanup(release.set)
        self.addCleanup(alt.shutdown)
        jid = alt.submit(REQUEST)["job_id"]
        wait_for(alt, jid, "awaiting_plan_approval")
        plan = alt.artifact(jid, "plan")
        alt.approve(jid, {"phase": "plan", "sha256": plan["sha256"], "confirm": True})
        self.assertTrue(started.wait(2))
        self.assertEqual(alt.cancel(jid)["status"], "cancelled")
        release.set()
        self.assertEqual(alt.status(jid)["status"], "cancelled")
        with self.assertRaises(Stage31Error):
            alt.candidates(jid)
        with self.assertRaises(Stage31Error):
            alt.approve(jid, {"phase": "plan", "sha256": plan["sha256"], "confirm": True})

    def test_byok_keys_are_memory_only_and_child_environment_only(self):
        secrets = {"openai": "sk-example-PRIVATE-123",
                   "deepseek": "ds-example-PRIVATE-456"}
        request = {
            **REQUEST, "api_keys": secrets,
            "analysis_provider": "deepseek",
            "scenario_provider": "deepseek",
            "teacher_provider": "deepseek",
            "judge_provider": "openai",
        }
        # Fake runner avoids billed work. The real manager still separates
        # credentials from the config and job artifacts.
        jid = self.manager.submit(request)["job_id"]
        wait_for(self.manager, jid, "awaiting_plan_approval")
        job = self.manager._job(jid)
        for artifact in ("config.json", "calls.json", "plan.json"):
            content = (job["root"] / artifact).read_text()
            self.assertNotIn(secrets["openai"], content)
            self.assertNotIn(secrets["deepseek"], content)
        self.assertNotIn(secrets["openai"], json.dumps(self.manager.status(jid)))
        self.assertNotIn(secrets["deepseek"], json.dumps(self.manager.artifact(jid, "plan")))
        self.assertEqual(self.manager._credentials[jid]["OPENAI_API_KEY"],
                         secrets["openai"])
        self.assertEqual(self.manager._credentials[jid]["DEEPSEEK_API_KEY"],
                         secrets["deepseek"])
        captured = {}
        class FakeChild:
            def __init__(self, argv, **kwargs):
                captured["argv"] = argv
                captured["env"] = kwargs["env"]
            def wait(self, timeout=None):
                return 0
            def poll(self):
                return 0
        # Exercise the actual subprocess launching path without running a child.
        self.manager._runner = None
        with patch("skill2lora.platform.stage31_jobs.subprocess.Popen", FakeChild):
            self.manager._execute(job, "dimensions")
        self.assertEqual(captured["env"]["DEEPSEEK_API_KEY"], secrets["deepseek"])
        self.assertEqual(captured["env"]["OPENAI_API_KEY"], secrets["openai"])
        self.assertNotIn(secrets["openai"], str(captured["argv"]))
        self.assertNotIn(secrets["deepseek"], str(captured["argv"]))
        self.manager.cancel(jid)
        self.assertNotIn(jid, self.manager._credentials)

    def test_unused_provider_key_is_not_kept_in_memory(self):
        request = {
            **REQUEST,
            "api_keys": {"openai": "sk-used", "deepseek": "ds-unused"},
        }
        jid = self.manager.submit(request)["job_id"]
        self.assertEqual(self.manager._credentials[jid],
                         {"OPENAI_API_KEY": "sk-used"})
        self.assertEqual(validate_request({
            **REQUEST, "reasoning_effort": "none"
        })["reasoning_effort"], "none")

    def test_bad_key_input_is_rejected_without_echo(self):
        for invalid in ({"deepseek": 123}, {"evil": "aaa"}, {"openai": "x" * 4097}):
            with self.subTest(invalid=invalid), self.assertRaises(Stage31Error) as ctx:
                self.manager.submit({**REQUEST, "api_keys": invalid})
            self.assertNotIn(str(invalid), str(ctx.exception))

    def test_recovered_plan_is_validated_then_reapproved_without_model_call(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "SKILL.md").write_text(SOURCE, encoding="utf8")
            fake_stage(path, "plan")
            plan = json.loads((path / "plan.json").read_text(encoding="utf8"))
        job = self.manager.submit({**REQUEST, "existing_plan": plan})
        jid = job["job_id"]
        self.assertEqual(job["status"], "awaiting_plan_approval")
        self.assertEqual(job["completed_phases"], ["plan"])
        self.assertEqual(job["usage"]["calls"], 0)
        doc = self.manager.artifact(jid, "plan")
        self.assertEqual(doc["data"], plan)
        self.manager.approve(jid, {
            "phase":"plan", "sha256":doc["sha256"], "confirm":True})
        wait_for(self.manager, jid, "awaiting_dimensions_approval")
        with self.assertRaisesRegex(Stage31Error, "validation"):
            self.manager.submit({**REQUEST, "existing_plan": {
                **plan, "skill_sha256": "wrong"
            }})

    def test_import_rejected_dimensions_draft_with_exact_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "SKILL.md").write_text(SOURCE, encoding="utf8")
            fake_stage(root, "plan")
            plan = json.loads((root / "plan.json").read_text())
        canonical = json.dumps(
            plan, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        draft = {
            "candidate":{"dimensions":[{"id":"D1", "source_quote":"invalid"}]},
            "error":"Dimension D1 lacks literal source anchoring",
            "status":"rejected_unverified",
            "skill_sha256":sha256(SOURCE.encode("utf8")).hexdigest(),
            "plan_sha256":sha256(canonical.encode("utf8")).hexdigest(),
        }
        jid = self.manager.submit({
            **REQUEST, "existing_plan":plan, "existing_dimensions_draft":draft,
        })["job_id"]
        self.assertEqual(self.manager.status(jid)["usage"]["calls"], 0)
        job = self.manager._job(jid)
        self.assertEqual(
            job["config"]["repair_dimensions_draft"], "dimensions.rejected-imported.json")
        self.assertEqual(
            (job["root"] / "plan.json").read_text(), canonical)
        self.assertEqual(json.loads(
            (job["root"] / "dimensions.rejected-imported.json").read_text()), draft)
        with self.assertRaisesRegex(Stage31Error, "plan.json hash differs"):
            self.manager.submit({
                **REQUEST, "existing_plan":plan,
                "existing_dimensions_draft":{**draft, "plan_sha256":"wrong"},
            })
        with self.assertRaisesRegex(Stage31Error, "matching plan"):
            self.manager.submit({**REQUEST, "existing_dimensions_draft":draft})

    def test_exact_plan_bytes_preserve_draft_hash_on_recovery(self):
        # Raw plan bytes can differ from the canonical JSON writer's output
        # even when its semantic contents are identical. Preserve provenance.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "SKILL.md").write_text(SOURCE, encoding="utf8")
            fake_stage(root, "plan")
            plan = json.loads((root / "plan.json").read_text())
        raw = json.dumps(plan, ensure_ascii=False, indent=4) + "\n"
        draft = {
            "candidate": {"dimensions":[{"id":"D1","source_quote":"not in skill"}]},
            "status":"rejected_unverified", "error":"source anchoring",
            "skill_sha256":sha256(SOURCE.encode("utf8")).hexdigest(),
            "plan_sha256":sha256(raw.encode("utf8")).hexdigest(),
        }
        recovered = self.manager.submit({
            **REQUEST, "existing_plan_text":raw,
            "existing_dimensions_draft":draft,
        })
        job = self.manager._job(recovered["job_id"])
        self.assertEqual(recovered["status"], "awaiting_plan_approval")
        self.assertEqual((job["root"] / "plan.json").read_text(), raw)
        self.assertEqual(recovered["usage"]["calls"], 0)
        with self.assertRaisesRegex(Stage31Error, "plan.json hash differs"):
            self.manager.submit({
                **REQUEST, "existing_plan":plan,
                "existing_dimensions_draft":draft,
            })
        with self.assertRaisesRegex(Stage31Error, "SKILL.md hash differs"):
            self.manager.submit({
                **REQUEST, "existing_plan_text":raw,
                "existing_dimensions_draft":{
                    **draft, "skill_sha256":"bad-hash"
                },
            })

    def test_exported_plan_json_recovers_exact_original_hash(self):
        # The prior browser/API export used different JSON whitespace and
        # often had no terminal newline. The original stage3_data writer
        # uses sorted keys, indent=2 and a newline. Recover ONLY when the
        # canonical reconstruction exactly matches the archived draft hash.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "SKILL.md").write_text(SOURCE, encoding="utf8")
            fake_stage(root, "plan")
            plan = json.loads((root / "plan.json").read_text())
        previous_ui_export = json.dumps(plan, ensure_ascii=False, indent=2)
        canonical = json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        self.assertNotEqual(
            sha256(previous_ui_export.encode("utf8")).hexdigest(),
            sha256(canonical.encode("utf8")).hexdigest())
        draft = {
            "status":"rejected_unverified", "error":"source anchoring",
            "candidate":{"dimensions":[{"id":"D1", "source_quote":"invented"}]},
            "skill_sha256":sha256(SOURCE.encode("utf8")).hexdigest(),
            "plan_sha256":sha256(canonical.encode("utf8")).hexdigest(),
        }
        response = self.manager.submit({
            **REQUEST, "existing_plan_text":previous_ui_export,
            "existing_dimensions_draft":draft,
        })
        self.assertEqual(response["status"], "awaiting_plan_approval")
        self.assertEqual(response["usage"]["calls"], 0)
        root = self.manager._job(response["job_id"])["root"]
        self.assertEqual((root / "plan.json").read_text(), canonical)

    def test_hash_check_uses_normalized_skill_text(self):
        # pathlib.read_text normalizes CRLF, as stage3_data.read_skill does.
        # Hashing raw bytes instead breaks valid Windows-edited skill drafts.
        crlf = SOURCE.replace("\n", "\r\n")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "SKILL.md").write_text(crlf, encoding="utf8")
            fake_stage(root, "plan")
            plan = json.loads((root / "plan.json").read_text())
            plan["skill_sha256"] = sha256(SOURCE.encode("utf8")).hexdigest()
        raw = json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        draft = {
            "candidate":{"dimensions":[{"id":"D1","source_quote":"no-match"}]},
            "status":"rejected_unverified", "error":"bad anchor",
            "skill_sha256":sha256(SOURCE.encode("utf8")).hexdigest(),
            "plan_sha256":sha256(raw.encode("utf8")).hexdigest(),
        }
        created = self.manager.submit({
            **REQUEST, "source":crlf, "existing_plan_text":raw,
            "existing_dimensions_draft":draft,
        })
        self.assertEqual(created["status"], "awaiting_plan_approval")

    def test_worker_passes_imported_draft_to_repair_function(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps({
                **validate_request(REQUEST),
                "repair_dimensions_draft":"dimensions.rejected-imported.json",
            }))
            (root / "dimensions.rejected-imported.json").write_text(
                json.dumps({"status":"rejected_unverified"}))
            with patch(
                "skill2lora.platform.stage31_worker.stage31_data.dimensions",
                return_value={"dimensions":3},
            ) as mocked:
                from skill2lora.platform.stage31_worker import run_phase
                class NoNetwork:
                    def __init__(self,*args,**kwargs): pass
                run_phase(root, "dimensions", teacher_factory=NoNetwork)
                self.assertEqual(
                    mocked.call_args.kwargs["repair_draft"],
                    root / "dimensions.rejected-imported.json")

    def test_failed_dimensions_can_be_retried_without_regenerating_plan(self):
        invoked = {"plan":0, "dimensions":0}
        def flaky(root, phase):
            if phase in invoked:
                invoked[phase] += 1
            if phase == "dimensions" and invoked["dimensions"] == 1:
                (root / "dimensions.rejected-4fa7f85281ff.json").write_text(
                    json.dumps({"status":"rejected_unverified", "candidate":{},
                                "error":"Dimension D1 lacks literal source anchoring"}))
                raise RuntimeError("unanchored source quote")
            fake_stage(root, phase)
        retryable = Stage31Jobs(runner=flaky)
        self.addCleanup(retryable.shutdown)
        jid = retryable.submit(REQUEST)["job_id"]
        wait_for(retryable, jid, "awaiting_plan_approval")
        plan = retryable.artifact(jid, "plan")
        retryable.approve(jid, {
            "phase":"plan","sha256":plan["sha256"],"confirm":True})
        wait_for(retryable, jid, "failed")
        with self.assertRaisesRegex(Stage31Error, "billing acknowledgement"):
            retryable.retry(jid, {})
        self.assertEqual(retryable.status(jid)["completed_phases"], ["plan"])
        new = retryable.retry(jid, {
            "acknowledge_api_billing":True,
            "reasoning_effort":"none",
            "analysis_max_output_tokens":10000,
        })
        self.assertIn(new["status"], ("queued","running","awaiting_dimensions_approval"))
        end = wait_for(retryable, jid, "awaiting_dimensions_approval")
        self.assertEqual(invoked, {"plan":1,"dimensions":2})
        self.assertEqual(end["completed_phases"], ["plan","dimensions"])
        self.assertEqual(retryable._job(jid)["config"]["analysis_max_output_tokens"], 10000)
        self.assertEqual(
            retryable._job(jid)["config"]["repair_dimensions_draft"],
            "dimensions.rejected-4fa7f85281ff.json")
        with self.assertRaisesRegex(Stage31Error, "Only a failed"):
            retryable.retry(jid, {"acknowledge_api_billing":True})

    def test_missing_key_denies_billed_submission(self):
        with patch.dict("os.environ", {}, clear=True):
            real = Stage31Jobs()
            self.addCleanup(real.shutdown)
            with self.assertRaisesRegex(Stage31Error, "Missing API credential"):
                real.submit(REQUEST)

    def test_failed_phase_is_not_auto_approved(self):
        def fail(root, phase):
            if phase == "dimensions":
                raise RuntimeError("Remote teacher failed")
            return fake_stage(root, phase)
        alt = Stage31Jobs(runner=fail)
        self.addCleanup(alt.shutdown)
        jid = alt.submit(REQUEST)["job_id"]
        wait_for(alt, jid, "awaiting_plan_approval")
        p = alt.artifact(jid, "plan")
        alt.approve(jid, {"phase": "plan", "sha256": p["sha256"], "confirm": True})
        end = wait_for(alt, jid, "failed")
        self.assertIn("Remote teacher failed", end["error"])
        with self.assertRaises(Stage31Error):
            alt.candidates(jid)


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.manager = Stage31Jobs(runner=fake_stage)
        self.patch = patch("skill2lora.platform.api.STAGE31_MANAGER", self.manager)
        self.patch.start()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.patch.stop()
        self.manager.shutdown()

    def get(self, route):
        with urlopen(self.url + route) as reply:
            return reply.status, json.load(reply)

    def post(self, route, body, headers=None):
        req = Request(self.url + route, data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": "application/json", **(headers or {})})
        with urlopen(req) as reply:
            return reply.status, json.load(reply)

    def test_http_retry_requires_billing_acknowledgement(self):
        called = {"dimensions":0}
        def flaky(root, phase):
            if phase == "dimensions":
                called["dimensions"] += 1
                if called["dimensions"] == 1:
                    raise RuntimeError("malformed JSON")
            fake_stage(root, phase)
        manager = Stage31Jobs(runner=flaky)
        # Use the mocked manager in the existing local HTTP server.
        with patch("skill2lora.platform.api.STAGE31_MANAGER", manager):
            try:
                _, started = self.post("/v1/stage31-jobs", REQUEST)
                jid = started["job_id"]
                wait_for(manager, jid, "awaiting_plan_approval")
                _, plan = self.get(f"/v1/stage31-jobs/{jid}/artifacts/plan")
                self.post(f"/v1/stage31-jobs/{jid}/approve", {
                    "phase":"plan", "sha256":plan["sha256"], "confirm":True})
                wait_for(manager, jid, "failed")
                with self.assertRaises(HTTPError) as response:
                    self.post(f"/v1/stage31-jobs/{jid}/retry", {})
                self.assertEqual(response.exception.code, 400)
                code, _ = self.post(f"/v1/stage31-jobs/{jid}/retry", {
                    "acknowledge_api_billing":True,
                    "reasoning_effort":"none"})
                self.assertEqual(code, 202)
                wait_for(manager, jid, "awaiting_dimensions_approval")
            finally:
                manager.shutdown()

    def test_browser_approval_routes_and_origin_protection(self):
        with self.assertRaises(HTTPError) as bad:
            self.post("/v1/stage31-jobs", REQUEST,
                      headers={"Origin": "https://untrusted.example"})
        self.assertEqual(bad.exception.code, 403)
        code, created = self.post("/v1/stage31-jobs", REQUEST)
        self.assertEqual(code, 202)
        jid = created["job_id"]
        wait_for(self.manager, jid, "awaiting_plan_approval")
        code, doc = self.get(f"/v1/stage31-jobs/{jid}/artifacts/plan")
        self.assertEqual(code, 200)
        self.assertEqual(doc["name"], "plan")
        code, accepted = self.post(f"/v1/stage31-jobs/{jid}/approve",
                                  {"phase": "plan", "sha256": doc["sha256"], "confirm": True})
        self.assertEqual(code, 202)
        wait_for(self.manager, jid, "awaiting_dimensions_approval")
        _, dimension = self.get(f"/v1/stage31-jobs/{jid}/artifacts/dimensions")
        self.post(f"/v1/stage31-jobs/{jid}/approve", {
            "phase": "dimensions", "sha256": dimension["sha256"], "confirm": True})
        wait_for(self.manager, jid, "awaiting_scenarios_approval")
        _, scenarios = self.get(f"/v1/stage31-jobs/{jid}/artifacts/scenarios")
        self.assertEqual(len(scenarios["data"]), 20)
        self.post(f"/v1/stage31-jobs/{jid}/approve", {
            "phase": "scenarios", "sha256": scenarios["sha256"], "confirm": True})
        wait_for(self.manager, jid, "completed")
        code, rows = self.get(f"/v1/stage31-jobs/{jid}/candidates")
        self.assertEqual(code, 200)
        self.assertEqual(len(rows["rows"]), 20)
        self.assertFalse(rows["rows"][0]["human_review"]["approved"])


if __name__ == "__main__":
    unittest.main()
