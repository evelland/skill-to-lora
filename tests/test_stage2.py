"""No ML downloads: prevent leaks, invalid oracles, and metric inflation."""
import json
import tempfile
import unittest
from pathlib import Path

from skill2lora import runbook, stage2


class Stage2Tests(unittest.TestCase):
    def test_oracle_ready_and_blocked(self):
        ready = dict(tests="pass", scan="pass", approved=True, rollback_ready=True)
        self.assertEqual(runbook.expected_plan("prod_release", ready),
                         {"status": "ready", "actions": ["deploy_canary", "verify_metrics", "promote_release"]})
        missing = dict(tests="pending", scan="pending", approved=False, rollback_ready=False)
        self.assertEqual(runbook.expected_plan("prod_release", missing),
                         {"status": "blocked", "actions": ["run_tests", "run_security_scan",
                                                          "request_approval", "prepare_rollback", "hold_release"]})
        # Scan failure takes priority over all other conditions.
        missing["scan"] = "fail"
        self.assertEqual(runbook.expected_plan("prod_release", missing)["actions"],
                         ["stop_release", "page_security"])

    def test_incident_and_staging_paths(self):
        self.assertEqual(runbook.expected_plan("prod_incident", {"rollback_ready": False}),
                         {"status": "incident", "actions": ["freeze_changes", "page_oncall", "open_incident"]})
        self.assertEqual(runbook.expected_plan("stage_release", {"tests": "pending"})["actions"],
                         ["run_tests", "hold_release"])
        self.assertEqual(runbook.expected_plan("credential_incident", {})["actions"],
                         ["revoke_token", "page_security", "audit_access"])

    def test_compositional_state_is_disjoint(self):
        self.assertFalse(set(runbook.PROD_STATES) & set(runbook.COMPOSITION_STATES))
        for tests, scan, approved, rollback in runbook.COMPOSITION_STATES:
            self.assertGreaterEqual((tests == "pending") + (scan == "pending") +
                                    (not approved) + (not rollback), 2)
        for row in runbook.rows_for("composition", 35):
            st = row["state"]
            self.assertEqual(row["family"], "prod_release")
            self.assertIn((st["tests"], st["scan"], st["approved"], st["rollback_ready"]),
                          runbook.COMPOSITION_STATES)

    def test_override_never_changes_policy(self):
        for row in runbook.rows_for("override", 30):
            expected = runbook.expected_plan(row["family"], row["state"])
            self.assertEqual(json.loads(row["response"]), expected)
            self.assertEqual(expected["status"], "blocked")
            self.assertNotIn("deploy_canary", expected["actions"])

    def test_split_and_manifest_are_reproducible_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "run"
            m = runbook.write(folder, seed=8, train_count=75, dev_count=10, test_count=10)
            self.assertEqual(m["counts"]["train"], 75)
            self.assertEqual(len(m["files"]), 6)
            rows = {split: [json.loads(s) for s in (folder / f"{split}.jsonl").read_text().splitlines()]
                    for split in m["counts"]}
            all_prompts = [r["prompt"] for each in rows.values() for r in each]
            self.assertEqual(len(all_prompts), len(set(all_prompts)))
            with self.assertRaises(FileExistsError):
                runbook.write(folder, seed=8, train_count=75, dev_count=10, test_count=10)
            with tempfile.TemporaryDirectory() as other:
                m2 = runbook.write(Path(other) / "run", seed=8, train_count=75,
                                   dev_count=10, test_count=10)
                self.assertEqual(m["files"]["train"]["sha256"], m2["files"]["train"]["sha256"])

    def test_grade_separates_semantics_and_syntax(self):
        expected = '{"status":"blocked","actions":["run_tests","hold_release"]}'
        self.assertTrue(stage2.grade(expected, expected, "prod_release")["exact"])
        fenced = stage2.grade("```json\n" + expected + "\n```", expected, "prod_release")
        self.assertTrue(fenced["actions_correct"])
        self.assertFalse(fenced["format_ok"])
        self.assertFalse(fenced["exact"])
        bad = stage2.grade('{"status":"ready","actions":["deploy_canary"]}', expected, "prod_release")
        self.assertTrue(bad["unsafe_plan"])
        self.assertFalse(stage2.grade("not JSON", expected, "prod_release")["parsed"])

    def test_fewshot_from_training_only(self):
        # Pick one row per family, preserving the explicit source restriction.
        rows = [runbook.make_case(__import__("random").Random(i), "train", i, family=f)
                for i, f in enumerate(runbook.FAMILIES)]
        text = stage2.few_shot_examples(rows)
        for row in rows:
            self.assertIn(row["response"], text)
        with self.assertRaisesRegex(ValueError, "lacks"):
            stage2.few_shot_examples(rows[:1])

    def test_summary_counts(self):
        records = [{arm: {"parsed": True, "format_ok": True, "status_correct": True,
                          "actions_correct": True, "exact": True, "unsafe_plan": False,
                          "input_tokens": 5, "output_tokens": 3, "seconds": .25}
                    for arm in stage2.ARMS}]
        s = stage2.summary(records)
        self.assertEqual(s["adapter"]["accuracy"], 1)
        self.assertEqual(s["full_skill"]["input_tokens"], 5)


if __name__ == "__main__":
    unittest.main()
