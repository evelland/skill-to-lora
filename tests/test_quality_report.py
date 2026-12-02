"""Offline tests for the fast-iteration Stage 3.1 diagnostics CLI."""
import json
from pathlib import Path
import tempfile
import unittest

from skill2lora.quality_report import (
    compare_rows, load_rows, main, summarize, to_markdown)


def row(i, *, passed=True, bucket="normal", pair_tag="", issues=None,
        human=False, note="", critical=False, response="answer", skill="hash-a"):
    return {
        "id": f"example-{i}", "prompt": f"Please review patch #{i}.",
        "response": response, "skill_sha256": skill, "bucket": bucket,
        "pair_tag": pair_tag,
        "verifier": {
            "passed": passed, "critical_violation": critical,
            "violations": ([] if passed else ["R1, R2: Missing an expected check"]),
        },
        "quality_screen": {
            "passed": passed and not issues,
            "issues": [] if issues is None else issues,
            "warnings": [],
        },
        "human_review": {"approved": human, "note": note},
    }


class ReportTests(unittest.TestCase):
    def test_report_counts_and_pair_grouping(self):
        items = [
            row(1), row(2, passed=False), row(3, passed=True, human=True,
                                             note="xxxxxxxxxxxxxxxxxxxx"),
            row(4, passed=False, bucket="counterfactual", pair_tag="pair-a",
                issues=["counterfactual_pair_judge_rejected_or_missing"]),
            row(5, passed=False, bucket="counterfactual", pair_tag="pair-a",
                issues=["counterfactual_pair_judge_rejected_or_missing"]),
        ]
        items[3]["counterfactual_variant"] = "A"
        items[4]["counterfactual_variant"] = "B"
        result = summarize(items)
        self.assertEqual(result["total"], 5)
        self.assertEqual(result["verifier_pass"], 2)
        self.assertEqual(result["verifier_reject"], 3)
        self.assertEqual(result["verifier_rejections_without_critical_flag"], 3)
        self.assertEqual(result["placeholder_approval_notes"], 1)
        self.assertEqual(result["pairs"], {"groups": 1, "complete": 1, "malformed": 0})
        self.assertEqual(result["quality_issue_counts"][
            "counterfactual_pair_judge_rejected_or_missing"], 2)
        # One inspection task for the linked pair, not two.
        self.assertEqual(result["triage_groups"], 3)
        pair_entries = [x for x in result["priority_queue"]
                        if x["bucket"] == "counterfactual"]
        self.assertEqual(len(pair_entries), 1)
        self.assertEqual(len(pair_entries[0]["ids"]), 2)
        self.assertIn("placeholder_human_signoff",
                      result["priority_queue"][0]["signals"])
        self.assertEqual(result["training_eligibility"], "not_determined")

    def test_incomplete_counterfactual_pair_gets_priority(self):
        item = row(1, bucket="counterfactual", pair_tag="only-one")
        item["counterfactual_variant"] = "A"
        report = summarize([item])
        self.assertEqual(report["pairs"]["malformed"], 1)
        self.assertIn("malformed_counterfactual_group",
                      report["priority_queue"][0]["signals"])

    def test_curriculum_mismatch_and_typed_findings_are_diagnostics_only(self):
        item = row(1, passed=False)
        item["coverage_focus"] = {
            "dimension_values": [{"dimension_id":"D1","value_id":"v1"}]}
        item["coverage_declared_match"] = False
        item["verifier"]["diagnostic_findings"] = [
            {"kind":"incorrect_conclusion","severity":"material",
             "rule_ids":["R3"],"evidence":"Wrong conclusion",
             "recommendation":"Ground decision in source"}]
        report = summarize([item])
        self.assertEqual(report["coverage_requests"]["recorded"],1)
        self.assertEqual(report["coverage_requests"]["declared_metadata_matched"],0)
        self.assertEqual(report["diagnostic_finding_kinds"],
                         {"incorrect_conclusion":1})
        self.assertEqual(report["diagnostic_finding_severities"],
                         {"material":1})
        self.assertIn("R3",report["frequent_cited_rule_ids"])
        self.assertIn("requested_coverage_not_reflected_in_metadata",
                      report["priority_queue"][0]["signals"])
        self.assertEqual(report["training_eligibility"],"not_determined")

    def test_output_is_metadata_only_without_private_prompt(self):
        items = [row(1, passed=False)]
        items[0]["prompt"] = "SECRET_PRIVATE_PROMPT_54321"
        summary = summarize(items)
        markdown = to_markdown(summary)
        self.assertNotIn("SECRET_PRIVATE_PROMPT_54321", markdown)
        self.assertNotIn("SECRET_PRIVATE_PROMPT_54321", json.dumps(summary))
        self.assertIn("model-judge", markdown)

    def test_graded_notes_and_noncritical_rejections(self):
        items = [row(1)]
        items[0]["verifier"].update({
            "disposition": "machine_pass_with_minor_notes",
            "minor_findings": 1, "material_findings": 0,
        })
        items[0]["quality_screen"]["warnings"] = [
            "verifier_minor_completeness_notes"]
        report = summarize(items)
        self.assertEqual(report["verifier_dispositions"],
                         {"machine_pass_with_minor_notes": 1})
        self.assertEqual(report["verifier_rejections_without_critical_flag"], 0)
        self.assertEqual(report["priority_queue"][0]["signals"],
                         ["minor_completeness_notes", "quality_warnings"])

    def test_comparison_separates_same_answer_judge_changes(self):
        old = [row(1, passed=False), row(2), row(3)]
        new = [row(1, passed=True), row(2, passed=False, response="revised")]
        result = compare_rows(old, new)
        self.assertEqual(result["matched_identical_prompts"], 2)
        self.assertEqual(result["baseline_unmatched"], 1)
        self.assertEqual(result["same_answer_verifier_changes"],
                         {"reject_to_pass": 1})
        self.assertEqual(result["different_answer_verifier_changes"],
                         {"pass_to_reject": 1})
        self.assertEqual({x["same_answer"] for x in result["matches"]},
                         {True, False})
        with self.assertRaisesRegex(ValueError, "different skill hashes"):
            compare_rows(old, [row(1, skill="hash-other")])

    def test_malformed_and_duplicate_jsonl_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            content = json.dumps(row(1)) + "\n"
            path.write_text(content + content, encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_rows(path)
            path.write_text("{not json}", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Invalid JSONL"):
                load_rows(path)

    def test_cli_can_emit_reports_without_overwriting_input_or_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "review.jsonl"
            raw = json.dumps(row(1, passed=False)) + "\n"
            inp.write_text(raw, encoding="utf8")
            json_out, md_out = root / "report.json", root / "report.md"
            self.assertEqual(main([
                str(inp), "--json-out", str(json_out),
                "--md-out", str(md_out)]), 0)
            self.assertEqual(inp.read_text(), raw)
            report = json.loads(json_out.read_text())
            self.assertEqual(report["summary"]["verifier_reject"], 1)
            self.assertEqual(len(report["input_sha256"]), 64)
            self.assertIsNone(report["baseline_sha256"])
            self.assertIn("automated pilot diagnosis", md_out.read_text())
            with self.assertRaises(SystemExit):
                main([str(inp), "--json-out", str(json_out)])
            self.assertEqual(inp.read_text(), raw)


if __name__ == "__main__":
    unittest.main()
