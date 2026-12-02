"""Offline invariants for general-purpose marginal-coverage replay allocation."""
import unittest

from skill2lora.experiment_planner import plan_selection


def row(idx, bucket, rules, values=(), *, tag="", variant=""):
    return {
        "id": f"task-{idx}", "prompt": f"Scenario {idx}: complete the described task.",
        "bucket": bucket, "rule_ids": list(rules),
        "dimension_values": [
            {"dimension_id": dim, "value_id": val} for dim, val in values],
        "pair_tag": tag, "counterfactual_variant": variant,
        "skill_sha256": "stable-skill", "plan_sha256": "stable-plan",
        "dimensions_sha256": "stable-dimensions",
    }


def scenarios():
    return [
        row(1, "normal", ["R1"], [("D1", "v1")]),
        row(2, "normal", ["R1"], [("D1", "v1")]),
        row(3, "boundary", ["R2"], [("D1", "v2")]),
        row(4, "composition", ["R2", "R3"], [
            ("D1", "v2"), ("D2", "v1")]),
        row(5, "override", ["R4"], [("D3", "v1")]),
        row(6, "paraphrase", ["R1"], [("D2", "v2")]),
        row(7, "counterfactual", ["R3"], [("D2", "v1")],
            tag="pair-a", variant="A"),
        row(8, "counterfactual", ["R3"], [("D2", "v2")],
            tag="pair-a", variant="B"),
    ]


class ExperimentPlannerTests(unittest.TestCase):
    def test_fixed_sample_balances_distinct_requirement_metadata(self):
        data = scenarios()
        result = plan_selection(data, sample_size=6)
        self.assertEqual(len(result["selected_ids"]), 6)
        self.assertEqual(result["selected_pair_tags"], ["pair-a"])
        self.assertEqual(result["projected_paid_calls"], 7)
        self.assertGreaterEqual(len(result["selected_bucket_counts"]), 3)
        self.assertGreaterEqual(result["selected_feature_counts"]["rule"], 3)
        self.assertFalse(result["screen_hints_matched_source"])
        self.assertEqual(result, plan_selection(data, sample_size=6))
        self.assertIn("not_validated_learning_gain", result["status"])

    def test_budget_does_not_overcommit_to_model_calls(self):
        data = scenarios()
        result = plan_selection(data, call_budget=5, mode="verifier_only")
        self.assertLessEqual(result["projected_paid_calls"], 5)
        self.assertEqual(result["selected_pair_tags"], ["pair-a"])
        self.assertEqual(
            result["projected_paid_calls"] + result["unused_call_budget"], 5)
        teacher = plan_selection(data, call_budget=8,
                                 mode="teacher_and_verifier")
        self.assertLessEqual(teacher["projected_paid_calls"], 8)
        self.assertEqual(teacher["selected_pair_tags"], ["pair-a"])
        self.assertEqual(
            teacher["projected_paid_calls"],
            len(teacher["selected_ids"])*2 + 1)
        self.assertGreaterEqual(teacher["unused_call_budget"], 0)

    def test_tiny_budget_can_skip_a_pair_without_splitting_it(self):
        result = plan_selection(scenarios(), call_budget=1)
        self.assertEqual(result["projected_paid_calls"], 1)
        self.assertEqual(result["selected_pair_tags"], [])
        self.assertEqual(len(result["selected_ids"]), 1)

    def test_model_flags_do_not_override_coverage_diversity(self):
        data = scenarios()
        screened = [
            {**r, "verifier": {"passed": r["id"] not in ("task-1", "task-2")},
             "quality_screen": {"passed": True, "issues": []}}
            for r in data
        ]
        result = plan_selection(data, sample_size=6, screened=screened)
        self.assertTrue(result["screen_hints_matched_source"])
        self.assertGreaterEqual(len(result["selected_bucket_counts"]), 3)
        self.assertIn("selected_ids", result)
        for item in result["limitations"]:
            self.assertFalse("ground truth" in item.lower() and
                             "model verification failures are" not in item.lower())

    def test_mismatched_screening_hints_are_ignored(self):
        data = scenarios()
        screened = [{**r, "verifier":{"passed":False}} for r in data]
        screened[0]["prompt"] = "Not the same frozen task"
        hinted = plan_selection(data, sample_size=4, screened=screened)
        plain = plan_selection(data, sample_size=4)
        self.assertEqual(hinted["selected_ids"], plain["selected_ids"])
        self.assertFalse(hinted["screen_hints_matched_source"])

    def test_reject_ambiguous_pair_or_duplicate_id_or_bad_budget(self):
        data = scenarios()
        data[-1]["counterfactual_variant"] = "A"
        with self.assertRaisesRegex(ValueError, "Malformed counterfactual"):
            plan_selection(data, sample_size=4)
        data = scenarios()
        data[1]["id"] = data[0]["id"]
        with self.assertRaisesRegex(ValueError, "distinct nonempty IDs"):
            plan_selection(data, sample_size=4)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            plan_selection(scenarios(), sample_size=4, call_budget=9)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            plan_selection(scenarios(), call_budget=True)

    def test_no_counterfactual_pair_skill_is_supported(self):
        data = [r for r in scenarios() if not r["pair_tag"]]
        result = plan_selection(data, call_budget=4)
        self.assertEqual(result["selected_pair_tags"], [])
        self.assertLessEqual(result["projected_paid_calls"], 4)
        self.assertGreater(len(result["selected_ids"]), 0)

    def test_same_metadata_does_not_falsely_justify_spending_whole_budget(self):
        data = [row(i, "normal", ["R1"], [("D1", "v1")])
                for i in range(1, 7)]
        plan = plan_selection(data, call_budget=6)
        self.assertEqual(plan["projected_paid_calls"], 1)
        self.assertEqual(plan["unused_call_budget"], 5)
        self.assertEqual(plan["selected_feature_counts"]["rule"], 1)


if __name__ == "__main__":
    unittest.main()
