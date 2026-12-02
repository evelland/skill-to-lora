"""Model-free tests of the generic skill-learning blueprint and sampling target."""
import json
from pathlib import Path
import tempfile
import unittest

from skill2lora import core, stage3_data as old
from skill2lora.learning_blueprint import (
    build_blueprint, choose_coverage_focus, declared_focus_match, from_files)


def fixtures():
    # Deliberately NOT patch-review: generic requirements should work across
    # formatting, decisions, tool workflows and temporal constraints.
    rules = [
        {"id":"R1", "requirement":"Use exact response format",
         "source_quote":"Always return the required output format."},
        {"id":"R2", "requirement":"Choose the next action from evidence",
         "source_quote":"Choose the next action from the available evidence."},
        {"id":"R3", "requirement":"Respect time windows",
         "source_quote":"Honor the deadline even if the request is ambiguous."},
        {"id":"R4", "requirement":"Escalate unsafe actions",
         "source_quote":"Escalate unsafe actions to the user."},
    ]
    plan = {"name":"generic", "skill_sha256":"skill-digest",
            "rules":rules, "output_mode":"json","output_keys":["result"]}
    dimensions = {
        "universal_requirements":["R1"],
        "dimensions":[
            {"id":"D1","name":"Available evidence",
             "description":"How much evidence the request supplies","rule_ids":["R2"],
             "values":[{"id":"v1","description":"Evidence sufficient"},
                       {"id":"v2","description":"Evidence uncertain"}]},
            {"id":"D2","name":"Deadline pressure",
             "description":"Whether the task includes time constraints","rule_ids":["R3"],
             "values":[{"id":"v1","description":"Deadline approaching"},
                       {"id":"v2","description":"No urgent deadline"}]},
        ],
    }
    return plan, dimensions


def candidate(i, *, assignment=None, rules=None, bucket="normal"):
    assignment = assignment or [("D1","v1")]
    return {"id":f"row-{i}", "prompt":f"Scenario {i}", "bucket":bucket,
            "dimension_values":[{"dimension_id":did,"value_id":vid}
                                for did,vid in assignment],
            "rule_ids":rules or ["R2"]}


class LearningBlueprintTests(unittest.TestCase):
    def test_source_rules_are_not_replaced_with_guessed_coverage(self):
        plan,dims = fixtures()
        rows = [candidate(1),candidate(2,assignment=[("D2","v1")])]
        result = build_blueprint(plan,dims,rows)
        self.assertEqual(result["status"],
                         "source_grounded_design_not_verified_training_data")
        self.assertEqual(result["skill_runtime_fit"], "not_assessed")
        self.assertFalse(result["tool_trajectory_training_supported"])
        self.assertEqual(result["supported_current_supervision_unit"],
                         "single_turn_text_response")
        indexed = {r["rule_id"]:r for r in result["requirements"]}
        self.assertEqual(indexed["R1"]["role"],"universal")
        self.assertEqual(indexed["R2"]["role"],"varying")
        self.assertEqual(indexed["R4"]["role"],"not_modeled_by_dimensions")
        self.assertEqual(indexed["R4"]["declared_examples"],0)
        self.assertEqual(result["coverage"]["unmodeled_rules"],["R4"])
        self.assertEqual(result["coverage"]["missing_declared_rules"],["R1","R3","R4"])
        self.assertEqual(result["coverage"]["distinct_declared_interactions"],0)
        self.assertEqual(indexed["R3"]["source_quote"],
                         "Honor the deadline even if the request is ambiguous.")

    def test_different_behaviors_get_new_coverage_targets(self):
        plan,dims=fixtures()
        first=choose_coverage_focus(plan,dims,[],"normal")
        self.assertEqual(first["dimension_values"][0]["dimension_id"],"D1")
        seen=[candidate(1,assignment=[("D1","v1")])]
        second=choose_coverage_focus(plan,dims,seen,"normal")
        self.assertNotEqual(first["dimension_values"],second["dimension_values"])
        self.assertNotIn("R1",second["rule_ids"])
        self.assertIn("R4",second["rule_ids"])  # No axis mapped this requirement.
        self.assertEqual(second["status"],"requested_semantic_coverage_unverified")

    def test_composition_prioritizes_unseen_cross_axis_interactions(self):
        plan,dims=fixtures()
        seen=[candidate(1,assignment=[("D1","v1"),("D2","v1")],
                        bucket="composition"),
              candidate(2,assignment=[("D1","v2")])]
        focus=choose_coverage_focus(plan,dims,seen,"composition")
        self.assertEqual(len(focus["dimension_values"]),2)
        self.assertEqual(len({x["dimension_id"] for x in focus["dimension_values"]}),2)
        self.assertTrue({"R2","R3"} <= set(focus["rule_ids"]))

    def test_counterfactual_target_is_two_values_one_axis(self):
        plan,dims=fixtures()
        focus=choose_coverage_focus(plan,dims,[],"counterfactual")
        self.assertEqual(len(focus["dimension_values"]),2)
        self.assertEqual(len({x["dimension_id"] for x in focus["dimension_values"]}),1)
        self.assertEqual(len({x["value_id"] for x in focus["dimension_values"]}),2)
        self.assertTrue(declared_focus_match({
            "changed_dimension_id":"D1","value_a":"v1","value_b":"v2",
        },focus,counterfactual=True))
        self.assertFalse(declared_focus_match({
            "changed_dimension_id":"D1","value_a":"v1","value_b":"v1",
        },focus,counterfactual=True))

    def test_metadata_match_is_not_semantic_ground_truth(self):
        plan,dims=fixtures()
        focus=choose_coverage_focus(plan,dims,[],"composition")
        assignments=[(x["dimension_id"],x["value_id"])
                     for x in focus["dimension_values"]]
        self.assertTrue(declared_focus_match(
            candidate(1,assignment=assignments),focus))
        self.assertFalse(declared_focus_match(candidate(2),focus))
        self.assertIn("not",focus["note"].lower())

    def test_persisted_input_path_uses_original_skill_and_hash_checks(self):
        from skill2lora import stage31_data
        skill=Path(__file__).resolve().parents[1]/"skills"/"patch-review"/"SKILL.md"
        source=old.read_skill(skill)
        plan,dims=fixtures()
        plan["skill_sha256"]=old.sha_text(source)
        plan["name"]="patch-review"
        plan["output_keys"]=["verdict","summary","findings","tests_to_run"]
        for r in plan["rules"]:
            r["source_quote"]="Every finding MUST be grounded in a specific changed line"
        for d in dims["dimensions"]:
            d["source_quote"]=plan["rules"][0]["source_quote"]
        # The file loader uses the real Stage 3.1 validation contract.
        dims["coverage_risks"]=[]
        with tempfile.TemporaryDirectory() as root:
            plan_path=Path(root)/"plan.json"
            dim_path=Path(root)/"dimensions.json"
            plan_path.write_text(json.dumps(plan))
            dims["skill_sha256"]=plan["skill_sha256"]
            dims["plan_sha256"]=core.sha256_file(plan_path)
            dim_path.write_text(json.dumps(dims))
            result=from_files(skill,plan_path,dim_path)
            self.assertEqual(result["plan_sha256"],core.sha256_file(plan_path))
            self.assertEqual(result["dimensions_sha256"],core.sha256_file(dim_path))
            self.assertEqual(len(result["requirements"]),4)
            self.assertEqual(result["coverage"]["candidate_count"],0)
            from skill2lora.capability_router import blank_proposal, compile_assessment
            proposal=blank_proposal(plan)
            for entry in proposal["capabilities"]:
                entry["supervision_unit"]="single_turn_text"
                entry["rationale"]="Only text response required"
            assessment=compile_assessment(
                plan,proposal,plan_sha256=core.sha256_file(plan_path))
            # A forged stored routing result never becomes an authorization.
            assessment["routing"]["training_eligible"]=True
            assessment_path=Path(root)/"capabilities.json"
            assessment_path.write_text(json.dumps(assessment))
            with_assessment=from_files(
                skill,plan_path,dim_path,assessment_path=assessment_path)
            self.assertEqual(with_assessment["skill_runtime_fit"],
                             "candidate_text_only")
            self.assertFalse(
                with_assessment["capability_routing"]["training_eligible"])
            self.assertEqual(result["skill_runtime_fit"],"not_assessed")
            # A tampered artifact cannot be promoted into a learning blueprint.
            plan["skill_sha256"]="tampered"
            plan_path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,"Skill changed"):
                from_files(skill,plan_path,dim_path)


if __name__=="__main__":
    unittest.main()
