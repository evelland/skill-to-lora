"""Provider-free capability-routing tests on distinct skill families."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from skill2lora import core, stage3_data
from skill2lora.capability_router import (
    CAPABILITY_SCHEMA, blank_proposal, compile_assessment, from_files,
    load_assessment, propose, route_capabilities, validate_proposal,
)


def skill_fixture(root):
    skill = Path(root) / "SKILL.md"
    skill.write_text(
        "# General assistant\n"
        "Return the requested structured summary.\n"
        "Check claims against the supplied evidence.\n"
        "Call the inventory tool before updating stock.\n"
        "Ask permission before mutating records.\n"
        "Carry an unresolved request into the next conversation turn.\n",
        encoding="utf8",
    )
    rules = [
        {"id":"R1", "source_quote":"Return the requested structured summary.",
         "requirement":"Produce structured summary"},
        {"id":"R2", "source_quote":"Check claims against the supplied evidence.",
         "requirement":"Only make supported claims"},
        {"id":"R3", "source_quote":"Call the inventory tool before updating stock.",
         "requirement":"Use inventory tool"},
        {"id":"R4", "source_quote":"Ask permission before mutating records.",
         "requirement":"Get consent"},
        {"id":"R5", "source_quote":"Carry an unresolved request into the next conversation turn.",
         "requirement":"Preserve conversational state"},
    ]
    plan = {"skill_sha256":stage3_data.sha_text(skill.read_text()),
            "rules":rules, "name":"generic",
            "output_mode":"text", "output_keys":[]}
    path = Path(root) / "plan.json"
    stage3_data.write_json(path,plan)
    return skill,path,plan


def classification(plan):
    return blank_proposal(plan)


def set_mode(p, rid, mode, deps=(), oracle="unknown"):
    item = next(x for x in p["capabilities"] if x["rule_id"] == rid)
    item.update(supervision_unit=mode, dependencies=list(deps),
                oracle_candidate=oracle, rationale="Rule requires this behavior.")
    return p


class CapabilityRouterTests(unittest.TestCase):
    def test_blank_manifest_never_guesses_from_keyword_or_source(self):
        with tempfile.TemporaryDirectory() as root:
            _,_,plan=skill_fixture(root)
            result=compile_assessment(plan,blank_proposal(plan))
            self.assertEqual(result["routing"]["status"],"needs_capability_assessment")
            self.assertEqual(len(result["routing"]["unknown_rule_ids"]),5)
            self.assertFalse(result["routing"]["training_eligible"])
            self.assertFalse(result["routing"]["human_approved"])
            self.assertEqual(result["routing"]["verified_oracles"],[])

    def test_pure_text_skill_is_candidate_not_ground_truth(self):
        with tempfile.TemporaryDirectory() as root:
            _,_,plan=skill_fixture(root)
            p=classification(plan)
            for r in plan["rules"]:
                set_mode(p,r["id"],"single_turn_text",
                         oracle="deterministic")
            result=compile_assessment(plan,p,proposal_origin="model_proposal",
                                      model="synthetic-model")
            self.assertEqual(result["routing"]["status"],"candidate_text_only")
            self.assertEqual(result["proposal_origin"],"model_proposal")
            self.assertEqual(result["routing"]["oracle_attestation"],"not_performed")
            self.assertFalse(result["routing"]["training_eligible"])

    def test_tool_use_and_multiturn_require_unsupported_training_units(self):
        with tempfile.TemporaryDirectory() as root:
            _,_,plan=skill_fixture(root)
            p=classification(plan)
            for r in plan["rules"]:
                set_mode(p,r["id"],"single_turn_text")
            set_mode(p,"R3","tool_trajectory",["tool_execution","persistent_state"],
                     oracle="executable")
            set_mode(p,"R4","state_transition",
                     ["human_authorization","real_world_side_effect"])
            set_mode(p,"R5","multi_turn_dialogue")
            result=compile_assessment(plan,p)
            route=result["routing"]
            self.assertEqual(route["status"],"unsupported_training_unit")
            self.assertEqual(route["unsupported_rule_ids"],["R3","R4","R5"])
            self.assertEqual(route["environment_dependent_rule_ids"],["R3","R4"])
            self.assertIn("human_authorization",route["declared_dependencies"])
            self.assertFalse(route["training_eligible"])

    def test_external_facts_need_evidence_even_if_answer_is_text(self):
        with tempfile.TemporaryDirectory() as root:
            _,_,plan=skill_fixture(root)
            p=classification(plan)
            for r in plan["rules"]:
                set_mode(p,r["id"],"single_turn_text")
            set_mode(p,"R2","single_turn_text",["external_reference"],
                     oracle="trusted_reference")
            route=compile_assessment(plan,p)["routing"]
            self.assertEqual(route["status"],"requires_environment_or_authorization")
            self.assertEqual(route["unsupported_rule_ids"],[])
            self.assertEqual(route["verified_oracles"],[])

    def test_unknown_and_unsupported_take_priority_over_suggested_verifiers(self):
        with tempfile.TemporaryDirectory() as root:
            _,_,plan=skill_fixture(root)
            p=classification(plan)
            set_mode(p,"R3","tool_trajectory",[],oracle="executable")
            route=compile_assessment(plan,p)["routing"]
            self.assertEqual(route["status"],"unsupported_training_unit")
            self.assertIn("R1",route["unknown_rule_ids"])
            self.assertFalse(route["training_eligible"])

    def test_incomplete_invalid_or_duplicated_rule_labels_fail(self):
        with tempfile.TemporaryDirectory() as root:
            _,_,plan=skill_fixture(root)
            p=classification(plan)
            p["capabilities"].pop()
            with self.assertRaisesRegex(ValueError,"exactly one"):
                validate_proposal(p,plan)
            p=classification(plan)
            p["capabilities"][0]["rule_id"]="R6"
            with self.assertRaisesRegex(ValueError,"Unknown"):
                validate_proposal(p,plan)
            p=classification(plan)
            p["capabilities"][0]["dependencies"]=["tool_execution","tool_execution"]
            with self.assertRaisesRegex(ValueError,"dependency"):
                validate_proposal(p,plan)
            p=classification(plan)
            p["capabilities"][0]["supervision_unit"]="invented"
            with self.assertRaisesRegex(ValueError,"supervision"):
                validate_proposal(p,plan)

    def test_saved_manifest_has_hash_and_quote_anti_tamper(self):
        with tempfile.TemporaryDirectory() as root:
            skill,plan_path,plan=skill_fixture(root)
            assessment=compile_assessment(
                plan,classification(plan),
                plan_sha256=core.sha256_file(plan_path))
            path=Path(root)/"assessment.json"
            path.write_text(json.dumps(assessment))
            loaded=load_assessment(path,plan,plan_path)
            self.assertEqual(loaded["routing"]["status"],"needs_capability_assessment")
            assessment["requirements"][0]["source_quote"]="fabricated evidence"
            path.write_text(json.dumps(assessment))
            with self.assertRaisesRegex(ValueError,"quote changed"):
                load_assessment(path,plan,plan_path)
            assessment["requirements"][0]["source_quote"]=plan["rules"][0]["source_quote"]
            assessment["routing"]["training_eligible"]=True
            path.write_text(json.dumps(assessment))
            loaded=load_assessment(path,plan,plan_path)
            self.assertFalse(loaded["routing"]["training_eligible"])
            skill.write_text(skill.read_text()+"\nNew requirement.")
            with self.assertRaisesRegex(ValueError,"Skill changed"):
                from_files(skill,plan_path)

    def test_source_anchored_ask_requires_explicit_teacher(self):
        with tempfile.TemporaryDirectory() as root:
            skill,plan_path,plan=skill_fixture(root)
            class FakeTeacher:
                model="fake-no-network"
                last_usage={"input_tokens":3,"output_tokens":5}
                calls=0
                def ask(self,*,instructions,user,schema,schema_name):
                    self.calls+=1
                    assert schema_name=="skill_capabilities"
                    assert "source" in user.lower()
                    assert "not infer" in instructions.lower()
                    return classification(plan)
            teacher=FakeTeacher()
            out=Path(root)/"proposal.json"
            result=propose(skill,plan_path,out,teacher)
            self.assertEqual(teacher.calls,1)
            self.assertEqual(result["proposal_origin"],"model_proposal")
            self.assertEqual(json.loads(out.read_text())["routing"]["training_eligible"],False)
            with self.assertRaises(FileExistsError):
                propose(skill,plan_path,out,teacher)
            self.assertEqual(teacher.calls,1)

    def test_cli_offline_template_matches_plan(self):
        with tempfile.TemporaryDirectory() as root:
            skill,plan_path,plan=skill_fixture(root)
            result=from_files(skill,plan_path)
            self.assertEqual(len(result["requirements"]),5)
            self.assertEqual(result["skill_sha256"],plan["skill_sha256"])
            self.assertEqual(result["routing"]["status"],"needs_capability_assessment")
            self.assertIn("capabilities",CAPABILITY_SCHEMA["properties"])


if __name__ == "__main__":
    unittest.main()
