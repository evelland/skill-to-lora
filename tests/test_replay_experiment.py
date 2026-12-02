"""Offline frozen replay and pricing tests. No provider requests."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from hashlib import sha256

from skill2lora import core, stage3_data as d, stage31_data as s
from skill2lora.cost_model import forecast_replay, validate_rate_card
from skill2lora.replay_experiment import (
    inspect_replay, plan_replay, prepare_replay, run_replay_phase)


SKILL = Path(__file__).resolve().parents[1] / "skills" / "patch-review" / "SKILL.md"


def _dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding="utf8")


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def completed_source(root):
    root = Path(root)
    source = root / "source_job"
    source.mkdir()
    skill = source / "SKILL.md"
    skill.write_text(d.read_skill(SKILL))
    raw = d.read_skill(skill)
    rules = [
        {"id":"R1","source_quote":"Every finding MUST be grounded in a specific changed line",
         "requirement":"Ground each finding"},
        {"id":"R2","source_quote":"Output ONLY one JSON object with exactly these keys:",
         "requirement":"Return exact JSON keys"},
    ]
    plan = {"name":"patch-review","goal":"Review changes", "output_mode":"json",
            "output_keys":["verdict","summary","findings","tests_to_run"],
            "rules":rules, "skill_sha256":d.sha_text(raw), "plan_version":1}
    _dump(source / "plan.json",plan)
    dims = {
        "skill_sha256":plan["skill_sha256"],
        "plan_sha256":_sha(source / "plan.json"), "coverage_risks":[],
        "universal_requirements":["R2"],
        "dimensions":[
            {"id":"D1","name":"Evidence","description":"Confidence in patch evidence",
             "source_quote":rules[0]["source_quote"],"rule_ids":["R1"],
             "values":[{"id":"v1","description":"Enough evidence"},
                       {"id":"v2","description":"Insufficient evidence"}]},
            {"id":"D2","name":"Context","description":"Amount of context",
             "source_quote":rules[1]["source_quote"],"rule_ids":["R2"],
             "values":[{"id":"v1","description":"Minimal"},
                       {"id":"v2","description":"Extended"}]},
        ],
    }
    _dump(source / "dimensions.json",dims)
    dims["_file_hash"]=_sha(source/"dimensions.json")
    dims["_model"]="openai:scenario-model"
    scenarios=[]
    for i in range(18):
        prompt=(f"Please inspect patch variant {i} for behavior changes; the "
                "supplied diff modifies cursor handling without complete tests.")
        scenarios.append(s._candidate(
            prompt,"normal",{"D1":"v1"},["R1"],["Diff supplied"],
            dims,plan,origin=f"case-{i}"))
    template=("Please inspect the supplied patch and decide whether its decoder "
              "is safe given the following evidence: [[FACT]].")
    tag="cf31-fixture"
    for version, fact, value in (("A","old cursor requires backwards compatibility","v1"),
                                 ("B","old cursor is explicitly unsupported now","v2")):
        scenarios.append(s._candidate(
            template.replace(s.MARKER,fact),"counterfactual",
            {"D1":value},["R1"],[fact],dims,plan,origin=tag,pair_tag=tag,
            extra={"counterfactual_variant":version,
                   "counterfactual_fact":fact,
                   "counterfactual_template":template,
                   "counterfactual_changed_dimension":"D1",
                   "counterfactual_expected_difference":"One changes the compatibility requirement"}))
    (source / "scenarios.jsonl").write_text(
        "".join(d.canonical(r)+"\n" for r in scenarios))
    response=d.canonical({"verdict":"needs_context","summary":"Requires evidence",
                          "findings":[],"tests_to_run":["Decoder regression test"]})
    demos=[]
    for idx,row in enumerate(scenarios):
        demos.append({**row,"response":response,
                      "label_model":"openai:original-teacher",
                      "label_api_usage":{"input_tokens":100+idx,"output_tokens":40}})
    (source / "demonstrations.jsonl").write_text(
        "".join(d.canonical(r)+"\n" for r in demos))
    checked=[]
    for row in demos:
        checked.append({**row,"verifier":{
            "passed":True,
            "model":"openai:old-judge",
            "api_usage":{"input_tokens":180,"output_tokens":50}}})
    (source / "checked.jsonl").write_text(
        "".join(d.canonical(r)+"\n" for r in checked))
    _dump(source/"pairs_checked.jsonl",{"tag":tag,
        "api_usage":{"input_tokens":250,"output_tokens":45}})
    config={
        "analysis_model":"analysis","analysis_provider":"openai",
        "scenario_model":"scenarios","scenario_provider":"openai",
        "teacher_model":"original-teacher","teacher_provider":"openai",
        "judge_model":"old-judge","judge_provider":"openai",
        "reasoning_effort":"low","count":20,"max_api_calls":72,
        "max_total_tokens":80000,"max_output_tokens":5000,
        "analysis_max_output_tokens":8000,
    }
    _dump(source / "config.json",config)
    _dump(source / "manifest.json",{
        "schema_version":1,"status":"completed","config":config,
        "source_sha256":_sha(skill),
        "approvals":{phase:{"sha256":_sha(source/name)} for phase,name in
                     (("plan","plan.json"),("dimensions","dimensions.json"),
                      ("scenarios","scenarios.jsonl"))}})
    return source


class CostAndReplayTests(unittest.TestCase):
    def test_verifier_only_saves_teacher_calls_and_does_not_touch_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=completed_source(tmp)
            original_hash=_sha(source/"demonstrations.jsonl")
            experiment=Path(tmp)/"replay1"
            info=prepare_replay(source,experiment,mode="verifier_only",
                    judge_provider="openai",judge_model="new-judge")
            self.assertEqual(info["forecast"]["projected_paid_calls"],21)
            self.assertEqual(info["mode"],"verifier_only")
            self.assertEqual(info["forecast"]["estimated_total_usd_if_fully_priced"],None)
            self.assertEqual(_sha(experiment/"demonstrations.jsonl"),original_hash)
            self.assertEqual(_sha(source/"demonstrations.jsonl"),original_hash)
            self.assertFalse((experiment/"checked.jsonl").exists())
            self.assertEqual(inspect_replay(experiment)["next_phase"],"verification")
            self.assertEqual(inspect_replay(experiment)["usage"]["calls"],0)
            self.assertFalse(inspect_replay(experiment)["completed_phases"])

    def test_small_diagnostic_subset_saves_calls_and_preserves_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=completed_source(tmp)
            before=_sha(source/"scenarios.jsonl")
            out=Path(tmp)/"subset"
            info=prepare_replay(source,out,mode="verifier_only",
                judge_provider="openai",judge_model="new-judge",sample_size=6)
            self.assertEqual(info["scenario_count"],6)
            self.assertEqual(info["pair_count"],1)
            self.assertEqual(info["forecast"]["projected_paid_calls"],7)
            sample=core.rows_from(out/"scenarios.jsonl",require_response=False)
            self.assertEqual(len(sample),6)
            self.assertEqual(sum(r["bucket"]=="counterfactual" for r in sample),2)
            demos=core.rows_from(out/"demonstrations.jsonl")
            self.assertEqual([r["id"] for r in demos],[r["id"] for r in sample])
            manifest=json.loads((out/"replay_manifest.json").read_text())
            self.assertEqual(manifest["selection"]["kind"],
                             "diagnostic_subset_not_holdout")
            self.assertEqual(manifest["selection"]["original_count"],20)
            self.assertEqual(len(manifest["selection"]["selected_ids"]),6)
            self.assertEqual(_sha(source/"scenarios.jsonl"),before)
            self.assertEqual(inspect_replay(out)["next_phase"],"verification")
            with self.assertRaisesRegex(ValueError,"4 through"):
                prepare_replay(source,Path(tmp)/"too-small",mode="verifier_only",
                    judge_provider="openai",judge_model="new-judge",sample_size=2)

    def test_budget_planner_preview_and_small_replay_no_pair_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=completed_source(tmp)
            source_hash=_sha(source/"scenarios.jsonl")
            preview=plan_replay(source,mode="verifier_only",call_budget=1)
            self.assertEqual(preview["projected_paid_calls"],1)
            self.assertFalse(preview["selected_pair_tags"])
            self.assertEqual(preview["source_scenarios_sha256"],source_hash)
            self.assertFalse((Path(tmp)/"replay").exists())
            out=Path(tmp)/"replay"
            ready=prepare_replay(source,out,mode="verifier_only",
                judge_provider="openai",judge_model="new-judge",
                call_budget=1)
            self.assertEqual(ready["scenario_count"],1)
            self.assertEqual(ready["pair_count"],0)
            self.assertEqual(ready["forecast"]["projected_paid_calls"],1)
            self.assertNotIn("pair_review:historical_usage",
                             ready["forecast"]["missing_estimate_components"])
            # No user rate card was supplied, so a dollar total is unknown.
            self.assertIsNone(ready["forecast"]["estimated_total_usd_if_fully_priced"])
            manifest=json.loads((out/"replay_manifest.json").read_text())
            self.assertEqual(manifest["phases"],["verification","screen"])
            self.assertEqual(manifest["selection"]["planner"]["projected_paid_calls"],1)
            self.assertEqual(inspect_replay(out)["next_phase"],"verification")
            self.assertEqual(_sha(source/"scenarios.jsonl"),source_hash)
            with self.assertRaisesRegex(ValueError,"OR call_budget"):
                prepare_replay(source,Path(tmp)/"invalid",mode="verifier_only",
                    judge_provider="openai",judge_model="new-judge",
                    sample_size=6,call_budget=7)

    def test_previous_screen_hint_tampering_cannot_change_frozen_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=completed_source(tmp)
            baseline=plan_replay(source,mode="verifier_only",sample_size=6)
            (source/"screened.jsonl").write_text(
                '{not valid JSONL}\n',encoding="utf8")
            report=plan_replay(source,mode="verifier_only",sample_size=6)
            self.assertEqual(report["selected_ids"],baseline["selected_ids"])
            self.assertFalse(report["screen_hints_matched_source"])

    def test_full_mode_makes_new_teacher_and_verifier_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=completed_source(tmp)
            out=Path(tmp)/"new"
            result=prepare_replay(source,out,mode="teacher_and_verifier",
                judge_provider="deepseek",judge_model="judge",
                teacher_provider="openai",teacher_model="new-teacher")
            self.assertEqual(result["forecast"]["projected_paid_calls"],41)
            self.assertFalse((out/"demonstrations.jsonl").exists())
            self.assertEqual(inspect_replay(out)["next_phase"],"demonstrations")

    def test_fail_before_paid_calls_for_bad_budget_or_same_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=completed_source(tmp)
            dest=Path(tmp)/"bad"
            with self.assertRaisesRegex(ValueError,"at least 21"):
                prepare_replay(source,dest,mode="verifier_only",
                    judge_provider="openai",judge_model="new-judge",
                    max_api_calls=20)
            self.assertFalse(dest.exists())
            with self.assertRaisesRegex(ValueError,"same provider/model"):
                prepare_replay(source,dest,mode="verifier_only",
                    judge_provider="openai",judge_model="original-teacher")
            self.assertFalse(dest.exists())

    def test_deny_tampered_sources_and_dont_reuse_prepared_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=completed_source(tmp)
            out=Path(tmp)/"ready"
            prepare_replay(source,out,mode="verifier_only",
                judge_provider="openai",judge_model="new-judge")
            with self.assertRaises(FileExistsError):
                prepare_replay(source,out,mode="verifier_only",
                    judge_provider="openai",judge_model="new-judge")
            with self.assertRaisesRegex(ValueError,"cannot be inside"):
                prepare_replay(source,source/"subfolder",mode="verifier_only",
                    judge_provider="openai",judge_model="new-judge")
            (out/"SKILL.md").write_text("modified")
            with self.assertRaisesRegex(ValueError,"Frozen replay input was changed"):
                inspect_replay(out)
            self.assertTrue((source/"SKILL.md").exists())
            (source/"plan.json").write_text("tampered")
            with self.assertRaises(ValueError):
                prepare_replay(source,Path(tmp)/"other",mode="verifier_only",
                    judge_provider="openai",judge_model="new-judge")

    def test_no_unauthorized_duplicate_or_out_of_order_paid_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=completed_source(tmp)
            out=Path(tmp)/"experiment"
            prepare_replay(source,out,mode="verifier_only",
                judge_provider="openai",judge_model="new-judge")
            calls=[]
            def fake_runner(root,phase):
                calls.append(phase)
                if phase=="verification":
                    demos=core.rows_from(root/"demonstrations.jsonl")
                    checked=[{**r,"verifier":{"passed":True,
                               "api_usage":{"input_tokens":100,"output_tokens":20}}}
                             for r in demos]
                    (root/"checked.jsonl").write_text(
                        "".join(d.canonical(r)+"\n" for r in checked))
                if phase=="pair_review":
                    row={"tag":"cf31-fixture","passed":True,
                         "source_sha256":_sha(root/"checked.jsonl"),
                         "api_usage":{"input_tokens":100,"output_tokens":50}}
                    (root/"pairs_checked.jsonl").write_text(d.canonical(row)+"\n")
                if phase=="screen":
                    checked=core.rows_from(root/"checked.jsonl")
                    screened=[{**r,"quality_screen":{"passed":True,"issues":[],"warnings":[]},
                               "human_review":{"approved":False,"note":""}}
                              for r in checked]
                    (root/"screened.jsonl").write_text(
                        "".join(d.canonical(r)+"\n" for r in screened))
                return {"ok":True}
            with self.assertRaisesRegex(ValueError,"next incomplete"):
                run_replay_phase(out,"pair_review",runner=fake_runner)
            with self.assertRaisesRegex(ValueError,"authorize-billing"):
                run_replay_phase(out,"verification",runner=fake_runner)
            self.assertEqual(calls,[])
            a=run_replay_phase(out,"verification",runner=fake_runner,
                               authorize_billing=True)
            self.assertEqual(a["next_phase"],"pair_review")
            with self.assertRaisesRegex(ValueError,"next incomplete"):
                run_replay_phase(out,"verification",runner=fake_runner,
                                 authorize_billing=True)
            run_replay_phase(out,"pair_review",runner=fake_runner,
                             authorize_billing=True)
            run_replay_phase(out,"screen",runner=fake_runner)
            self.assertEqual(calls,["verification","pair_review","screen"])
            self.assertEqual(inspect_replay(out)["next_phase"],None)
            self.assertEqual(inspect_replay(out)["status"],
                             "complete_candidates_not_training_approved")
            self.assertEqual(inspect_replay(out)["usage"]["calls"],0)

    def test_pair_review_rejects_wrong_metadata_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=completed_source(tmp)
            out=Path(tmp)/"metadata-check"
            prepare_replay(source,out,mode="verifier_only",
                judge_provider="openai",judge_model="new-judge")
            def fake_runner(root,phase):
                if phase=="verification":
                    demos=core.rows_from(root/"demonstrations.jsonl")
                    checked=[{**r,"verifier":{"passed":True}} for r in demos]
                    (root/"checked.jsonl").write_text(
                        "".join(d.canonical(r)+"\n" for r in checked))
                elif phase=="pair_review":
                    wrong={"tag":"unrelated-pair","passed":True,
                           "source_sha256":"not-the-checked-file"}
                    (root/"pairs_checked.jsonl").write_text(d.canonical(wrong)+"\n")
                return {"phase":phase}
            run_replay_phase(out,"verification",runner=fake_runner,
                             authorize_billing=True)
            with self.assertRaisesRegex(ValueError,"pair reviews"):
                run_replay_phase(out,"pair_review",runner=fake_runner,
                                 authorize_billing=True)
            self.assertEqual(inspect_replay(out)["next_phase"],"pair_review")
            self.assertFalse(json.loads((out/"replay_manifest.json").read_text())
                             ["completed_output_hashes"].get("pair_review"))

    def test_explicit_partial_recovery_and_freeze_completed_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=completed_source(tmp)
            out=Path(tmp)/"partial_replay"
            prepare_replay(source,out,mode="verifier_only",
                judge_provider="openai",judge_model="new-judge")
            demos=core.rows_from(out/"demonstrations.jsonl")
            partial=[{**r,"verifier":{"passed":True}} for r in demos[:5]]
            (out/"checked.jsonl").write_text(
                "".join(d.canonical(row)+"\n" for row in partial))
            calls=[]
            def fake_resume(root,phase):
                calls.append(phase)
                completed=[{**r,"verifier":{"passed":True}}
                           for r in demos]
                (root/"checked.jsonl").write_text(
                    "".join(d.canonical(row)+"\n" for row in completed))
                return {"checked":20}
            with self.assertRaisesRegex(FileExistsError,"resume-partial"):
                run_replay_phase(out,"verification",
                    authorize_billing=True,runner=fake_resume)
            self.assertEqual(calls,[])
            run_replay_phase(out,"verification",
                authorize_billing=True,resume_partial=True,runner=fake_resume)
            self.assertEqual(calls,["verification"])
            self.assertEqual(inspect_replay(out)["next_phase"],"pair_review")
            with self.assertRaisesRegex(ValueError,"requires an existing"):
                run_replay_phase(out,"pair_review",
                    authorize_billing=True,resume_partial=True,runner=fake_resume)
            (out/"checked.jsonl").write_text("corrupted")
            with self.assertRaisesRegex(ValueError,"Completed replay output changed"):
                inspect_replay(out)

    def test_rates_are_explicit_and_incomplete_estimate_is_not_false_quote(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=completed_source(tmp)
            rates={
                "openai:new-judge":{
                    "input_usd_per_million":"1.25",
                    "output_usd_per_million":"5.00"}}
            quote=forecast_replay(source,mode="verifier_only",count=20,pairs=1,
                teacher_identity="openai:original-teacher",
                judge_identity="openai:new-judge",rate_card=rates)
            self.assertEqual(quote["projected_paid_calls"],21)
            self.assertEqual(quote["missing_estimate_components"],[])
            self.assertTrue(float(quote["estimated_total_usd_if_fully_priced"])>0)
            self.assertEqual(quote["phases"][0]["phase"],"verification")
            with self.assertRaisesRegex(ValueError,"nonnegative"):
                validate_rate_card({"model":{
                    "input_usd_per_million":-1,"output_usd_per_million":1}})
            partial=forecast_replay(source,mode="teacher_and_verifier",count=20,pairs=1,
                teacher_identity="openai:new-teacher",
                judge_identity="openai:new-judge",rate_card=rates)
            self.assertIsNone(partial["estimated_total_usd_if_fully_priced"])
            self.assertTrue(partial["missing_estimate_components"])

    def test_bad_price_or_missing_token_data_is_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=completed_source(tmp)
            (source/"pairs_checked.jsonl").unlink()
            quote=forecast_replay(source,mode="verifier_only",count=20,pairs=1,
                teacher_identity="openai:original-teacher",
                judge_identity="openai:new-judge")
            self.assertIn("pair_review:historical_usage",
                          quote["missing_estimate_components"])
            self.assertIsNone(quote["estimated_total_usd_if_fully_priced"])


if __name__=="__main__":
    unittest.main()
