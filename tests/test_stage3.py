from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import contextlib
import sys

from skill2lora import core, stage3_data as d, stage3_train as train
from skill2lora.stage3_teacher import (OpenAITeacher, TeacherError,
                                        PLAN_SCHEMA, _extract_text)

SKILL = Path(__file__).resolve().parents[1] / 'skills' / 'patch-review' / 'SKILL.md'


class FakeTeacher:
    def __init__(self, model='teacher', mode='pass'):
        self.model = model
        self.last_usage = {'input_tokens': 42, 'output_tokens': 27}
        self.mode = mode
        self.n = 0

    def ask(self, *, instructions, user, schema, schema_name):
        self.n += 1
        if schema_name == 'skill_analysis':
            return {'name': 'patch-review', 'goal': 'Review patch text',
                    'output_mode': 'json', 'output_contract': 'Exact JSON keys',
                    'output_keys': ['verdict','summary','findings','tests_to_run'],
                    'rules': [
                        {'id':'R1','requirement':'No invented evidence',
                         'source_quote':'Every finding MUST be grounded in a specific changed line'},
                        {'id':'R2','requirement':'No pretending to run',
                         'source_quote':'Never claim to have run tests'},
                        {'id':'R3','requirement':'Decide severity',
                         'source_quote':'If a convincing critical or major regression is present'},
                    ], 'failure_modes':['hallucinated issue'],
                    'success_criteria':['Correct, grounded JSON'], 'ambiguous_points': []}
        if schema_name == 'skill_scenarios':
            bucket = user.split('for bucket ')[1].split('.')[0]
            needed = int(user.split('Create exactly ')[1].split(' distinct')[0])
            rules = ['R1','R2','R3'] if bucket == 'composition' else ['R1']
            return {'cases': [{'prompt':f'Please review this {bucket} patch scenario #{self.n}-{i} with '
                                        'a specific updated function and modified inputs.',
                               'bucket':bucket, 'rule_ids':rules,
                               'state_facts':['Changed a function signature'],
                               'pair_tag':''} for i in range(needed)]}
        if schema_name == 'skill_demonstration':
            return {'answer': json.dumps({'verdict':'needs_context', 'summary':'A patch was supplied',
                                          'findings':[], 'tests_to_run':['Check the patch behavior']}),
                    'uncertainties':[]}
        if schema_name in ('demonstration_check', 'skill_evaluation'):
            return {'passes': self.mode == 'pass', 'critical_violation':self.mode != 'pass',
                    'rule_coverage':['R1'], 'violations': [] if self.mode == 'pass' else ['insufficient evidence'],
                    'diagnostic_findings': [] if self.mode == 'pass' else [{
                        'kind': 'inadequate_evidence', 'severity': 'material',
                        'rule_ids': ['R1'], 'evidence': 'A required claim lacks support',
                        'recommendation': 'Provide the missing evidence or qualify the claim',
                    }],
                    'rationale':'Compared response to stated requirements'}
        raise AssertionError('Unexpected schema')


class Stage3Tests(unittest.TestCase):
    def setup_plan(self, base):
        plan_path = Path(base) / 'plan.json'
        d.analyze(SKILL, plan_path, FakeTeacher())
        return plan_path

    def test_analysis_rule_count_retry_preserves_invalid_draft(self):
        class OverflowOnce(FakeTeacher):
            def ask(self, **kwargs):
                result = super().ask(**kwargs)
                if kwargs['schema_name'] == 'skill_analysis' and self.n == 1:
                    result['rules'] = [
                        {'id': f'R{i}', 'requirement': f'Detail {i}',
                         'source_quote': 'Never claim to have run tests'}
                        for i in range(1, 32)]
                return result

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'plan.json'
            teacher = OverflowOnce()
            info = d.analyze(SKILL, out, teacher)
            self.assertEqual(teacher.n, 2)
            self.assertEqual(info['rules'], 3)
            self.assertEqual(len(info['rejected_analysis_drafts']), 1)
            draft = Path(info['rejected_analysis_drafts'][0])
            self.assertEqual(len(json.loads(draft.read_text())['candidate']['rules']), 31)
            self.assertEqual(len(d.load_plan(out, SKILL)['rules']), 3)

    def test_analysis_repeated_invalid_counts_fail_with_drafts(self):
        class AlwaysEmpty(FakeTeacher):
            def ask(self, **kwargs):
                result = super().ask(**kwargs)
                if kwargs['schema_name'] == 'skill_analysis':
                    result['rules'] = []
                return result

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'plan.json'
            teacher = AlwaysEmpty()
            with self.assertRaisesRegex(ValueError, 'got 0'):
                d.analyze(SKILL, out, teacher)
            self.assertFalse(out.exists())
            self.assertEqual(teacher.n, 2)
            drafts = list(Path(tmp).glob('plan.analysis-draft-*.json'))
            self.assertEqual(len(drafts), 1)
            self.assertEqual(json.loads(drafts[0].read_text())['status'], 'rejected_unverified')

    def test_analysis_bad_quotes_not_retried_and_saved(self):
        class BadQuote(FakeTeacher):
            def ask(self, **kwargs):
                result = super().ask(**kwargs)
                if kwargs['schema_name'] == 'skill_analysis':
                    result['rules'][0]['source_quote'] = 'Not a real quote from the skill'
                return result

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'plan.json'
            teacher = BadQuote()
            with self.assertRaisesRegex(ValueError, 'quotes'):
                d.analyze(SKILL, out, teacher)
            self.assertEqual(teacher.n, 1)
            self.assertFalse(out.exists())
            self.assertEqual(len(list(Path(tmp).glob('plan.analysis-draft-*.json'))), 1)

    def test_analysis_existing_plan_does_not_make_billable_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'plan.json'
            out.write_text('{}')
            teacher = FakeTeacher()
            with self.assertRaises(FileExistsError):
                d.analyze(SKILL, out, teacher)
            self.assertEqual(teacher.n, 0)

    def test_transport_structured_payload_and_key_not_recorded(self):
        def fake_transport(body):
            self.assertFalse(body['store'])
            self.assertEqual(body['text']['format']['type'], 'json_schema')
            self.assertTrue(body['text']['format']['strict'])
            self.assertEqual(body['model'], 'gpt-test')
            return {'status':'completed', 'output':[
                {'type':'reasoning', 'summary':[]},
                {'type':'message','content':[{'type':'output_text','text':'{"ok":true}'}]}],
                'usage': {'input_tokens': 3, 'output_tokens': 4}}
        t = OpenAITeacher('gpt-test', transport=fake_transport)
        with patch.dict(os.environ, {}, clear=True):
            result = t.ask(instructions='Return JSON', user='hello', schema=PLAN_SCHEMA,
                           schema_name='test_schema')
        self.assertEqual(result, {'ok': True})
        self.assertEqual(t.last_usage['input_tokens'], 3)
        with self.assertRaises(TeacherError):
            _extract_text({'status':'incomplete','output':[]})

    def test_no_api_key_fails_closed(self):
        t = OpenAITeacher('gpt-test')
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(TeacherError):
            t.ask(instructions='x', user='x', schema=PLAN_SCHEMA, schema_name='x')

    def test_plan_quote_grounding_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.setup_plan(tmp)
            self.assertEqual(len(d.load_plan(p, SKILL)['rules']), 3)
            bad = json.loads(p.read_text())
            bad['rules'][0]['source_quote'] = 'Quote that does not exist'
            Path(tmp,'other.json').write_text(json.dumps(bad))
            with self.assertRaises(ValueError): d.load_plan(Path(tmp,'other.json'), SKILL)
            bad = json.loads(p.read_text()); bad['skill_sha256'] = 'bad'
            Path(tmp,'bad.json').write_text(json.dumps(bad))
            with self.assertRaises(ValueError): d.load_plan(Path(tmp,'bad.json'), SKILL)

    def test_proposal_coverage_duplicate_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.setup_plan(tmp)
            path = Path(tmp)/'cases.jsonl'
            result = d.propose(SKILL, plan, path, FakeTeacher(), count=18, per_batch=3)
            self.assertEqual(result['count'], 18)
            self.assertEqual(set(result['buckets']), set(d.BUCKETS))
            self.assertEqual(len(set(r['prompt'] for r in core.rows_from(path, False))), 18)
            self.assertEqual(d.propose(SKILL, plan, path, FakeTeacher(),
                                       count=18, resume=True)['count'], 18)
            with self.assertRaises(FileExistsError):
                d.propose(SKILL, plan, path, FakeTeacher(), count=18)

    def test_generate_label_verify_human_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.setup_plan(tmp)
            paths = [Path(tmp)/name for name in ('cases.jsonl','demo.jsonl','checked.jsonl',
                                                 'review.jsonl','approved.jsonl')]
            cases, demos, checked, review, approved = paths
            d.propose(SKILL, plan, cases, FakeTeacher(), count=18)
            d.demonstrate(SKILL, plan, cases, demos, FakeTeacher())
            self.assertEqual(d.audit(demos, plan, SKILL)['labeled'],18)
            with self.assertRaises(ValueError):
                d.verify(SKILL, plan, demos, checked, FakeTeacher())
            d.verify(SKILL, plan, demos, checked, FakeTeacher('independent'))
            d.review_template(checked, review)
            with self.assertRaises(ValueError): d.approve(SKILL, plan, review, approved)
            rows = core.rows_from(review)
            for row in rows:
                row['human_review'] = {'approved':True,
                                       'note':'Manually inspected answer and evidence against the skill.'}
            review.write_text(''.join(d.canonical(x)+'\n' for x in rows))
            self.assertEqual(d.approve(SKILL, plan, review, approved)['approved'],18)
            self.assertEqual(len(core.rows_from(approved)),18)
            with self.assertRaises(FileExistsError):d.approve(SKILL, plan, review, approved)

    def test_placeholder_human_signoff_does_not_release_training_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.setup_plan(tmp)
            root = Path(tmp)
            cases = root/'cases.jsonl'
            d.propose(SKILL,plan,cases,FakeTeacher(),count=12)
            demos = root/'demos.jsonl'
            d.demonstrate(SKILL,plan,cases,demos,FakeTeacher())
            checked = root/'checked.jsonl'
            d.verify(SKILL,plan,demos,checked,FakeTeacher('independent'))
            review = root/'review.jsonl'
            d.review_template(checked,review)
            rows = core.rows_from(review)
            for row in rows:
                row['human_review'] = {
                    'approved': True, 'note': 'xxxxxxxxxxxxxxxxxxxx'}
            review.write_text(''.join(d.canonical(row)+'\n' for row in rows))
            approved = root/'approved.jsonl'
            with self.assertRaisesRegex(ValueError, 'placeholder'):
                d.approve(SKILL,plan,review,approved)
            self.assertFalse(approved.exists())

    def test_json_contract_and_verifier_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.setup_plan(tmp)
            p = Path(tmp)/'raw.jsonl'
            d.propose(SKILL, plan, p, FakeTeacher(), count=12)
            class InvalidLabel(FakeTeacher):
                def ask(self, **kw):
                    return {'answer':'{not json}', 'uncertainties': []}
            with self.assertRaises(ValueError):
                d.demonstrate(SKILL, plan, p, Path(tmp)/'bad.jsonl', InvalidLabel())
            # Partial output must never be considered verified.
            self.assertEqual(Path(tmp,'bad.jsonl').read_text(), '')

    def test_group_split_no_semantic_signature_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.setup_plan(tmp)
            root = Path(tmp)
            approved = root/'approved.jsonl'
            entries = []
            for i, ruleids in enumerate([['R1'],['R2'],['R3'],
                                         ['R1','R2'],['R1','R3'],['R2','R3']]):
                entries.append({'id':f'id-{i}', 'prompt':f'Review scenario {i} with meaningful '
                                'context about a modified function and its test constraints.',
                                'response': '{"verdict":"approve","summary":"ok","findings":[],"tests_to_run":[]}',
                                'bucket': 'composition' if len(ruleids)>1 else 'normal',
                                'rule_ids':ruleids, 'signature':ruleids, 'pair_tag':''})
            approved.write_text(''.join(d.canonical(x)+'\n' for x in entries))
            d.write_json(approved.with_suffix('.provenance.json'), {
                'output_sha256':core.sha256_file(approved),
                'skill_sha256':d.load_plan(plan,SKILL)['skill_sha256'],
                'plan_sha256':core.sha256_file(plan)})
            result = d.split_approved(approved, root/'split',plan,SKILL)
            self.assertEqual(sum(result['counts'].values()),6)
            d.verify_split(root/'split',plan,SKILL)
            with (root/'split'/'test.jsonl').open('a') as f: f.write('X\n')
            with self.assertRaises(ValueError): d.verify_split(root/'split',plan,SKILL)

    def test_unapproved_dataset_cannot_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.setup_plan(tmp)
            with self.assertRaises(FileNotFoundError):
                train.fit(Path(tmp)/'missing', SKILL, plan, Path(tmp)/'adapter')

    def test_seed_import_provenance_and_user_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.setup_plan(tmp)
            raw = Path(tmp)/'my_tasks.jsonl'
            originals = [{'id':'p1','prompt':'Please review this patch to a function with changed return values and runtime inputs.',
                          'rule_ids':['R1'], 'state_facts':['Function return value changes'],
                          'bucket':'normal', 'source_group':'real-pr-123'}]
            raw.write_text(''.join(json.dumps(r)+'\n' for r in originals))
            output = Path(tmp)/'imported.jsonl'
            d.import_cases(SKILL,plan,raw,output)
            row = core.rows_from(output,False)[0]
            self.assertEqual(row['origin_group'],'real-pr-123')
            self.assertEqual(row['generator_model'],'human_supplied_seed')
            self.assertEqual(row['plan_sha256'],core.sha256_file(plan))

    def test_resume_from_empty_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.setup_plan(tmp)
            path = Path(tmp)/'empty.jsonl'
            path.touch()
            # Simulates a process interrupted between creating the output and
            # completing the first billed API request.
            result = d.propose(SKILL,plan,path,FakeTeacher(),count=12,resume=True)
            self.assertEqual(result['count'],12)

    def test_model_judged_evaluation_is_separate_from_exact_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = self.setup_plan(tmp)
            source = Path(tmp)/'eval.json'
            row={'id':'example1', 'prompt':'Review an inline unified diff for a modified function.',
                 'expected':'{}', 'bucket':'normal', 'rule_ids':['R1']}
            for arm in ('base','full_skill','adapter'):
                row[arm]={'response':'{}', 'exact_match':True, 'input_tokens':100,'output_tokens':2}
            source.write_text(json.dumps({'skill_sha256':d.load_plan(plan,SKILL)['skill_sha256'],
                                           'rows':[row]}))
            result = train.score_eval(source, SKILL, plan, Path(tmp)/'judged.jsonl',FakeTeacher('judge'))
            self.assertEqual(result['scores']['adapter']['passed'],1)
            self.assertEqual(result['scores']['full_skill']['total'],1)
            with self.assertRaises(FileExistsError):
                train.score_eval(source, SKILL,plan, Path(tmp)/'judged.jsonl', FakeTeacher('judge'))
            resumed = train.score_eval(source, SKILL,plan, Path(tmp)/'judged.jsonl',
                                        FakeTeacher('judge'),resume=True)
            self.assertEqual(resumed['scores'],result['scores'])

    def test_mock_model_evaluation_produces_all_three_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = self.setup_plan(tmp)
            approved = root/'approved.jsonl'
            response = '{"verdict":"approve","summary":"ok","findings":[],"tests_to_run":[]}'
            entries = []
            for i, ids in enumerate([['R1'],['R2'],['R3'],['R1','R2'],['R1','R3'],['R2','R3']]):
                entries.append({'id':f'id-{i}', 'prompt':f'Review scenario {i} with a changed function, '
                                'incoming arguments and detailed test expectations.',
                                'response':response, 'bucket':'composition' if len(ids)>1 else 'normal',
                                'rule_ids':ids, 'signature':ids, 'pair_tag':'', 'origin_group':str(i)})
            approved.write_text(''.join(d.canonical(x)+'\n' for x in entries))
            d.write_json(approved.with_suffix('.provenance.json'), {
                'output_sha256':core.sha256_file(approved),
                'skill_sha256':d.load_plan(plan,SKILL)['skill_sha256'],
                'plan_sha256':core.sha256_file(plan)})
            d.split_approved(approved, root/'split', plan, SKILL)
            adapter = root/'adapter'
            adapter.mkdir()
            manifest_sha = core.sha256_file(root/'split'/'manifest.json')
            (adapter/'training.json').write_text(json.dumps({
                'frozen_manifest_sha256':manifest_sha,
                'base_model':'Qwen/Qwen2.5-3B-Instruct',
                'skill_sha256':d.load_plan(plan,SKILL)['skill_sha256']}))
            class FakeModel:
                def eval(self): return self
                def disable_adapter(self): return contextlib.nullcontext()
            with patch.dict(sys.modules, {'torch':SimpleNamespace()}), \
                 patch.object(core,'device_name', return_value='cpu'), \
                 patch.object(core,'load_model',return_value=(object(),FakeModel())), \
                 patch.object(core,'complete',return_value=(response, 37, 21)):
                result = train.evaluate(root/'split',SKILL,plan,adapter,root/'results.json')
            self.assertEqual(result['metrics']['adapter']['exact'],1)
            self.assertEqual(result['metrics']['full_skill']['n'],1)
            with self.assertRaises(FileExistsError):
                train.evaluate(root/'split',SKILL,plan,adapter,root/'results.json')

    def test_schema_contains_required_properties(self):
        self.assertEqual(set(PLAN_SCHEMA['required']),set(PLAN_SCHEMA['properties']))
        self.assertFalse(PLAN_SCHEMA['additionalProperties'])


if __name__ == '__main__':
    unittest.main()
