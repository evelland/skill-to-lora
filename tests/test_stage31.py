"""Offline contract and integration tests. No network or GPU required."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from skill2lora import stage31_data as d, stage3_data as old, core

SKILL=Path(__file__).resolve().parents[1]/'skills'/'patch-review'/'SKILL.md'


class Stub:
    def __init__(self,model='test-teacher'):
        self.model=model;self.last_usage={'input_tokens':7,'output_tokens':14};self.n=0
        self.mode='good'

    def ask(self,*,instructions,user,schema,schema_name):
        self.n+=1
        if schema_name=='skill_behavior_dimensions':
            return {'dimensions':[
                {'id':'D1','name':'Severity of defect','description':'Different severity affects decisions',
                 'source_quote':'Prioritize demonstrable regressions over hypothetical stylistic concerns.',
                 'rule_ids':['R1'],'values':[
                     {'id':'v1','description':'Demonstrated major problem'},
                     {'id':'v2','description':'Minor style-only concern'}]},
                {'id':'D2','name':'Available evidence','description':'Whether the supplied diff provides proof',
                 'source_quote':'Every finding MUST be grounded in a specific changed line',
                 'rule_ids':['R1'],'values':[
                     {'id':'v1','description':'Self-contained diff sufficient'},
                     {'id':'v2','description':'Important evidence omitted'}]},
                {'id':'D3','name':'Risk area','description':'Different operations require different review reasoning',
                 'source_quote':'Check correctness, boundary conditions, state changes',
                 'rule_ids':['R1'],'values':[
                     {'id':'v1','description':'State change of application'},
                     {'id':'v2','description':'Boundary inputs and dates'}]},
            ],'universal_requirements':['R2'],'coverage_risks':['Semantics may not transfer to unseen APIs']}
        if schema_name=='skill_natural_cases':
            bucket=user.split(' user tasks. ')[0].split('distinct ')[-1]
            requested=int(user.split('Produce exactly ')[1].split(' genuinely')[0])
            result=[]
            for j in range(requested):
                name=f'file{self.n}-{j}.py'
                prompt=f'Could you inspect this {bucket} change? We have a runtime regression under realistic conditions.\n' \
                       f'```diff\n--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-old = 1\n+new = {self.n+j}\n```'
                vals=[{'dimension_id':'D1','value_id':'v1' if j%2 else 'v2'}]
                if bucket=='composition':vals.append({'dimension_id':'D2','value_id':'v1'})
                result.append({'prompt':prompt,'rule_ids':['R1'],'dimension_values':vals,
                               'state_facts':['A candidate runtime regression']})
            return {'cases':result}
        if schema_name=='skill_counterfactual_pairs':
            requested=int(user.split('Produce exactly ')[1].split(' COUNTERFACTUAL')[0])
            return {'pairs':[
                {'template':f'Please inspect this patch to a boundary check, case {self.n}-{j}. '
                            'The test suite is still unavailable. [[FACT]]\n'
                            '```diff\n--- a/check.py\n+++ b/check.py\n@@ -1 +1 @@\n-return x >= 0\n+return x > 0\n```',
                 'fact_a':'Zero input is valid for this workflow.',
                 'fact_b':'Zero input is invalid for this workflow.',
                 'changed_dimension_id':'D1','value_a':'v1','value_b':'v2',
                 'other_dimension_values':[{'dimension_id':'D2','value_id':'v1'}],
                 'rule_ids':['R1'],'common_state_facts':['One guard changed'],
                 'expected_difference':'Treatment of zero input should differ'} for j in range(requested)]}
        if schema_name=='skill_demonstration':
            return {'answer':json.dumps({'verdict':'approve','summary':'Reviewed the shown code change',
                                         'findings':[],'tests_to_run':['Test zero and nonzero inputs']}),
                    'uncertainties':[]}
        if schema_name=='demonstration_check':
            return {'passes':True,'critical_violation':False,'rule_coverage':['R1'],
                    'violations':[],'rationale':'The demonstration is plausible.'}
        if schema_name=='counterfactual_review':
            return {'passes':True,'single_material_change':True,
                    'both_responses_follow_skill':True,'violations':[],
                    'rationale':'One described input condition differs.'}
        raise AssertionError(schema_name)


def plan_at(tmp):
    path=Path(tmp)/'plan.json';txt=old.read_skill(SKILL)
    plan={'name':'patch-review','goal':'Review patch', 'output_mode':'json',
          'output_keys':['verdict','summary','findings','tests_to_run'],
          'rules':[{'id':'R1','requirement':'ground findings',
                    'source_quote':'Every finding MUST be grounded in a specific changed line'},
                   {'id':'R2','requirement':'follow format',
                    'source_quote':'Output ONLY one JSON object with exactly these keys:'}],
          'skill_sha256':old.sha_text(txt),'plan_version':1}
    path.write_text(json.dumps(plan))
    return path


class Stage31Tests(unittest.TestCase):
    def setup_run(self,tmp):
        plan=plan_at(tmp);dims=Path(tmp)/'dimensions.json'
        d.dimensions(SKILL,plan,dims,Stub())
        return plan,dims

    def test_dimensions_source_grounding_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan,dims=self.setup_run(tmp)
            loaded,_=d._load_dimensions(dims,SKILL,plan)
            self.assertEqual(len(loaded['dimensions']),3)
            obj=json.loads(dims.read_text());obj['dimensions'][0]['source_quote']='Invented quote'
            dims.write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError,'source anchoring'):
                d._load_dimensions(dims,SKILL,plan)

    def test_bad_analysis_draft_is_saved(self):
        class Bad(Stub):
            def ask(self,**kw):
                obj=super().ask(**kw)
                obj['dimensions'][0]['source_quote']='Invented quote'
                return obj
        with tempfile.TemporaryDirectory() as tmp:
            plan=plan_at(tmp)
            with self.assertRaises(ValueError):
                d.dimensions(SKILL,plan,Path(tmp)/'dimensions.json',Bad())
            self.assertEqual(len(list(Path(tmp).glob('dimensions.rejected-*.json'))),1)


    def test_explicit_draft_repair_fixes_unanchored_source_quote(self):
        class BadAnchor(Stub):
            def ask(self, **kwargs):
                candidate = super().ask(**kwargs)
                candidate['dimensions'][0]['source_quote'] = (
                    'This sentence was paraphrased and does not occur in the source.'
                )
                return candidate

        class CorrectAnchor(Stub):
            def __init__(self):
                super().__init__()
                self.seen_instructions = ''
            def ask(self, **kwargs):
                self.seen_instructions = kwargs['instructions']
                return super().ask(**kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            plan = plan_at(tmp)
            path = Path(tmp) / 'dimensions.json'
            bad = BadAnchor()
            with self.assertRaisesRegex(ValueError, 'lacks literal source anchoring'):
                d.dimensions(SKILL, plan, path, bad)
            self.assertEqual(bad.n, 1)  # No automatic paid quote-repair call
            drafts = list(Path(tmp).glob('dimensions.rejected-*.json'))
            self.assertEqual(len(drafts), 1)
            self.assertFalse(path.exists())
            corrected = CorrectAnchor()
            result = d.dimensions(SKILL, plan, path, corrected, repair_draft=drafts[0])
            self.assertEqual(corrected.n, 1)
            self.assertIn('exact, contiguous', corrected.seen_instructions)
            self.assertIn('source_quote', corrected.seen_instructions)
            self.assertEqual(result['dimensions'], 3)
            self.assertTrue(path.exists())
            data = json.loads(path.read_text())
            skill_text = old.read_skill(SKILL)
            self.assertTrue(all(
                item['source_quote'] in skill_text for item in data['dimensions']))

    def test_unknown_universal_refs_retry_once_and_preserve_draft(self):
        class Recover(Stub):
            def ask(self, **kwargs):
                result = super().ask(**kwargs)
                if self.n == 1:
                    result['universal_requirements'] = [
                        'Return only the required JSON fields', 'R99']
                return result
        with tempfile.TemporaryDirectory() as tmp:
            plan = plan_at(tmp)
            teacher = Recover()
            out = Path(tmp)/'dimensions.json'
            result = d.dimensions(SKILL, plan, out, teacher)
            self.assertEqual(teacher.n, 2)
            self.assertTrue(out.exists())
            self.assertEqual(len(result['rejected_drafts']), 1)
            rejected = json.loads(Path(result['rejected_drafts'][0]).read_text())
            self.assertEqual(rejected['status'], 'rejected_unverified')
            self.assertIn('R99', rejected['error'])
            self.assertIn('R2', json.loads(out.read_text())['universal_requirements'])

    def test_repair_saved_draft_makes_only_one_api_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = plan_at(tmp)
            candidate = Stub().ask(instructions='',user='',schema={},
                                   schema_name='skill_behavior_dimensions')
            candidate['universal_requirements'] = ['read-only behavior', 'R999']
            draft = Path(tmp)/'dimensions.rejected-old.json'
            draft.write_text(json.dumps({'status':'rejected_unverified',
                                         'candidate':candidate,
                                         'error':'Unknown universal-rule references'}))
            teacher = Stub()
            target = Path(tmp)/'dimensions.json'
            result = d.dimensions(SKILL, plan, target, teacher, repair_draft=draft)
            self.assertEqual(teacher.n, 1)
            self.assertTrue(target.exists())
            self.assertEqual(result['dimensions'], 3)

    def test_repair_rejects_stale_provenance_without_calling_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = plan_at(tmp)
            candidate = Stub().ask(instructions='',user='',schema={},
                                   schema_name='skill_behavior_dimensions')
            candidate['universal_requirements'] = ['nonexistent universal rule']
            draft = Path(tmp)/'bad.json'
            draft.write_text(json.dumps({'status':'rejected_unverified',
                                         'candidate':candidate,'skill_sha256':'wrong'}))
            teacher=Stub()
            with self.assertRaisesRegex(ValueError, 'incompatible skill_sha256'):
                d.dimensions(SKILL,plan,Path(tmp)/'dimensions.json',teacher,repair_draft=draft)
            self.assertEqual(teacher.n,0)

    def test_persistent_wrong_refs_do_not_publish_dimensions(self):
        class AlwaysWrong(Stub):
            def ask(self, **kwargs):
                result=super().ask(**kwargs)
                result['universal_requirements']=['not-an-R-id']
                return result
        with tempfile.TemporaryDirectory() as tmp:
            plan=plan_at(tmp)
            target=Path(tmp)/'dimensions.json'
            teacher=AlwaysWrong()
            with self.assertRaisesRegex(ValueError,'Unknown universal-rule references'):
                d.dimensions(SKILL,plan,target,teacher)
            self.assertEqual(teacher.n,2)
            self.assertFalse(target.exists())
            self.assertEqual(len(list(Path(tmp).glob('dimensions.rejected-*.json'))),1)

    def test_quota_and_dimension_assignments(self):
        self.assertEqual(d.quota(50), {'normal':8,'paraphrase':8,'composition':8,
                                       'boundary':8,'override':8,'counterfactual':10})
        self.assertEqual(sum(d.quota(20).values()),20)
        with self.assertRaises(ValueError):d.quota(9)
        with tempfile.TemporaryDirectory() as tmp:
            plan,dim=self.setup_run(tmp)
            dims,_=d._load_dimensions(dim,SKILL,plan)
            with self.assertRaises(ValueError):
                d.check_assignments([{'dimension_id':'D1','value_id':'v1'},
                                     {'dimension_id':'D1','value_id':'v2'}],dims)

    def test_reject_skill_contract_echo(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan,dim=self.setup_run(tmp);dims,p=d._load_dimensions(dim,SKILL,plan)
            case={'prompt':'Please review the code. Return only JSON with four keys: verdict, summary, findings, tests_to_run. ' \
                           'The function changed some logic in the sample.',
                  'dimension_values':[{'dimension_id':'D1','value_id':'v1'}],
                  'rule_ids':['R1'],'state_facts':['Code change']}
            with self.assertRaisesRegex(ValueError,'repeats'):
                d._check_case(case,dims,p,'normal')

    def test_pair_is_one_slot_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan,dim=self.setup_run(tmp);dims,p=d._load_dimensions(dim,SKILL,plan)
            pair=Stub().ask(instructions='',user='Produce exactly 1 COUNTERFACTUAL',
                            schema={},schema_name='skill_counterfactual_pairs')['pairs'][0]
            fixed,a,b=d._validate_pair(pair,dims,p)
            self.assertNotEqual(a,b)
            self.assertEqual(fixed,{'D2':'v1'})
            pair['template']=pair['template'].replace('[[FACT]]','[[FACT]] [[FACT]]')
            with self.assertRaisesRegex(ValueError,'one shared template'):
                d._validate_pair(pair,dims,p)

    def test_generation_resume_and_pair_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan,dims=self.setup_run(tmp);out=Path(tmp)/'scenarios.jsonl'
            ans=d.propose(SKILL,plan,dims,out,Stub(),count=50,per_batch=4)
            self.assertEqual(ans['count'],50)
            self.assertEqual(ans['pair_count'],5)
            rows=core.rows_from(out,False)
            self.assertEqual(Counterish(rows,'bucket')['composition'],8)
            self.assertTrue(all('return only JSON' not in r['prompt'].lower() for r in rows))
            tags={r['pair_tag'] for r in rows if r['pair_tag']}
            for t in tags:
                a,b=sorted([r for r in rows if r['pair_tag']==t],key=lambda x:x['counterfactual_variant'])
                self.assertEqual(a['counterfactual_template'],b['counterfactual_template'])
                self.assertEqual(a['prompt'],a['counterfactual_template'].replace('[[FACT]]',a['counterfactual_fact']))
            self.assertEqual(d.propose(SKILL,plan,dims,out,Stub(),count=50,resume=True)['count'],50)
            with self.assertRaises(FileExistsError):d.propose(SKILL,plan,dims,out,Stub(),count=50)

    def test_full_mock_pipeline_without_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan,dims=self.setup_run(tmp)
            root=Path(tmp)
            scenarios=root/'scenarios.jsonl';d.propose(SKILL,plan,dims,scenarios,Stub(),count=20)
            demos=root/'demos.jsonl';old.demonstrate(SKILL,plan,scenarios,demos,Stub())
            checked=root/'checked.jsonl';old.verify(SKILL,plan,demos,checked,Stub('independent'))
            pairs=root/'pairs.jsonl';ans=d.verify_pairs(SKILL,plan,dims,checked,pairs,Stub('pair-judge'))
            self.assertEqual(ans['pairs_checked'],2)
            self.assertEqual(d.verify_pairs(SKILL,plan,dims,checked,pairs,Stub(),resume=True)['pairs_checked'],2)
            screened=root/'screened.jsonl';report=d.screen_checked(SKILL,plan,dims,checked,screened,pair_reviews=pairs)
            self.assertEqual(report['count'],20)
            self.assertEqual(report['machine_pass'],20)
            self.assertEqual(report['human_approved'],0)
            qa=d.audit(screened,dims,out=root/'audit.json')
            self.assertEqual(qa['count'],20)
            self.assertEqual(qa['pair_count'],2)
            self.assertTrue((root/'audit.md').is_file())
            review=root/'review.jsonl';old.review_template(screened,review)
            self.assertFalse(any(r['human_review']['approved'] for r in core.rows_from(review)))

    def test_screen_rejects_invented_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan,dims=self.setup_run(tmp)
            scenarios=Path(tmp)/'cases';d.propose(SKILL,plan,dims,scenarios,Stub(),count=20)
            demos=Path(tmp)/'demos';old.demonstrate(SKILL,plan,scenarios,demos,Stub())
            checked=Path(tmp)/'checked';old.verify(SKILL,plan,demos,checked,Stub('verifier'))
            rows=core.rows_from(checked)
            rows[0]['response']=json.dumps({'verdict':'request_changes',
                'summary':'I ran the tests and verified they passed','findings':[
                  {'file':'not-in-diff.py','location':'@@ -1 +1 @@','severity':'major',
                   'problem':'A regression','evidence':'Test run proved the issue',
                   'suggested_fix':'Revert'}], 'tests_to_run':[]})
            with open(checked,'w') as fh:
                for r in rows:fh.write(old.canonical(r)+'\n')
            out=Path(tmp)/'screen';d.screen_checked(SKILL,plan,dims,checked,out)
            first=core.rows_from(out)[0]
            self.assertFalse(first['quality_screen']['passed'])
            self.assertIn('finding_file_not_in_supplied_diff',first['quality_screen']['issues'])
            self.assertIn('unverified_execution_claim',first['quality_screen']['issues'])

    def test_counterfactual_pair_judge_failure_blocks_screen(self):
        class BadPair(Stub):
            def ask(self,**kw):
                val=super().ask(**kw)
                if kw['schema_name']=='counterfactual_review':
                    val['passes']=False;val['violations']=['Several material facts changed']
                return val
        with tempfile.TemporaryDirectory() as tmp:
            plan,dims=self.setup_run(tmp)
            root=Path(tmp)
            scenarios=root/'s';d.propose(SKILL,plan,dims,scenarios,Stub(),count=20)
            demos=root/'d';old.demonstrate(SKILL,plan,scenarios,demos,Stub())
            checked=root/'c';old.verify(SKILL,plan,demos,checked,Stub('other'))
            pair=root/'p';d.verify_pairs(SKILL,plan,dims,checked,pair,BadPair('pair-judge'))
            screen=root/'s2';d.screen_checked(SKILL,plan,dims,checked,screen,pair_reviews=pair)
            cf=[r for r in core.rows_from(screen) if r['bucket']=='counterfactual']
            self.assertEqual(len(cf),4)
            self.assertTrue(all(not r['quality_screen']['passed'] for r in cf))

    def test_pair_review_provenance_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan,dims=self.setup_run(tmp)
            root=Path(tmp);scenarios=root/'s'
            d.propose(SKILL,plan,dims,scenarios,Stub(),count=20)
            demo=root/'d';old.demonstrate(SKILL,plan,scenarios,demo,Stub())
            checked=root/'c';old.verify(SKILL,plan,demo,checked,Stub('other'))
            wrong=root/'wrong-pairs';wrong.write_text(json.dumps({'tag':'bogus','passed':True,
                                             'source_sha256':'wrong'})+'\n')
            with self.assertRaisesRegex(ValueError,'different verified dataset'):
                d.screen_checked(SKILL,plan,dims,checked,root/'screen',pair_reviews=wrong)


def Counterish(rows,key):
    from collections import Counter
    return Counter(x[key] for x in rows)

if __name__=='__main__':unittest.main()
