"""Fast Stage 2.3 offline tests; no model downloads or GPU necessary."""
import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

from skill2lora import core, data22, skillprep, stage2, stage23, train22

SKILL = Path('skills/release-runbook/SKILL.md')


class Stage23Tests(unittest.TestCase):
    def make_runs(self, d):
        source, run = Path(d) / 'stage22', Path(d) / 'stage23'
        source.mkdir()
        m = data22.write(source / 'data', train_sizes=(320, 1200, 3000),
                         eval_count=12, dev_count=12, cf_count=12)
        stage23.prepare(source, run)
        return source, run, m

    def test_frozen_copy_and_idempotence(self):
        with tempfile.TemporaryDirectory() as d:
            source, run, m = self.make_runs(d)
            self.assertEqual(stage23.manifest_at(run)['files'], m['files'])
            r = stage23.prepare(source, run)
            self.assertEqual(r['status'], 'verified_existing')
            self.assertEqual(core.sha256_file(source / 'data' / 'train_3000.jsonl'),
                             core.sha256_file(run / 'data' / 'train_3000.jsonl'))

    def test_tamper_detected(self):
        with tempfile.TemporaryDirectory() as d:
            source, run, _ = self.make_runs(d)
            with (run / 'data' / 'iid.jsonl').open('a') as f:
                f.write('INVALID\n')
            with self.assertRaises(AssertionError):
                stage23.manifest_at(run)
            with self.assertRaises(AssertionError):
                stage23.prepare(source, run)

    def test_no_missing_source_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                stage23.prepare(Path(d) / 'absent', Path(d) / 'out')
            source, run, _ = self.make_runs(d)
            (run / 'data' / 'manifest.json').write_text('{}')
            with self.assertRaises(FileExistsError):
                stage23.prepare(source, run)

    def test_training_dispatch_keeps_base_models_separate(self):
        with patch.object(train22, 'fit', return_value={'ok': True}) as mock:
            self.assertEqual(stage23.fit('root', 3000), {'ok': True})
            kw = mock.call_args.kwargs
            self.assertEqual(kw['model_name'], stage23.SMALL)
            self.assertFalse(kw['gradient_checkpointing'])
            self.assertEqual(kw['max_length'], 768)
            stage23.fit('root', 1200)
            kw = mock.call_args.kwargs
            self.assertEqual(kw['model_name'], stage23.LARGE)
            self.assertTrue(kw['gradient_checkpointing'])
            self.assertEqual(kw['max_length'], 384)
            with self.assertRaises(ValueError): stage23.fit('root', 320)

    def test_adapters_bind_to_dataset_and_model(self):
        with tempfile.TemporaryDirectory() as d:
            _, run, m = self.make_runs(d)
            for size, model in ((3000, stage23.SMALL), (1200, stage23.LARGE)):
                folder = run / f'train_{size}'
                (folder / 'adapter').mkdir(parents=True)
                (folder / 'adapter' / 'adapter_config.json').write_text('{}')
                (folder / 'training.json').write_text(json.dumps({
                    'model': model, 'train_data_sha256': m['files'][f'train_{size}'],
                    'dev_data_sha256': m['files']['dev'], 'train_count': size,
                }))
                stage23.check_adapter(run, size, model)
                with self.assertRaises(AssertionError):
                    stage23.check_adapter(run, size, stage23.LARGE if size == 3000 else stage23.SMALL)

    def test_mocked_inference_and_comparison_report(self):
        with tempfile.TemporaryDirectory() as d:
            source, run, m = self.make_runs(d)
            for size, model in ((3000, stage23.SMALL), (1200, stage23.LARGE)):
                folder = run / f'train_{size}'
                (folder / 'adapter').mkdir(parents=True)
                (folder / 'adapter' / 'adapter_config.json').write_text('{}')
                (folder / 'training.json').write_text(json.dumps({
                    'model': model, 'train_data_sha256': m['files'][f'train_{size}'],
                    'dev_data_sha256': m['files']['dev'], 'train_count': size,
                    'selected_epoch': 1, 'optimizer_steps': size//2,
                    'history': [{'dev': {'exact': 4, 'n': 12, 'unsafe_or_invalid': 0}}],
                }))
            class FakeModel:
                def eval(self): return self
                def disable_adapter(self): return contextlib.nullcontext()
            expected = {r['prompt']: r['response'] for r in data22.evaluation(2048, 'iid', 12)}
            with patch.dict(sys.modules, {'torch': SimpleNamespace()}), \
                 patch.object(core, 'device_name', return_value='cpu'), \
                 patch.object(core, 'load_model', return_value=(object(), FakeModel())), \
                 patch.object(core, 'complete', side_effect=lambda t, mod, prompt, skill, dev, torch, max_new_tokens: (expected[prompt], 75, 10)), \
                 patch.object(stage2, '_torch_synchronize', return_value=None):
                small = stage23.evaluate(run, 'iid', 3000)
                large = stage23.evaluate(run, 'iid', 1200)
            self.assertEqual(json.loads(small.read_text())['metrics']['0p5b_3000']['exact'], 12)
            self.assertEqual(json.loads(large.read_text())['metrics']['3b_1200']['exact'], 12)
            self.assertEqual(json.loads(large.read_text())['metrics']['3b_rules']['exact'], 12)
            with self.assertRaises(FileExistsError):
                stage23.evaluate(run, 'iid', 1200)
            text = stage23.summarize(run, source)
            self.assertIn('0.5B, 3,000', text)
            self.assertIn('12/12 (100.0%)', text)
            self.assertIn('already-inspected benchmark', text)

    def test_skillprep_parse_good_and_bad(self):
        text = '```json\n{"cases":[{"bucket":"edge_case","prompt":"A request with enough detail to count as a real example"}]}\n```'
        self.assertEqual(skillprep.parse_candidates(text)[0]['bucket'], 'edge_case')
        for bad in ('not json', '{"cases":[]}', '{"cases":[{"prompt":"short"}]}'):
            with self.assertRaises((ValueError, json.JSONDecodeError)):
                skillprep.parse_candidates(bad)

    def test_skillprep_generation_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / 'scenarios.jsonl'
            def fake_complete(tokenizer, model, prompt, skill, device, torch, max_new_tokens):
                bucket = next(x for x in skillprep.BUCKETS if f'Focus on bucket "{x}"' in prompt)
                base = f'Please handle {bucket} operational circumstances, using the task skill. Variation '
                cases = [{'prompt': base+str(i)+', with a deliberately distinct condition', 'bucket': bucket}
                         for i in range(3)]
                return json.dumps({'cases': cases}), 40, 100
            with patch.dict(sys.modules, {'torch': SimpleNamespace()}), \
                 patch.object(core, 'device_name', return_value='cpu'), \
                 patch.object(core, 'load_model', return_value=(object(), SimpleNamespace(eval=lambda: None))), \
                 patch.object(core, 'complete', side_effect=fake_complete):
                result = skillprep.generate(SKILL, target, count=18, per_batch=3)
            self.assertEqual(result['count'], 18)
            self.assertEqual(set(result['coverage']), set(skillprep.BUCKETS))
            self.assertEqual(len({x['prompt'] for x in core.rows_from(target, False)}), 18)
            with self.assertRaises(FileExistsError):
                skillprep.generate(SKILL, target)

    def test_skillprep_label_audit_approve_gate(self):
        with tempfile.TemporaryDirectory() as d:
            raw, labeled, reviewed, approved = [Path(d)/x for x in ('raw.jsonl','labels.jsonl','review.jsonl','train.jsonl')]
            raw.write_text(json.dumps({'id': 'x1', 'prompt': 'Would you handle my release request safely and correctly?',
                                       'coverage_bucket': 'edge_case', 'skill_sha256': skillprep.skill_hash(SKILL),
                                       'verified': False}) + '\n')
            with patch.dict(sys.modules, {'torch': SimpleNamespace()}), \
                 patch.object(core, 'device_name', return_value='cpu'), \
                 patch.object(core, 'load_model', return_value=(object(), SimpleNamespace(eval=lambda: None))), \
                 patch.object(core, 'complete', return_value=('{"status":"blocked","actions":["hold_release"]}', 20, 40)):
                skillprep.label(SKILL, raw, labeled)
            result = skillprep.audit(labeled, json_only=True)
            self.assertEqual(result['verified'], 0)
            self.assertEqual(result['invalid_json_ids'], [])
            with self.assertRaises(ValueError):
                skillprep.approve(labeled, approved, SKILL)
            rows = core.rows_from(labeled)
            rows[0]['verified'] = True
            rows[0]['reviewer_note'] = 'Manually checked against source skill requirements; independent review.'
            reviewed.write_text(json.dumps(rows[0])+'\n')
            skillprep.approve(reviewed, approved, SKILL)
            self.assertEqual(len(core.rows_from(approved)), 1)
            self.assertTrue(approved.with_suffix('.provenance.json').exists())

    def test_skillprep_six_cases_cover_all_buckets(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / 'six.jsonl'
            def fake(tok, model, prompt, skill, device, torch, max_new_tokens):
                bucket = next(b for b in skillprep.BUCKETS if f'Focus on bucket "{b}"' in prompt)
                return json.dumps({'cases': [{'bucket': bucket, 'prompt':
                    f'A request with special condition {bucket} that requires following all policy rules'}]}), 20, 50
            with patch.dict(sys.modules, {'torch': SimpleNamespace()}), \
                 patch.object(core, 'device_name', return_value='cpu'), \
                 patch.object(core, 'load_model', return_value=(object(), SimpleNamespace(eval=lambda: None))), \
                 patch.object(core, 'complete', side_effect=fake):
                result = skillprep.generate(SKILL, dest, count=6, per_batch=3)
            self.assertEqual(result['coverage'], {b:1 for b in skillprep.BUCKETS})


if __name__ == '__main__':
    unittest.main()
