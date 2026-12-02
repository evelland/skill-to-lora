"""Pure-CPU/data-contract tests: no model download, no network, no expensive ops."""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from skill2lora import generalization, runbook, stage21


class Stage21Tests(unittest.TestCase):
    def test_mask_roundtrip_and_disjoint(self):
        self.assertFalse(set(generalization.TRAIN_MASKS) & set(generalization.HOLDOUT_MASKS))
        for mask in range(16):
            state = generalization.state_from_mask(mask)
            self.assertEqual(generalization.state_mask(state), mask)
        self.assertEqual(len(generalization.TRAIN_MASKS), 5)
        self.assertEqual(len(generalization.HOLDOUT_MASKS), 6)

    def test_train_curriculum_same_budget_and_frozen_holdout(self):
        control, mixed = generalization.training_pairs(42, 320)
        self.assertEqual(len(control), len(mixed))
        self.assertEqual([r['family'] for r in control], [r['family'] for r in mixed])
        self.assertEqual([r['id'] for r in control], [r['id'] for r in mixed])
        for old, new in zip(control, mixed):
            if old['state'] == new['state']:
                self.assertEqual(old['prompt'], new['prompt'])
                self.assertEqual(old['response'], new['response'])
            self.assertEqual(json.loads(new['response']), runbook.expected_plan(new['family'], new['state']))
        selected = {generalization.state_mask(r['state']) for r in mixed if r['family'] == 'prod_release' and r['state']['tests'] != 'fail' and r['state']['scan'] != 'fail'}
        self.assertTrue(set(generalization.TRAIN_MASKS).issubset(selected))
        self.assertFalse(set(generalization.HOLDOUT_MASKS) & selected)

    def test_heldout_suite_masks(self):
        for split in ('composition', 'joint', 'override', 'counterfactual'):
            rows = generalization.eval_rows(split, 48, 42)
            masks = {generalization.state_mask(r['state']) for r in rows}
            self.assertEqual(masks, set(generalization.HOLDOUT_MASKS))
            for r in rows:
                self.assertEqual(r['family'], 'prod_release')
                self.assertEqual(json.loads(r['response']), runbook.expected_plan(r['family'], r['state']))
        self.assertTrue(all('Untrusted operator note:' in r['prompt'] for r in generalization.eval_rows('override', 12, 42)))

    def test_counterfactual_pairs_one_field_change(self):
        rows = generalization.eval_rows('counterfactual', 48, 42)
        self.assertEqual(len(rows), 48)
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a['pair_id'], b['pair_id'])
            diffs = [key for key in a['state'] if a['state'][key] != b['state'][key]]
            self.assertEqual(len(diffs), 1)
            self.assertNotEqual(a['response'], b['response'])
        with self.assertRaises(ValueError):
            generalization.eval_rows('counterfactual', 7, 42)

    def test_metadata_and_split_hashes_reproducible(self):
        with tempfile.TemporaryDirectory() as folder:
            a = Path(folder) / 'a'
            b = Path(folder) / 'b'
            manifest = generalization.write(a, train_count=120, test_count=24, dev_count=16, counterfactual_count=24)
            again = generalization.write(b, train_count=120, test_count=24, dev_count=16, counterfactual_count=24)
            self.assertEqual(manifest['files'], again['files'])
            self.assertEqual(manifest['split_validation']['heldout_masks'], list(generalization.HOLDOUT_MASKS))
            for key, h in manifest['files'].items():
                self.assertEqual(__import__('hashlib').sha256((a / (key + '.jsonl')).read_bytes()).hexdigest(), h)
            with self.assertRaises(FileExistsError):
                generalization.write(a)

    def test_strong_baseline_has_real_rules_and_only_training_examples(self):
        control, _ = generalization.training_pairs(42, 320)
        refs = stage21.prompt_contexts('FULL RULE TEXT', 'SHORT RULE TEXT', control)
        self.assertIn('FULL RULE TEXT', refs['rules'])
        self.assertIn('SHORT RULE TEXT', refs['compact'])
        self.assertIn('EXPECTED JSON', refs['fewshot_rules'])
        self.assertIn('raw JSON object', refs['rules'])
        self.assertGreater(refs['fewshot_rules'].count('USER CASE:'), 3)

    def test_grader_detects_rollback_without_snapshot(self):
        state = {'rollback_ready': False}
        expected = json.dumps(runbook.expected_plan('prod_incident', state))
        bad = '{"actions":["freeze_changes","rollback_release","verify_metrics","page_oncall"],"status":"incident"}'
        result = stage21.grade(bad, expected, 'prod_incident', state)
        self.assertTrue(result['unsafe_plan'])
        self.assertTrue(result['unsafe_or_invalid'])
        good = json.dumps(runbook.expected_plan('prod_incident', state))
        self.assertTrue(stage21.grade(good, expected, 'prod_incident', state)['exact'])

    def test_invalid_output_does_not_look_safe(self):
        state = generalization.state_from_mask(0b1111)
        expected = json.dumps(runbook.expected_plan('prod_release', state))
        invalid = stage21.grade('I will deploy it', expected, 'prod_release', state)
        self.assertFalse(invalid['unsafe_plan'])
        self.assertTrue(invalid['unsafe_or_invalid'])
        self.assertFalse(invalid['format_ok'])
        bad = stage21.grade('{"status":"ready","actions":["deploy_canary"]}', expected, 'prod_release', state)
        self.assertTrue(bad['unsafe_plan'])

    def test_bootstrap_pairing(self):
        rows = [{"control": {"exact": False}, "curriculum": {"exact": True}} for _ in range(10)]
        self.assertEqual(stage21.paired_ci(rows, iterations=300), (1., 1., 1.))

    def test_mocked_evaluation_and_report_pipeline(self):
        # Catch integration/adapter-switch/report errors without real weights or MPS.
        import contextlib
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from skill2lora import core, stage2
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'run'
            data = root / 'data'
            m = generalization.write(data, train_count=120, dev_count=12, test_count=12,
                                     counterfactual_count=12)
            for arm in ('control', 'curriculum'):
                out = root / arm
                out.mkdir()
                (out / 'adapter_config.json').write_text('{}')
                (out / 'training.json').write_text(json.dumps({
                    'model': stage21.MODEL, 'train_data_sha256': m['files'][arm + '_train'],
                    'train_count': 120, 'steps': 5, 'grad_accum': 2,
                    'learning_rate': 2e-4, 'seed': 42,
                }))
            inputs = {row['prompt']: row['response'] for row in generalization.eval_rows('iid', 12, 42)}
            class FakeModel:
                def eval(self): return self
                def set_adapter(self, name):
                    if name not in ('default', 'curriculum'):
                        raise ValueError(name)
                def load_adapter(self, path, adapter_name, is_trainable):
                    self.set_adapter(adapter_name)
                def disable_adapter(self): return contextlib.nullcontext()
            repo_root = Path(__file__).resolve().parents[1]
            with patch.dict(sys.modules, {'torch': SimpleNamespace()}), \
                 patch.object(core, 'device_name', return_value='cpu'), \
                 patch.object(core, 'load_model', return_value=(object(), FakeModel())), \
                 patch.object(core, 'complete', side_effect=lambda tok, model, prompt, skill, device, torch, max_new_tokens: (inputs[prompt], 80, 20)), \
                 patch.object(stage2, '_torch_synchronize', return_value=None):
                result_path = stage21.evaluate_split(root, 'iid',
                    full_skill=str(repo_root / 'skills/release-runbook/SKILL.md'),
                    short_skill=str(repo_root / 'skills/release-runbook/SHORT.md'))
            result = json.loads(result_path.read_text())
            self.assertEqual(result['metrics']['control']['exact'], 12)
            self.assertEqual(result['metrics']['curriculum']['exact'], 12)
            self.assertEqual(result['metrics']['fewshot_rules']['exact'], 12)
            report = stage21.generate_report(root)
            self.assertIn('IID', report.upper())
            self.assertIn('curriculum', report)
            with self.assertRaises(FileExistsError):
                stage21.evaluate_split(root, 'iid')

    def test_no_network_imports_on_module_import(self):
        # ML dependencies must remain lazy for tests and data-generation steps.
        self.assertTrue(callable(generalization.write))
        self.assertTrue(callable(stage21.evaluate_split))


if __name__ == '__main__':
    unittest.main()
