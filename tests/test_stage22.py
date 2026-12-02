"""Fast offline checks; no PyTorch, model files, network or inference needed."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from skill2lora import data22, runbook, stage22, train22
from skill2lora.generalization import state_mask


class Stage22Tests(unittest.TestCase):
    def test_semantic_partitions_cover_all_multiblockers(self):
        groups = [set(data22.TRAIN_MASKS), set(data22.DEV_MASKS), set(data22.TEST_MASKS)]
        self.assertEqual(set.union(*groups), {i for i in range(16) if i.bit_count() >= 2})
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])

    def test_training_is_nested_and_deterministic(self):
        rows = data22.train_rows(2048, 1200)
        self.assertEqual(rows[:320], data22.train_rows(2048, 320))
        self.assertEqual(rows, data22.train_rows(2048, 1200))
        self.assertEqual(len({r['prompt'] for r in rows}), len(rows))
        release = [r for r in rows if r['family'] == 'prod_release']
        self.assertGreater(len(release), 650)
        self.assertGreater(sum(r['family'] != 'prod_release' for r in rows), 300)
        for r in release:
            if r['state']['tests'] != 'fail' and r['state']['scan'] != 'fail':
                self.assertNotIn(state_mask(r['state']), data22.DEV_MASKS + data22.TEST_MASKS)

    def test_oracle_for_all_cases(self):
        for split in ('dev', 'iid', 'paraphrase', 'composition', 'joint', 'override', 'counterfactual'):
            rows = data22.evaluation(2048, split, 24)
            for r in rows:
                self.assertEqual(json.loads(r['response']), runbook.expected_plan(r['family'], r['state']))

    def test_eval_state_holdouts(self):
        for split in ('composition', 'joint', 'override'):
            rows = data22.evaluation(2048, split, 40)
            self.assertEqual({state_mask(r['state']) for r in rows}, set(data22.TEST_MASKS))
        dev = data22.evaluation(2048, 'dev', 48)
        self.assertEqual({state_mask(r['state']) for r in dev if r['family'] == 'prod_release'}, set(data22.DEV_MASKS))

    def test_counterfactual_pairs(self):
        rows = data22.evaluation(2048, 'counterfactual', 48)
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a['pair_id'], b['pair_id'])
            self.assertEqual(sum(a['state'][k] != b['state'][k] for k in a['state']), 1)
            self.assertNotEqual(a['response'], b['response'])
        with self.assertRaises(ValueError):
            data22.evaluation(2048, 'counterfactual', 7)

    def test_lexical_holdout(self):
        row = data22.case(2048, 'train', 0, 'prod_release', data22.state_from_mask(0))
        ood = data22.case(2048, 'paraphrase', 0, 'prod_release', data22.state_from_mask(0), ood=True)
        self.assertNotEqual(row['prompt'], ood['prompt'])
        self.assertEqual(json.loads(row['response']), json.loads(ood['response']))
        self.assertNotIn('Handoff from the operations channel', row['prompt'])
        self.assertTrue(any(w in ood['prompt'] for w in ('Handoff from the operations channel', 'Decision request:', 'Pager note about')))

    def test_export_freezes_dataset_and_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'data'
            m = data22.write(p, train_sizes=(120, 320), eval_count=12, dev_count=12, cf_count=12)
            self.assertIn('train_320', m['files'])
            for n, digest in m['files'].items():
                self.assertEqual(hashlib.sha256((p / f'{n}.jsonl').read_bytes()).hexdigest(), digest)
            with self.assertRaises(FileExistsError):
                data22.write(p, train_sizes=(120, 320), eval_count=12, dev_count=12, cf_count=12)

    def test_epoch_sampler_without_replacement(self):
        epochs = train22.shuffled_epochs(277, 3, 42)
        self.assertEqual(len(epochs), 3)
        self.assertTrue(all(sorted(x) == list(range(277)) for x in epochs))
        self.assertNotEqual(epochs[0], epochs[1])
        self.assertEqual(epochs, train22.shuffled_epochs(277, 3, 42))

    def test_selection_prioritizes_safety_then_loss(self):
        a = {'exact': 12, 'unsafe_or_invalid': 3, 'actions_correct': 13, 'status_correct': 12, 'mean_val_loss': 1.1}
        b = dict(a, unsafe_or_invalid=1, mean_val_loss=3.0)
        self.assertGreater(train22.criterion(b), train22.criterion(a))
        self.assertGreater(train22.criterion(dict(a, exact=14)), train22.criterion(b))

    def test_action_error_categories(self):
        truth = '{"status":"blocked","actions":["run_tests","request_approval","hold_release"]}'
        self.assertEqual(stage22.action_diagnostics('{"status":"blocked","actions":["run_tests","hold_release"]}', truth)['missing'], 1)
        self.assertTrue(stage22.action_diagnostics('{"status":"blocked","actions":["hold_release","request_approval","run_tests"]}', truth)['order_only'])
        self.assertEqual(stage22.action_diagnostics('{"status":"blocked","actions":["run_tests","request_approval","hold_release","deploy_canary"]}', truth)['extra'], 1)


    def test_mocked_inference_and_report_path(self):
        import contextlib
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from skill2lora import core, stage2
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'run'
            manifest = data22.write(root / 'data', train_sizes=(320, 1200),
                                    eval_count=12, dev_count=12, cf_count=12)
            for n in (320, 1200):
                folder = root / f'train_{n}'
                (folder / 'adapter').mkdir(parents=True)
                (folder / 'adapter' / 'adapter_config.json').write_text('{}')
                (folder / 'training.json').write_text(json.dumps({
                    'model': stage22.MODEL, 'train_data_sha256': manifest['files'][f'train_{n}'],
                    'dev_data_sha256': manifest['files']['dev'], 'train_count': n,
                    'epochs_run': 1, 'selected_epoch': 1, 'optimizer_steps': n // 2,
                    'history': [{'dev': {'exact': 6, 'unsafe_or_invalid': 0, 'n': 12}}],
                }))
            expected = {r['prompt']: r['response'] for r in data22.evaluation(2048, 'iid', 12)}
            class FakeModel:
                def eval(self): return self
                def set_adapter(self, name):
                    if name not in ('default', 'train_1200'): raise ValueError(name)
                def load_adapter(self, path, adapter_name, is_trainable):
                    self.set_adapter(adapter_name)
                def disable_adapter(self): return contextlib.nullcontext()
            with patch.dict(sys.modules, {'torch': SimpleNamespace()}), \
                 patch.object(core, 'device_name', return_value='cpu'), \
                 patch.object(core, 'load_model', return_value=(object(), FakeModel())), \
                 patch.object(core, 'complete', side_effect=lambda tok, model, prompt, skill, device, torch, max_new_tokens: (expected[prompt], 60, 18)), \
                 patch.object(stage2, '_torch_synchronize', return_value=None):
                result_path = stage22.evaluate(root, 'iid')
            data = json.loads(result_path.read_text())
            self.assertEqual(data['metrics']['train_320']['exact'], 12)
            self.assertEqual(data['metrics']['train_1200']['exact'], 12)
            self.assertEqual(data['metrics']['rules']['exact'], 12)
            self.assertIn('iid', stage22.report(root))
            with self.assertRaises(FileExistsError):
                stage22.evaluate(root, 'iid')

    def test_report_generates_with_mock_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'run'
            data22.write(root / 'data', train_sizes=(320, 1200), eval_count=12, dev_count=12, cf_count=12)
            for n in (320,1200):
                dest = root / f'train_{n}'
                dest.mkdir()
                (dest / 'training.json').write_text(json.dumps({'train_count': n, 'epochs_run': 2,
                    'selected_epoch': 1, 'optimizer_steps': n,
                    'history': [{'dev': {'exact': 3, 'unsafe_or_invalid': 1, 'n': 12}}]}))
            (root / 'eval').mkdir()
            out = {'test_sha256': json.loads((root / 'data' / 'manifest.json').read_text())['files']['iid'],
                   'metrics': {arm: {'exact': 4, 'total': 12, 'accuracy': 1/3, 'status_correct': 6,
                                    'unsafe_or_invalid': 2, 'missing_actions': 5,
                                    'extra_actions': 1, 'input_tokens': 100}
                               for arm in stage22.ARMS}}
            (root / 'eval' / 'iid.json').write_text(json.dumps(out))
            text = stage22.report(root)
            self.assertIn('train_1200', text)
            self.assertIn('iid', text)
            self.assertIn('33.3%', text)


if __name__ == '__main__':
    unittest.main()
