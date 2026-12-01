import json
import tempfile
import unittest
from pathlib import Path
from skill2lora import fixture, core


class DataTests(unittest.TestCase):
    def test_no_overlap_balanced_seed(self):
        train, test = fixture.make(seed=42, n_train_each=3, n_test_each=2)
        self.assertEqual(len(train), 36)
        self.assertEqual(len(test), 24)
        self.assertFalse({x['prompt'] for x in train} & {x['prompt'] for x in test})
        self.assertEqual((train, test), fixture.make(seed=42, n_train_each=3, n_test_each=2))
        for row in train + test:
            label = json.loads(row['response'])
            self.assertEqual(set(label), {'queue', 'priority', 'needs_human'})

    def test_file_hash_and_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            one = fixture.write(d, seed=3, n_train_each=1, n_test_each=1)
            self.assertEqual(one['train_count'], 12)
            self.assertEqual(len(core.rows_from(Path(d) / 'test.jsonl')), 12)
            with self.assertRaises(FileExistsError):
                fixture.write(d)

    def test_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'dupes.jsonl'
            p.write_text('{"id":"x","prompt":"hello","response":"x"}\n' * 2)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                core.rows_from(p)

    def test_strict_scorer(self):
        good = '{"needs_human":true,"priority":"urgent","queue":"security"}'
        reordered = '{"queue":"security","priority":"urgent","needs_human":true}'
        self.assertTrue(core.strict_json_equal(good, reordered))
        self.assertFalse(core.strict_json_equal('```json\n'+good+'\n```', reordered))
        self.assertFalse(core.strict_json_equal(good[:-1], reordered))
        self.assertFalse(core.strict_json_equal(good.replace('true','false'), reordered))

    def test_metrics(self):
        rec = [{a: {'correct': True, 'input_tokens': 10, 'output_tokens': 3, 'seconds': .1}
                for a in ('base','full_skill','adapter')}]
        metrics = core.summarize_records(rec)
        self.assertEqual(metrics['base']['accuracy'], 1)
        self.assertEqual(metrics['adapter']['input_tokens'], 10)

    def test_completion_masking(self):
        class StubTokenizer:
            eos_token_id = 99
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return [10, 11, 12]
            def encode(self, text, add_special_tokens):
                return [20, 21]
        ids, labels = core.encode_example(StubTokenizer(), "query", "answer", 10)
        self.assertEqual(ids, [10, 11, 12, 20, 21, 99])
        self.assertEqual(labels, [-100, -100, -100, 20, 21, 99])
        with self.assertRaisesRegex(ValueError, 'max_length'):
            core.encode_example(StubTokenizer(), "query", "answer", 5)

    def test_markdown_report(self):
        rec = [{a: {'correct': True, 'input_tokens': 10, 'output_tokens': 3, 'seconds': .1}
                for a in ('base', 'full_skill', 'adapter')}]
        report = {'model':'test', 'adapter':'adapter', 'test_sha256':'abc',
                  'skill_sha256':'def', 'metrics':core.summarize_records(rec)}
        self.assertIn('LoRA, no skill text', core.markdown_report(report))

    def test_prompt_renders_without_skill(self):
        a = core.make_messages('example')
        b = core.make_messages('example', 'very special rule')
        self.assertNotIn('very special rule', a[0]['content'])
        self.assertIn('very special rule', b[0]['content'])


if __name__ == '__main__':
    unittest.main()
