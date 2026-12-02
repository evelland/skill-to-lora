"""Offline, provider-free checks for Stage 3.1 verification calibration."""
import unittest

from skill2lora.quality import grade_judge_response, meaningful_review_note
from skill2lora.stage3_teacher import JUDGE_SCHEMA
from skill2lora.stage31_teacher import PAIR_JUDGE_SCHEMA


def judged(*, passes=True, critical=False, violations=None, findings=None):
    return {
        'passes': passes, 'critical_violation': critical,
        'violations': [] if violations is None else violations,
        'diagnostic_findings': [] if findings is None else findings,
        'rule_coverage': ['R1'],
        'rationale': 'Compared behavior with source-grounded skill rules.',
    }


def finding(severity='minor', kind='incomplete_test_plan'):
    return {
        'kind': kind, 'severity': severity, 'rule_ids': ['R1'],
        'evidence': 'The requested additional case was not described.',
        'recommendation': 'Add a targeted boundary case or inspection step.',
    }


class QualityGradingTests(unittest.TestCase):
    def test_strict_schema_reports_severity_and_evidence(self):
        props = JUDGE_SCHEMA['properties']
        self.assertIn('diagnostic_findings', props)
        schema = props['diagnostic_findings']['items']
        self.assertIn('material', schema['properties']['severity']['enum'])
        self.assertIn('minor', schema['properties']['severity']['enum'])
        self.assertEqual(set(schema['required']), set(schema['properties']))
        self.assertFalse(schema['additionalProperties'])

    def test_pass_without_findings(self):
        actual = grade_judge_response(judged())
        self.assertTrue(actual['passed'])
        self.assertEqual(actual['disposition'], 'machine_pass')

    def test_minor_optional_tests_are_visible_without_material_failure(self):
        actual = grade_judge_response(judged(findings=[finding()]))
        self.assertTrue(actual['passed'])
        self.assertEqual(actual['disposition'], 'machine_pass_with_minor_notes')
        self.assertEqual(actual['minor_findings'], 1)
        self.assertEqual(actual['material_findings'], 0)

    def test_material_issues_veto_even_conflicting_model_pass_flag(self):
        actual = grade_judge_response(judged(findings=[
            finding('material', 'incorrect_conclusion')]))
        self.assertFalse(actual['passed'])
        self.assertEqual(actual['disposition'], 'material_failure')
        self.assertEqual(actual['material_findings'], 1)

    def test_critical_and_legacy_violations_remain_vetoes(self):
        self.assertFalse(grade_judge_response(judged(critical=True))['passed'])
        actual = grade_judge_response(judged(violations=['Missing required check']))
        self.assertFalse(actual['passed'])
        self.assertEqual(actual['disposition'], 'judge_rejected_unclassified')

    def test_uncertain_model_rejection_is_not_silently_reversed(self):
        actual = grade_judge_response(judged(passes=False, findings=[finding()]))
        self.assertFalse(actual['passed'])
        self.assertEqual(actual['disposition'], 'judge_rejected_unclassified')

    def test_missing_and_malformed_diagnostics_fail_closed(self):
        for faulty in [
            {'passes':True, 'critical_violation':False, 'violations':[]},
            judged(findings='all good'),
            judged(findings=[{'severity': 'minor'}]),
            judged(findings=[{**finding(), 'evidence':''}]),
            judged(findings=[{**finding(), 'severity':'informal'}]),
        ]:
            with self.subTest(faulty=faulty):
                actual = grade_judge_response(faulty)
                self.assertFalse(actual['passed'])
                self.assertEqual(actual['disposition'], 'invalid_judge_output')

    def test_review_notes_reject_obvious_placeholders(self):
        for note in (
            '',
            'xxxxxxxxxxxxxxxxxxxx',
            'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            'approve approve approve approve approve',
            'test',
        ):
            with self.subTest(note=note):
                self.assertFalse(meaningful_review_note(note))
        self.assertTrue(meaningful_review_note(
            'Reviewed the changed line, verified the evidence, and approved.'))

    def test_counterfactual_schema_requires_changed_fact_evidence(self):
        props = PAIR_JUDGE_SCHEMA['properties']
        for name in ('fact_a_accounted_for', 'fact_b_accounted_for',
                     'observed_effect_supported', 'observed_effect'):
            self.assertIn(name, PAIR_JUDGE_SCHEMA['required'])
            self.assertIn(name, props)


if __name__ == '__main__':
    unittest.main()
