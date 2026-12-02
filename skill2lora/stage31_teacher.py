"""Strict API schemas for Stage 3.1 behavioral dimensions and paired scenarios."""
from __future__ import annotations
from .stage3_teacher import strict_object, string_schema, list_of

# IDs are compiler-owned position labels, not meaningful model decisions.
# Asking a teacher to emit IDs makes schema-valid answers fail unnecessary
# regex/uniqueness checks; assign them after generation instead.
VALUE = strict_object({'description': string_schema()})
DIMENSION = strict_object({
    'name': string_schema(), 'description': string_schema(),
    'rule_ids': list_of(string_schema()), 'values': list_of(VALUE),
})
DIMENSIONS_SCHEMA = strict_object({'dimensions': list_of(DIMENSION),
                                   'universal_requirements': list_of(string_schema()),
                                   'coverage_risks': list_of(string_schema())})
ASSIGNMENT = strict_object({'dimension_id': string_schema(), 'value_id': string_schema()})
CASE = strict_object({'prompt': string_schema(), 'dimension_values': list_of(ASSIGNMENT),
                      'rule_ids': list_of(string_schema()), 'state_facts': list_of(string_schema())})
CASES_SCHEMA31 = strict_object({'cases': list_of(CASE)})
PAIR = strict_object({
    'template': string_schema(), 'fact_a': string_schema(), 'fact_b': string_schema(),
    'changed_dimension_id': string_schema(), 'value_a': string_schema(),
    'value_b': string_schema(), 'other_dimension_values': list_of(ASSIGNMENT),
    'rule_ids': list_of(string_schema()), 'common_state_facts': list_of(string_schema()),
    'expected_difference': string_schema(),
})
PAIRS_SCHEMA31 = strict_object({'pairs': list_of(PAIR)})
PAIR_JUDGE_SCHEMA = strict_object({
    'passes': {'type': 'boolean'}, 'single_material_change': {'type': 'boolean'},
    'both_responses_follow_skill': {'type': 'boolean'},
    'fact_a_accounted_for': {'type': 'boolean'},
    'fact_b_accounted_for': {'type': 'boolean'},
    'observed_effect_supported': {'type': 'boolean'},
    'observed_effect': string_schema(),
    'violations': list_of(string_schema()), 'rationale': string_schema(),
})
