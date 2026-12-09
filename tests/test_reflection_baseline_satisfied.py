"""E8-30-11: 제안 당시 이미 만족한 칸 기준은 변경의 증거가 아니다."""
from collection_helpers import synthetic_cutoff
import pytest

from recon import reflection
from recon.knowledge import KnowledgeBase
from test_reflection import OLD, document, instant, proposal


@pytest.mark.parametrize('method', ['field_contains', 'field_values'])
def test_satisfied_baseline_requires_later_change(method):
    expected = 'alpha'
    old_value = 'alpha extra' if method == 'field_contains' else expected
    old_body = OLD.replace('original', old_value)
    old = document('v1', 1, 11, old_body)
    unchanged = document('v2', 11, None, old_body)
    changed = document('v2', 11, None, OLD.replace('original', expected if method == 'field_contains' else 'different'))
    p = proposal(method, fields={'비고': expected})

    assert reflection.check_reflection(p, KnowledgeBase((old, unchanged)), synthetic_cutoff(instant(10).date())).status == '남음'
    assert reflection.check_reflection(p, KnowledgeBase((old, unchanged)), synthetic_cutoff(instant(11).date())).status == '남음'
    assert reflection.check_reflection(p, KnowledgeBase((old, changed)), synthetic_cutoff(instant(11).date())).status == '반영됨'


@pytest.mark.parametrize('method', ['field_contains', 'field_values'])
def test_unsatisfied_or_unavailable_baseline_keeps_matching_result(method):
    old = document('v1', 1, 11, OLD)
    current = document('v2', 11, None, OLD.replace('original', 'alpha'))
    p = proposal(method, fields={'비고': 'alpha'})
    assert reflection.check_reflection(p, KnowledgeBase((old, current)), synthetic_cutoff(instant(11).date())).status == '반영됨'
    assert reflection.check_reflection(p, KnowledgeBase((current,)), synthetic_cutoff(instant(11).date())).status == '반영됨'


@pytest.mark.parametrize('method', ['field_contains', 'field_values'])
def test_all_baseline_fields_must_match_to_suppress_match(method):
    old = document('v1', 1, 11, OLD.replace('original', 'alpha'))
    current = document('v2', 11, None, OLD.replace('original', 'alpha').replace('| HR |', '| Team |'))
    p = proposal(method, fields={'비고': 'alpha', '담당': 'Team'})
    assert reflection.check_reflection(p, KnowledgeBase((old, current)), synthetic_cutoff(instant(11).date())).status == '반영됨'
