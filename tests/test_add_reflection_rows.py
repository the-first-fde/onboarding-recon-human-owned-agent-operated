"""E8-30-09: 새 항목 반영은 전체 양식의 새 ID를 기준으로 확인한다."""
from collection_helpers import synthetic_cutoff
from datetime import date

import pytest

from recon.knowledge import KnowledgeBase
from recon.reflection import check_reflection
from test_reflection import HEADER, OLD, document, proposal


DAY = date(2026, 2, 11)


def knowledge(body, items):
    return KnowledgeBase((document('v1', 1, 11, OLD, ('ON-01', 'ON-02')),
                          document('v2', 11, None, body, items)))


@pytest.mark.parametrize('row,items', [
    ('| ON-01 | Changed | HR | changed |\n| ON-02 | Remove | HR | old |\n', ('ON-01', 'ON-02')),
    ('| ON-01 | Setup | HR | original |\n', ('ON-01',)),
])
def test_changed_or_deleted_existing_rows_remain_pending(row, items):
    result = check_reflection(proposal('new_item'), knowledge('## Alpha\n' + HEADER + row, items), synthetic_cutoff(DAY))
    assert result.status == '남음' and result.reason is None


def test_matching_new_row_is_reflected():
    body = OLD.replace('## Beta\n', '| ON-03 | security training | HR | new |\n## Beta\n')
    result = check_reflection(proposal('new_item'), knowledge(body, ('ON-01', 'ON-02', 'ON-03')), synthetic_cutoff(DAY))
    assert result.status == '반영됨' and result.new_item_id == 'ON-03'


def test_new_row_in_other_section_preserves_mismatch():
    body = OLD.replace('original', 'changed') + '| ON-03 | unrelated | HR | new |\n'
    result = check_reflection(proposal('new_item'), knowledge(body, ('ON-01', 'ON-02', 'ON-03')), synthetic_cutoff(DAY))
    assert result.status == '확인 필요' and result.reason


def test_same_version_and_missing_section():
    kb = knowledge('## Beta\n' + HEADER, ('ON-01', 'ON-02'))
    assert check_reflection(proposal('new_item'), kb, synthetic_cutoff(date(2026, 2, 10))).status == '남음'
    result = check_reflection(proposal('new_item'), kb, synthetic_cutoff(DAY))
    assert result.status == '확인 필요' and result.reason


def test_body_new_row_missing_from_metadata_needs_review():
    body = OLD.replace('## Beta\n', '| ON-03 | security training | HR | new |\n## Beta\n')
    result = check_reflection(proposal('new_item'), knowledge(body, ('ON-01', 'ON-02')), synthetic_cutoff(DAY))
    assert result.status == '확인 필요' and result.reason


def test_metadata_only_new_id_does_not_change_pending():
    body = OLD.replace('original', 'changed')
    result = check_reflection(proposal('new_item'), knowledge(body, ('ON-01', 'ON-02', 'ON-03')), synthetic_cutoff(DAY))
    assert result.status == '남음' and result.reason is None


def test_baseline_body_row_missing_from_metadata_is_not_new():
    old = OLD.replace('## Beta\n', '| ON-03 | security training | HR | old |\n## Beta\n')
    current = old.replace('original', 'changed')
    kb = KnowledgeBase((document('v1', 1, 11, old, ('ON-01', 'ON-02')),
                        document('v2', 11, None, current, ('ON-01', 'ON-02', 'ON-03'))))
    result = check_reflection(proposal('new_item'), kb, synthetic_cutoff(DAY))
    assert result.status == '남음' and result.reason is None


def test_unreadable_merged_row_needs_review():
    body = OLD.replace('## Beta\n', '| ON-03 |\n## Beta\n').replace('항목', 'Other')
    result = check_reflection(proposal('new_item'), knowledge(body, ('ON-01', 'ON-02', 'ON-03')), synthetic_cutoff(DAY))
    assert result.status == '확인 필요' and result.reason


def test_multiple_matching_new_rows_need_review():
    rows = '| ON-03 | security training | HR | new |\n| ON-04 | security training | HR | new |\n'
    result = check_reflection(proposal('new_item'), knowledge(OLD.replace('## Beta\n', rows + '## Beta\n'),
                                                              ('ON-01', 'ON-02', 'ON-03', 'ON-04')), synthetic_cutoff(DAY))
    assert result.status == '확인 필요' and result.reason


def test_three_versions_compare_baseline_and_respect_day():
    middle = OLD.replace('## Beta\n', '| ON-03 | security training | HR | new |\n## Beta\n')
    latest = OLD.replace('original', 'changed')
    kb = KnowledgeBase((document('v1', 1, 11, OLD, ('ON-01', 'ON-02')),
                        document('v2', 11, 12, middle, ('ON-01', 'ON-02', 'ON-03')),
                        document('v3', 12, None, latest, ('ON-01', 'ON-02'))))
    assert check_reflection(proposal('new_item'), kb, synthetic_cutoff(DAY)).status == '반영됨'
    result = check_reflection(proposal('new_item'), kb, synthetic_cutoff(date(2026, 2, 12)))
    assert result.status == '남음' and result.reason is None
