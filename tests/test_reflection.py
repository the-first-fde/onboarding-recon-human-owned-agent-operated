"""E8-06: 합성 지식과 결정으로 일별 반영 확인을 검증한다."""
from collection_helpers import synthetic_cutoff
import os
import socket
from datetime import date, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from recon import reflection as module
from recon.drafter import VERSION_SUMMARY_FIELD
from recon.judge import KST
from recon.knowledge import CHECKLIST_DOC_ID, KnowledgeBase, KnowledgeDoc
from recon.models import Case
from recon.output import ChangeProposal, Decision
from scripts import build_knowledge


def test_title_field_is_in_build_knowledge_fields():
    assert module.TITLE_FIELD in build_knowledge.FIELDS


def instant(day=10):
    return datetime(2026, 2, day, 18, tzinfo=KST)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError('network forbidden')
    monkeypatch.setattr(socket, 'socket', blocked)


def document(version, start, end, body, items=('ON-01',), id_='synthetic-template'):
    return KnowledgeDoc(observed_at="2000-01-01T00:00:00+09:00", id=id_, kind='template' if id_ == 'synthetic-template' else 'policy',
                        title='Synthetic', source='synthetic:source', version=version,
                        effective_from=date(2026, 2, start), effective_to=date(2026, 2, end) if end else None,
                        item_ids=items, access_scope='code_only', body=body, path=Path('synthetic.md'), observed_basis='manifest', observed_precision='second', observed_kind='observed')


HEADER = '| ID | 항목 | 담당 | 비고 |\n| --- | --- | --- | --- |\n'
OLD = '## Alpha\n' + HEADER + '| ON-01 | Setup | HR | original |\n| ON-02 | Remove | HR | old |\n## Beta\n' + HEADER
NEW = '## Alpha\n' + HEADER + '| ON-01 | Setup | HR | safer setup (v2). |\n| ON-03 | security training | HR | new |\n## Beta\n' + HEADER + '| ON-04 | security training | HR | other section |\n'


@pytest.fixture
def kb():
    return KnowledgeBase((document('v1', 1, 11, OLD, ('ON-01', 'ON-02')),
                          document('v2', 11, None, NEW, ('ON-01', 'ON-03', 'ON-04')),
                          document('p1', 5, None, 'Synthetic policy', ('ON-03',), 'synthetic-policy')))


def proposal(method='field_contains', **check):
    op = 'add' if method == 'new_item' else 'remove' if method == 'item_presence' else 'modify'
    item = None if op == 'add' or method in {'text', 'template_version'} else 'ON-02' if op == 'remove' else 'ON-01'
    defaults = dict(method=method, item_id=item, expect_present=None, keywords=[], fields={}, version=None, text=None)
    defaults.update({'field_contains': dict(fields={'비고': 'safer setup'}),
                     'field_values': dict(fields={'담당': 'HR'}),
                     'new_item': dict(keywords=['security', 'training']),
                     'item_presence': dict(expect_present=False),
                     'text': dict(text='safer setup'),
                     'template_version': dict(version='v2')}[method])
    defaults.update(check)
    anchor = 'new-1' if op == 'add' else item or 'part-1'
    return ChangeProposal.model_validate(dict(
        proposal_id=f'synthetic-template@synthetic-policy@p1/{anchor}/{op}', signal_id=None,
        source=dict(doc_id='synthetic-policy', version='p1', effective_from=date(2026, 2, 5), effective_to=None),
        target=dict(doc_id='synthetic-template', title='Synthetic', version='v1', item_id=item, section='Alpha', owner='HR'),
        op=op, current=None if op == 'add' else 'original', proposed=None if op == 'remove' else 'Synthetic proposed',
        check=defaults, evidence_refs=['synthetic:source'], quote=None, judgement='확정', reason=None, retro=[],
        reflection=dict(status='남음', checked_on=None, observed_version=None, observed=None, new_item_id=None, reason=None, decision=None)))


def decision(pid, day=11, note=None):
    return Decision(proposal_id=pid, decision='반영하지 않음', by='Synthetic owner', at=instant(day), note=note, ref='synthetic:decision')


def person(updated=True):
    return Case(case_id='synthetic-1', name='Synthetic Person', confirmed_on=date(2026, 1, 1),
                start_on=date(2026, 2, 1), first_office_day=date(2026, 2, 2), leader='Synthetic Leader',
                career=False, laptop=False, template_version='v1',
                template_history=[{'from': '2026-02-01', 'version': 'v1'}] +
                ([{'from': '2026-02-11', 'version': 'v2'}] if updated else []))


@pytest.mark.parametrize('method', ['field_contains', 'new_item', 'item_presence', 'text', 'template_version'])
def test_daily_methods(kb, method):
    p = proposal(method)
    before = module.check_reflection(p, kb, synthetic_cutoff(instant().date()))
    after = module.check_reflection(p, kb, synthetic_cutoff(instant(11).date()))
    assert before.status == '남음'
    assert after.status == '반영됨' and after.checked_on == date(2026, 2, 11)
    assert after.observed_version == 'v2'
    assert after.new_item_id == ('ON-03' if method == 'new_item' else None)


def test_cells_sections_and_normalized_values(kb):
    template = kb.effective('synthetic-template', instant(11).date())
    assert module.row_cells(template, 'ON-01')['담당'] == 'HR'
    assert module.row_cells(template, 'ON-56') is None
    assert module.section_items(template, 'Alpha (v2).') == ('ON-01', 'ON-03')
    assert module.section_items(template, 'absent') == ()
    assert module.check_reflection(proposal('field_values', fields={'비고': 'safer setup'}), kb, synthetic_cutoff(instant(11).date())).status == '반영됨'
    assert module.check_reflection(proposal('field_values', fields={'담당': 'Other'}), kb, synthetic_cutoff(instant(11).date())).status == '남음'


@pytest.mark.parametrize('method', ['text', 'new_item'])
def test_changed_language_needs_review(kb, method):
    p = proposal(method)
    data = p.model_dump()
    if method == 'new_item':
        data['check']['keywords'] = ['other wording']
    elif method == 'text':
        data['check']['text'] = 'other wording'
    result = module.check_reflection(ChangeProposal.model_validate(data), kb, synthetic_cutoff(instant(11).date()))
    assert result.status == '확인 필요' and result.reason


def test_changed_field_language_is_reflected(kb):
    p = proposal(fields={'비고': 'other wording'})
    result = module.check_reflection(p, kb, synthetic_cutoff(instant(11).date()))
    assert result.status == '반영됨' and result.reason is None


def test_unchanged_relevant_field_stays_pending(kb):
    p = proposal(fields={'담당': 'Other'})
    assert module.check_reflection(p, kb, synthetic_cutoff(instant(11).date())).status == '남음'


@pytest.mark.parametrize('fields', [{'missing': 'x'}, {'비고': 'x', 'missing': 'x'}])
def test_missing_column(kb, fields):
    result = module.check_reflection(proposal(fields=fields), kb, synthetic_cutoff(instant(11).date()))
    assert result.status == '확인 필요' and result.reason


def test_missing_row_and_document(kb):
    data = proposal().model_dump()
    data['target']['item_id'] = data['check']['item_id'] = 'ON-56'
    data['proposal_id'] = data['proposal_id'].replace('ON-01', 'ON-56')
    assert module.check_reflection(ChangeProposal.model_validate(data), kb, synthetic_cutoff(instant(11).date())).status == '확인 필요'
    result = module.check_reflection(proposal(), KnowledgeBase(()), synthetic_cutoff(instant().date()))
    assert result.status == '확인 필요' and result.reason and result.observed_version is None


def test_ambiguous_new_items(kb):
    second = kb.docs[1].model_dump()
    second['body'] = NEW.replace('## Beta\n', '| ON-05 | security training | HR | duplicate |\n## Beta\n')
    second['item_ids'] += ('ON-05',)
    result = module.check_reflection(proposal('new_item'), KnowledgeBase((kb.docs[0], KnowledgeDoc.model_validate(second))), synthetic_cutoff(instant(11).date()))
    assert result.status == '확인 필요' and result.reason and result.new_item_id is None


def test_old_keyword_item_is_not_new(kb):
    p = proposal('new_item', keywords=['Setup'])
    assert module.check_reflection(p, kb, synthetic_cutoff(instant(11).date())).status == '확인 필요'


def test_decisions_loading_time_duplicates_and_safe_logs(tmp_path, caplog):
    p = proposal()
    path = tmp_path / 'decisions.jsonl'
    assert module.load_decisions(path, instant(11)) == {}
    first = decision(p.proposal_id, 10)
    lines = [decision(p.proposal_id, 12).model_dump_json(), '{PRIVATE broken',
             first.model_dump_json(), decision(p.proposal_id, 11).model_dump_json(),
             decision('synthetic-unknown', 10).model_dump_json(),
             first.model_dump_json().replace('+09:00', '')]
    path.write_text('\n'.join(lines), encoding='utf-8')
    loaded = module.load_decisions(path, instant(11))
    assert loaded[p.proposal_id] == first
    module.reflect(p, kb=KnowledgeBase(()), cases=[], rules={}, as_of=instant(11), decisions=loaded)
    assert 'PRIVATE' not in caplog.text and 'synthetic-unknown' not in caplog.text
    assert 'line=2' in caplog.text and 'line=6' in caplog.text


@pytest.mark.parametrize('days', [(10, 11), (11, 10)])
def test_r68_duplicate_decisions_keep_first_valid_line(tmp_path, days):
    p = proposal()
    first = decision(p.proposal_id, days[0], note='First decision')
    second = decision(p.proposal_id, days[1], note='Later line')
    path = tmp_path / 'decisions.jsonl'
    path.write_text(first.model_dump_json() + '\n' + second.model_dump_json(), encoding='utf-8')
    loaded = module.load_decisions(path, instant(11))
    assert loaded[p.proposal_id] == first
    assert loaded.lines[p.proposal_id] == 1


@pytest.mark.parametrize('owner', ['HR', 'IT'])
def test_r68_missing_effective_document_names_owner(owner):
    data = proposal().model_dump()
    data['target']['owner'] = owner
    result = module.check_reflection(ChangeProposal.model_validate(data), KnowledgeBase(()), synthetic_cutoff(instant().date()))
    assert result.status == '확인 필요'
    assert result.reason == f'원본과 수정 기록이 없어 대조할 수 없음 — {owner} 확인'
    assert result.checked_on == instant().date() and result.observed_version is None


def test_decision_wins_without_reading_target(kb, monkeypatch):
    p = proposal()
    def forbidden(*args):
        raise AssertionError('target comparison forbidden')
    monkeypatch.setattr(module, 'check_reflection', forbidden)
    d = decision(p.proposal_id, note='synthetic@example.com')
    result = module.reflect(p, kb, [], {}, instant(11), {p.proposal_id: d})
    assert result.reflection.status == '반영하지 않음'
    assert 'synthetic@example.com' not in result.reflection.decision.note
    assert result.target == p.target and result.current == p.current


def test_future_decision_ignored(kb):
    p = proposal()
    result = module.reflect(p, kb, [], {}, instant(11), {p.proposal_id: decision(p.proposal_id, 12)})
    assert result.reflection.status == '반영됨'


def test_add_retro_daily_recalculation_and_null_allowed(kb):
    # E8-03 uses the checklist document ID for case activation.
    docs = [d.model_dump() for d in kb.docs]
    for d in docs[:2]:
        d['id'] = 'onboarding-checklist'
    knowledge = KnowledgeBase(tuple(KnowledgeDoc.model_validate(d) for d in docs))
    data = proposal('new_item').model_dump()
    data['target']['doc_id'] = 'onboarding-checklist'
    data['proposal_id'] = data['proposal_id'].replace('synthetic-template', 'onboarding-checklist')
    p = ChangeProposal.model_validate(data)
    rules = {'items': [{'id': 'ON-03', 'retro_due': '2026-02-20'}]}
    result = module.reflect(p, knowledge, [person()], rules, instant(11), {})
    assert result.reflection.new_item_id == 'ON-03'
    assert result.retro[0].item_id == 'ON-03' and result.retro[0].status == '반영됨'
    pending = module.reflect(p, knowledge, [person(False)], rules, instant(11), {})
    assert pending.retro[0].item_id == 'ON-03' and pending.retro[0].status == '남음'
    assert pending.retro[0].due == date(2026, 2, 20)
    without_due = module.reflect(p, knowledge, [person(False)], {'items': [{'id': 'ON-03'}]}, instant(11), {})
    assert without_due.retro[0].item_id is None and without_due.retro[0].status == '확인 필요'
    assert without_due.retro[0].due is None
    declined = module.reflect(result, knowledge, [person()], rules, instant(12), {p.proposal_id: decision(p.proposal_id)})
    assert declined.reflection.status == '반영하지 않음' and declined.retro[0].item_id is None
    rollback = module.reflect(result, knowledge, [person()], rules, instant(), {})
    assert rollback.reflection.status == '남음' and all(r.item_id is None for r in rollback.retro)
    for field in ('current', 'proposed', 'check', 'judgement', 'source', 'target'):
        assert getattr(result, field) == getattr(p, field)


@pytest.mark.parametrize('always', [False, True])
def test_validation_failure_fallback(kb, monkeypatch, caplog, always):
    p = proposal()
    original = module.check_reflection
    def broken(*args):
        return original(*args).__class__.model_validate({})
    monkeypatch.setattr(module, 'check_reflection', broken)
    if always:
        def bad(*args, **kwargs):
            raise ValidationError.from_exception_data('Synthetic', [])
        monkeypatch.setattr(module, '_rebuild', bad)
    result = module.reflect(p, kb, [], {}, instant(11), {})
    assert result == p if always else result.reflection.status == '확인 필요'
    assert 'fields=' in caplog.text


def test_internal_error_is_not_swallowed(kb, monkeypatch):
    def broken(*args):
        raise RuntimeError('synthetic bug')
    monkeypatch.setattr(module, 'check_reflection', broken)
    with pytest.raises(RuntimeError):
        module.reflect(proposal(), kb, [], {}, instant(11), {})


def with_docs(kb, **updates):
    docs = list(kb.docs)
    docs[1] = KnowledgeDoc.model_validate(docs[1].model_dump() | updates)
    return KnowledgeBase(tuple(docs))


@pytest.mark.parametrize('method', ['field_contains', 'field_values'])
def test_all_fields_must_match_and_observed_is_redacted(kb, method):
    private = 'synthetic@example.com'
    knowledge = with_docs(kb, body=NEW.replace('safer setup (v2).', 'safer setup ' + private))
    p = proposal(method, fields={'담당': 'Other', '비고': 'safer setup'})
    result = module.check_reflection(p, knowledge, synthetic_cutoff(instant(11).date()))
    assert result.status == ('남음' if method == 'field_values' else '확인 필요')
    assert private not in result.observed and '[가림]' in result.observed


def test_template_order_is_effective_date_not_version_string(kb):
    knowledge = with_docs(kb, version='v0')
    assert module.check_reflection(proposal('template_version', version='v1'), knowledge, synthetic_cutoff(instant(11).date())).status == '반영됨'
    assert module.check_reflection(proposal('template_version', version='missing'), knowledge, synthetic_cutoff(instant(11).date())).status == '남음'


@pytest.mark.parametrize('method', ['new_item', 'text'])
def test_missing_section_needs_review(kb, method):
    data = proposal(method).model_dump()
    data['target']['section'] = 'absent'
    result = module.check_reflection(ChangeProposal.model_validate(data), kb, synthetic_cutoff(instant(11).date()))
    assert result.status == '확인 필요' and result.reason


def test_text_matches_only_selected_section_or_full_document(kb):
    data = proposal('text', text='other section').model_dump()
    assert module.check_reflection(ChangeProposal.model_validate(data), kb, synthetic_cutoff(instant(11).date())).status == '확인 필요'
    data['target']['section'] = None
    data['target']['item_id'] = 'ON-01'
    data['proposal_id'] = data['proposal_id'].replace('part-1', 'ON-01')
    assert module.check_reflection(ChangeProposal.model_validate(data), kb, synthetic_cutoff(instant(11).date())).status == '반영됨'


@pytest.mark.parametrize('method', ['field_contains', 'text', 'new_item'])
def test_unchanged_version_bump_stays_pending(kb, method):
    knowledge = with_docs(kb, body=OLD, item_ids=kb.docs[0].item_ids)
    assert module.check_reflection(proposal(method), knowledge, synthetic_cutoff(instant(11).date())).status == '남음'


def test_new_item_keywords_match_title_only(kb):
    knowledge = with_docs(kb, body=NEW.replace('| ON-03 | security training | HR | new |',
                                                             '| ON-03 | unrelated | HR | security training |'))
    assert module.check_reflection(proposal('new_item'), knowledge, synthetic_cutoff(instant(11).date())).status == '확인 필요'


def test_missing_baseline_does_not_invent_new_item(kb):
    knowledge = KnowledgeBase(kb.docs[1:])
    result = module.check_reflection(proposal('new_item'), knowledge, synthetic_cutoff(instant(11).date()))
    assert result.status == '확인 필요' and result.reason


def test_new_item_missing_title_column(kb):
    knowledge = with_docs(kb, body=NEW.replace('항목', 'Other'))
    result = module.check_reflection(proposal('new_item'), knowledge, synthetic_cutoff(instant(11).date()))
    assert result.status == '확인 필요' and result.reason


def test_decision_read_error_is_safe(tmp_path, caplog):
    assert module.load_decisions(tmp_path, instant()) == {}
    assert 'code=read' in caplog.text and str(tmp_path) not in caplog.text


@pytest.mark.parametrize('method', ['field_contains', 'new_item', 'item_presence', 'text', 'template_version'])
def test_repeated_same_input_and_future_version_isolation(kb, method):
    p = proposal(method)
    first = module.reflect(p, kb, [], {}, instant(), {})
    without_future = KnowledgeBase((kb.docs[0], kb.docs[2]))
    assert first == module.reflect(p, without_future, [], {}, instant(), {})
    assert first == module.reflect(first, kb, [], {}, instant(), {})
    later = module.reflect(first, kb, [], {}, instant(11), {})
    assert later == module.reflect(later, kb, [], {}, instant(11), {})


@pytest.mark.parametrize('always', [False, True])
def test_add_retro_contract_failure_retries_with_null(kb, monkeypatch, caplog, always):
    p = proposal('new_item')
    original, calls = module.retro_targets, []
    def invalid_once(impact, *args):
        calls.append(impact.candidate.item_id)
        if always or len(calls) == 1:
            raise ValidationError.from_exception_data('Synthetic', [])
        return original(impact, *args)
    monkeypatch.setattr(module, 'retro_targets', invalid_once)
    result = module.reflect(p, kb, [], {}, instant(11), {})
    assert calls == ['ON-03', None]
    assert result == p if always else result.reflection.status == '확인 필요'
    assert 'fields=' in caplog.text


def test_modify_and_remove_preserve_retro(kb):
    for method in ('field_contains', 'item_presence'):
        p = proposal(method)
        data = p.model_dump()
        data['retro'] = [dict(case_id='synthetic-1', name='Synthetic Person', item_id=p.target.item_id,
                              due=date(2026, 2, 20), status='남음', reason=None, evidence_refs=['synthetic:case'])]
        p = ChangeProposal.model_validate(data)
        assert module.reflect(p, kb, [], {}, instant(11), {}).retro == p.retro


def test_reject_naive_as_of(kb, tmp_path):
    with pytest.raises(ValueError, match='timezone-aware'):
        module.load_decisions(tmp_path / 'absent', datetime(2026, 2, 10))
    with pytest.raises(ValueError, match='timezone-aware'):
        module.reflect(proposal(), kb, [], {}, datetime(2026, 2, 10), {})


def test_reflected_add_is_rechecked_after_next_day_removal(kb):
    p = proposal('new_item')
    reflected = module.reflect(p, kb, [], {}, instant(11), {})
    second = KnowledgeDoc.model_validate(kb.docs[1].model_dump() | {'effective_to': date(2026, 2, 12)})
    third = document('v3', 12, None, OLD, ('ON-01', 'ON-02'))
    knowledge = KnowledgeBase((kb.docs[0], second, third, kb.docs[2]))
    updated = module.reflect(reflected, knowledge, [], {}, instant(12), {})
    assert updated.reflection.status == '남음' and updated.reflection.new_item_id is None
    assert updated.reflection.observed_version == 'v3'


def test_r1_missing_retro_source_isolated_and_freshness_written(kb, tmp_path, caplog):
    from test_proposals import SyntheticCollector
    from recon.output import FreshnessFile, read_freshness, write_json
    from recon.proposals import build_freshness
    data = proposal('new_item').model_dump()
    data['retro'] = [dict(case_id='synthetic-1', name='Synthetic Person', item_id=None,
                          due=None, status='확인 필요', reason='Synthetic pending',
                          evidence_refs=['synthetic:case'])]
    pending = ChangeProposal.model_validate(data)
    normal = proposal()
    proposals = sorted([pending, normal], key=lambda p: p.proposal_id)
    previous = FreshnessFile(schema_version='1.0', as_of=instant(), runner='pipeline',
                             rules_version='synthetic', knowledge_version='synthetic',
                             signals=[], proposals=proposals, summary=FreshnessFile.summarize([], proposals))
    knowledge = KnowledgeBase(kb.docs[:2])
    result = build_freshness(SyntheticCollector(), {}, knowledge, instant(11), prev=previous,
                             drafter=None, runner='pipeline', rules_version='synthetic')
    path = tmp_path / 'freshness.json'
    write_json(result, path)
    restored = read_freshness(path)
    by_id = {p.proposal_id: p for p in restored.proposals}
    failed = by_id[pending.proposal_id]
    assert failed.reflection.status == '확인 필요' and failed.reflection.reason
    assert failed.reflection.new_item_id is None and failed.retro == pending.retro
    assert by_id[normal.proposal_id].reflection.status == '반영됨'
    assert restored.summary.reflection['확인 필요'] == restored.summary.reflection['반영됨'] == 1
    assert 'synthetic-policy' not in caplog.text


def test_r1_escaped_pipe_does_not_split_cells(kb):
    knowledge = with_docs(kb, body=NEW.replace('| Setup |', r'| Setup \| extended |'))
    cells = module.row_cells(knowledge.docs[1], 'ON-01')
    assert cells == {'ID': 'ON-01', '항목': r'Setup \| extended', '담당': 'HR', '비고': 'safer setup (v2).'}
    assert module.check_reflection(proposal(), knowledge, synthetic_cutoff(instant(11).date())).status == '반영됨'


@pytest.mark.parametrize('keywords, status', [(['security', 'training'], '반영됨'), (['unmatched'], '확인 필요')])
def test_r1_unreadable_new_row_does_not_hide_match(kb, keywords, status):
    knowledge = with_docs(kb, body=NEW.replace('## Alpha\n' + HEADER, '## Alpha\n' + HEADER + '| ON-05 |\n'),
                          item_ids=kb.docs[1].item_ids + ('ON-05',))
    result = module.check_reflection(proposal('new_item', keywords=keywords), knowledge, synthetic_cutoff(instant(11).date()))
    assert result.status == status
    assert result.new_item_id == ('ON-03' if status == '반영됨' else None)
    if status == '확인 필요':
        assert result.reason == '대상 행 또는 항목 열 없음'


def test_r1_retro_internal_error_is_not_swallowed(kb, monkeypatch):
    def broken(*args):
        raise RuntimeError('synthetic internal retro bug')
    monkeypatch.setattr(module, 'retro_targets', broken)
    with pytest.raises(RuntimeError, match='synthetic internal retro bug'):
        module.reflect(proposal('new_item'), kb, [], {}, instant(11), {})


@pytest.mark.parametrize('heading', ['## Alpha   ', '##\tAlpha\t', '##Alpha', '### Alpha'])
def test_r2_section_heading_semantics(heading):
    template = document('v1', 1, None, heading + '\nselected\n## Beta\nother\n')
    expected = 'selected' if heading.startswith(('## ', '##\t')) else None
    assert module._section_body(template, 'Alpha') == expected


def test_r2_section_heading_long_whitespace_completes():
    import subprocess
    import sys
    # 별도 프로세스의 제한 시간으로 정규식 회귀가 전체 테스트를 멈추지 않게 한다.
    script = '''
import socket
from types import SimpleNamespace
from recon.reflection import _section_body
def blocked(*args, **kwargs):
    raise AssertionError('network forbidden')
socket.socket = blocked
template = SimpleNamespace(body='## Alpha' + ' ' * 100_000 + 'Z\\nbody')
assert _section_body(template, 'Alpha') is None
'''
    env = os.environ.copy()
    source_path = str(Path(__file__).resolve().parents[1] / 'src')
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (source_path, env.get('PYTHONPATH'))))
    subprocess.run([sys.executable, '-c', script], check=True, timeout=5,
                   capture_output=True, text=True, encoding='utf-8', env=env)


@pytest.fixture
def e814_kb(kb):
    second = kb.docs[1].model_copy(update={'effective_to': date(2026, 2, 12)})
    third = document('v3', 12, None, NEW + '\nSynthetic revision\n', second.item_ids)
    return KnowledgeBase((kb.docs[0], second, third, kb.docs[2]))


def e814_pending(p):
    return ChangeProposal.model_validate(p.model_dump() | {
        'judgement': '확인 필요', 'reason': 'Synthetic metadata is insufficient'})


@pytest.mark.parametrize('method', ['field_contains', 'field_values'])
@pytest.mark.parametrize('day', [11, 12])
def test_e814_item_modify_different_wording_confirms(e814_kb, method, day):
    p = e814_pending(proposal(method, fields={'비고': 'different draft'}))
    result = module.reflect(p, e814_kb, [], {}, instant(day), {})
    assert result.reflection.status == '반영됨'
    assert result.reflection.observed and result.reflection.observed_version == ('v2' if day == 11 else 'v3')
    assert result.judgement == '확정' and result.reason is None
    assert result.check == p.check and result.target == p.target


@pytest.mark.parametrize('method', ['field_contains', 'new_item', 'item_presence'])
def test_e814_future_versions_same_version_and_decline_preserve_judgement(e814_kb, method):
    p = e814_pending(proposal(method))
    before = module.reflect(p, e814_kb, [], {}, instant(), {})
    without_future = KnowledgeBase((e814_kb.docs[0], e814_kb.docs[-1]))
    assert before == module.reflect(p, without_future, [], {}, instant(), {})
    assert before.reflection.status == '남음'
    assert (before.judgement, before.reason) == (p.judgement, p.reason)
    declined = module.reflect(p, e814_kb, [], {}, instant(11),
                              {p.proposal_id: decision(p.proposal_id)})
    assert declined.reflection.status == '반영하지 않음'
    assert (declined.judgement, declined.reason) == (p.judgement, p.reason)


@pytest.mark.parametrize('method', ['field_contains', 'new_item', 'item_presence', 'text', 'template_version'])
def test_e814_matching_criteria_also_promote_judgement(kb, method):
    p = e814_pending(proposal(method))
    result = module.reflect(p, kb, [], {}, instant(11), {})
    assert result.reflection.status == '반영됨'
    assert result.judgement == '확정' and result.reason is None


def test_e814_other_item_change_does_not_confirm(kb):
    knowledge = with_docs(kb, body=NEW.replace('safer setup (v2).', 'original'))
    p = e814_pending(proposal(fields={'비고': 'different draft'}))
    result = module.reflect(p, knowledge, [], {}, instant(11), {})
    assert result.reflection.status == '남음'
    assert (result.judgement, result.reason) == (p.judgement, p.reason)


def test_e814_changes_before_proposal_version_do_not_confirm(e814_kb):
    data = proposal(fields={'비고': 'different draft'}).model_dump()
    data['target']['version'] = 'v2'
    p = e814_pending(ChangeProposal.model_validate(data))
    result = module.reflect(p, e814_kb, [], {}, instant(12), {})
    assert result.reflection.status == '남음'
    assert (result.judgement, result.reason) == (p.judgement, p.reason)


def test_e814_wrong_operation_does_not_confirm(kb):
    data = proposal('item_presence').model_dump()
    data['target']['item_id'] = 'ON-01'
    data['proposal_id'] = data['proposal_id'].replace('ON-02', 'ON-01')
    data['check'].update(method='text', item_id=None, expect_present=None, text='different draft')
    p = e814_pending(ChangeProposal.model_validate(data))
    result = module.reflect(p, kb, [], {}, instant(11), {})
    assert result.reflection.status == '확인 필요'
    assert (result.judgement, result.reason) == (p.judgement, p.reason)


@pytest.mark.parametrize('method', ['field_contains', 'field_values'])
def test_e814_other_column_change_keeps_pending(kb, method):
    p = e814_pending(proposal(method, fields={'담당': 'Other'}))
    result = module.reflect(p, kb, [], {}, instant(11), {})
    assert result.reflection.status == '남음'
    assert (result.judgement, result.reason) == (p.judgement, p.reason)


@pytest.mark.parametrize('method', ['field_contains', 'field_values'])
def test_e814_unchanged_required_column_blocks_confirmation(kb, method):
    p = e814_pending(proposal(method, fields={'담당': 'Other', '비고': 'different draft'}))
    result = module.reflect(p, kb, [], {}, instant(11), {})
    assert result.reflection.status == ('남음' if method == 'field_values' else '확인 필요')
    assert (result.judgement, result.reason) == (p.judgement, p.reason)


def test_e814_changed_then_reverted_column_is_not_confirmed(e814_kb):
    third = e814_kb.docs[2].model_copy(update={'body': OLD, 'item_ids': ('ON-01', 'ON-02')})
    knowledge = KnowledgeBase((e814_kb.docs[0], e814_kb.docs[1], third, e814_kb.docs[3]))
    p = e814_pending(proposal(fields={'비고': 'different draft'}))
    result = module.reflect(p, knowledge, [], {}, instant(12), {})
    assert result.reflection.status == '남음'
    assert (result.judgement, result.reason) == (p.judgement, p.reason)


@pytest.mark.parametrize('missing_row', [False, True])
def test_e814_r2_promoted_proposal_rejudged_after_reversion(e814_kb, missing_row):
    p = e814_pending(proposal(fields={'비고': 'different draft'}))
    promoted = module.reflect(p, e814_kb, [], {}, instant(11), {})
    assert promoted.reflection.status == '반영됨' and promoted.judgement == '확정'
    third = e814_kb.docs[2].model_copy(update={
        'body': HEADER if missing_row else OLD,
        'item_ids': () if missing_row else ('ON-01', 'ON-02')})
    knowledge = KnowledgeBase((e814_kb.docs[0], e814_kb.docs[1], third, e814_kb.docs[3]))
    result = module.reflect(promoted, knowledge, [], {}, instant(12), {})
    assert result.reflection.status == ('확인 필요' if missing_row else '남음')
    assert result.judgement == '확인 필요' and result.reason == '대상 항목 메타데이터 없음 — 후보'
    unpromoted = module.reflect(p, knowledge, [], {}, instant(12), {})
    assert result.reflection == unpromoted.reflection
    assert (unpromoted.judgement, unpromoted.reason) == (p.judgement, p.reason)
    assert result == module.reflect(result, knowledge, [], {}, instant(12), {})


@pytest.mark.parametrize('method', ['field_contains', 'field_values'])
def test_e814_r2_missing_baseline_row_does_not_confirm(kb, method):
    old = kb.docs[0].model_copy(update={'body': HEADER})
    knowledge = KnowledgeBase((old,) + kb.docs[1:])
    p = e814_pending(proposal(method, fields={'비고': 'different draft'}))
    result = module.reflect(p, knowledge, [], {}, instant(11), {})
    assert result.reflection.status == ('확인 필요' if method == 'field_contains' else '남음')
    assert (result.judgement, result.reason) == (p.judgement, p.reason)


def test_e814_r2_nonreflected_metadata_confirmation_is_preserved(kb):
    source = kb.docs[2].model_copy(update={'item_ids': ('ON-01',)})
    knowledge = KnowledgeBase(kb.docs[:2] + (source,))
    result = module.reflect(proposal(), knowledge, [], {}, instant(), {})
    assert result.reflection.status == '남음'
    assert result.judgement == '확정' and result.reason is None


@pytest.mark.parametrize('declined', [False, True])
def test_e814_r2_pending_judgement_does_not_recalculate(kb, monkeypatch, declined):
    def forbidden(*args, **kwargs):
        raise AssertionError('pending proposal must not be rejudged')
    monkeypatch.setattr(module, 'judge_impacts', forbidden)
    p = e814_pending(proposal())
    decisions = {p.proposal_id: decision(p.proposal_id)} if declined else {}
    result = module.reflect(p, kb, [], {}, instant(11) if declined else instant(), decisions)
    assert result.reflection.status == ('반영하지 않음' if declined else '남음')
    assert (result.judgement, result.reason) == (p.judgement, p.reason)


@pytest.mark.parametrize('method', ['field_contains', 'field_values'])
@pytest.mark.parametrize('baseline_value', ['', '   ', ' (v1). '])
def test_e814_r3_empty_baseline_of_real_row_counts_as_change(kb, method, baseline_value):
    old = kb.docs[0].model_copy(update={
        'body': OLD.replace('| HR | original |', f'| HR | {baseline_value} |')})
    knowledge = KnowledgeBase((old,) + kb.docs[1:])
    p = e814_pending(proposal(method, fields={'비고': 'different draft'}))

    result = module.reflect(p, knowledge, [], {}, instant(11), {})

    assert result.reflection.observed_version == 'v2'
    assert result.reflection.observed == '비고: safer setup (v2).'
    assert result.reflection.status == '반영됨'
    assert result.judgement == '확정' and result.reason is None
    assert result.reflection.reason is None


@pytest.mark.parametrize('method', ['field_contains', 'field_values'])
@pytest.mark.parametrize('title', ['', '   ', ' (v1). ', None])
@pytest.mark.parametrize('matches_draft', [False, True])
def test_e817_empty_approximate_row_requires_matching_draft(kb, method, title, matches_draft):
    body = OLD.replace('| HR | original |', '| HR |   |')
    if title is None:
        body = body.replace('| 항목 |', '| 제목 |')
    else:
        body = body.replace('| Setup |', f'| {title} |')
    old = kb.docs[0].model_copy(update={'body': body})
    knowledge = KnowledgeBase((old,) + kb.docs[1:])
    p = e814_pending(proposal(method, fields={
        '비고': 'safer setup' if matches_draft else 'different draft'}))
    result = module.reflect(p, knowledge, [], {}, instant(11), {})
    expected = '반영됨' if matches_draft else '확인 필요' if method == 'field_contains' else '남음'
    assert result.reflection.status == expected
    if not matches_draft:
        assert (result.judgement, result.reason) == (p.judgement, p.reason)


@pytest.mark.parametrize('method', ['field_contains', 'field_values'])
@pytest.mark.parametrize('today_value', ['', '   ', ' (v2). '])
def test_e817_empty_today_cell_is_not_a_change(kb, method, today_value):
    old = kb.docs[0].model_copy(update={
        'body': OLD.replace('| HR | original |', '| HR |   |')})
    today = kb.docs[1].model_copy(update={
        'body': NEW.replace('safer setup (v2).', today_value)})
    knowledge = KnowledgeBase((old, today) + kb.docs[2:])
    p = e814_pending(proposal(method, fields={'비고': 'different draft'}))
    result = module.reflect(p, knowledge, [], {}, instant(11), {})
    assert result.reflection.status == '남음'
    assert (result.judgement, result.reason) == (p.judgement, p.reason)


@pytest.mark.parametrize('method', ['field_contains', 'field_values'])
@pytest.mark.parametrize('all_changed', [False, True])
def test_e817_empty_baseline_requires_all_designated_cells_to_change(kb, method, all_changed):
    old = kb.docs[0].model_copy(update={
        'body': OLD.replace('| HR | original |', '| HR |   |')})
    today = kb.docs[1].model_copy(update={
        'body': NEW.replace('| Setup | HR |', '| Setup | Other |') if all_changed else NEW})
    knowledge = KnowledgeBase((old, today) + kb.docs[2:])
    p = e814_pending(proposal(method, fields={'비고': 'different draft', '담당': 'Third'}))
    result = module.reflect(p, knowledge, [], {}, instant(11), {})
    expected = '반영됨' if all_changed else '확인 필요' if method == 'field_contains' else '남음'
    assert result.reflection.status == expected


@pytest.mark.parametrize('method', ['field_contains', 'field_values'])
def test_e817_filled_cell_still_requires_later_template(kb, method):
    old = kb.docs[0].model_copy(update={
        'body': OLD.replace('| HR | original |', '| HR |   |')})
    today = kb.docs[1].model_copy(update={'effective_from': old.effective_from})
    knowledge = KnowledgeBase((old, today) + kb.docs[2:])
    p = proposal(method, fields={'비고': 'different draft'})
    result = module._field_check(p, knowledge, instant(11).date(), today)
    assert result.status == ('확인 필요' if method == 'field_contains' else '남음')


@pytest.fixture
def e816_kb(kb):
    old = kb.docs[0].model_copy(update={
        'body': OLD.replace('비고', VERSION_SUMMARY_FIELD)})
    today = kb.docs[1].model_copy(update={
        'body': NEW.replace('비고', VERSION_SUMMARY_FIELD).replace('| Setup |', '| Revised setup |')})
    return KnowledgeBase((old, today) + kb.docs[2:])


@pytest.mark.parametrize('method', ['field_values', 'field_contains'])
@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('scenario', ['matching', 'changed', 'unchanged'])
def test_e816_summary_field_requires_review(e816_kb, method, mixed, scenario):
    day = 10 if scenario == 'unchanged' else 11
    fields = {VERSION_SUMMARY_FIELD: 'safer setup' if scenario == 'matching' else 'different draft'}
    if mixed:
        fields['항목'] = 'Revised setup' if scenario == 'matching' else 'different title'
    result = module.check_reflection(proposal(method, fields=fields), e816_kb, synthetic_cutoff(instant(day).date()))
    assert result.status == '확인 필요'
    assert result.reason and '판마다' in result.reason and '반영 기준' in result.reason
    assert result.observed_version == ('v1' if day == 10 else 'v2')
    assert result.checked_on == instant(day).date()


@pytest.mark.parametrize('method', ['field_values', 'field_contains'])
@pytest.mark.parametrize('mixed', [False, True])
def test_e816_summary_field_decision_takes_priority(e816_kb, method, mixed):
    fields = {VERSION_SUMMARY_FIELD: 'safer setup'}
    if mixed:
        fields['항목'] = 'Revised setup'
    p = proposal(method, fields=fields)
    declined = decision(p.proposal_id)
    result = module.reflect(p, e816_kb, [], {}, instant(11), {p.proposal_id: declined})
    assert result.reflection.status == '반영하지 않음'
    assert result.reflection.decision == declined


@pytest.mark.parametrize('method', ['field_values', 'field_contains'])
def test_e816_summary_field_without_original_preserves_reason(method):
    p = proposal(method, fields={VERSION_SUMMARY_FIELD: 'safer setup'})
    result = module.check_reflection(p, KnowledgeBase(()), synthetic_cutoff(instant(11).date()))
    assert result.status == '확인 필요'
    assert result.reason == '원본과 수정 기록이 없어 대조할 수 없음 — HR 확인'
    assert result.observed_version is None


@pytest.mark.parametrize('method', ['field_values', 'field_contains'])
def test_e816_other_field_is_still_checked(e816_kb, method):
    p = proposal(method, fields={'항목': 'Revised setup'})
    result = module.check_reflection(p, e816_kb, synthetic_cutoff(instant(11).date()))
    assert result.status == '반영됨'


@pytest.mark.parametrize('method', ['item_presence', 'new_item', 'text', 'template_version'])
def test_e816_other_methods_keep_results_with_summary_column(kb, e816_kb, method):
    p = proposal(method)
    result = module.check_reflection(p, e816_kb, synthetic_cutoff(instant(11).date()))
    original = module.check_reflection(p, kb, synthetic_cutoff(instant(11).date()))
    # 문서 본문을 바꿨으므로 관측 문자열은 달라져도 판정과 메타데이터는 같다.
    assert result.model_dump(exclude={'observed'}) == original.model_dump(exclude={'observed'})
    assert result.status == '반영됨'


@pytest.fixture
def e816_checklist_text(e816_kb):
    knowledge = KnowledgeBase(tuple(doc.model_copy(update={'id': CHECKLIST_DOC_ID})
                                    if doc.id == 'synthetic-template' else doc
                                    for doc in e816_kb.docs))
    data = proposal('text').model_dump()
    data['target']['doc_id'] = CHECKLIST_DOC_ID
    data['proposal_id'] = data['proposal_id'].replace('synthetic-template', CHECKLIST_DOC_ID)
    return ChangeProposal.model_validate(data), knowledge


@pytest.mark.parametrize('day', [10, 11])
@pytest.mark.parametrize('text', ['safer setup', 'different draft'])
@pytest.mark.parametrize('section', ['Alpha', 'Beta', 'absent'])
def test_e816_checklist_text_requires_review_without_comparison(
        e816_checklist_text, monkeypatch, day, text, section):
    p, knowledge = e816_checklist_text
    data = p.model_dump()
    data['check']['text'] = text
    data['target']['section'] = section
    p = ChangeProposal.model_validate(data)
    today = knowledge.effective(CHECKLIST_DOC_ID, instant(day).date())
    assert VERSION_SUMMARY_FIELD in today.body
    if day == 11 and text == 'safer setup':
        assert text in module.row_cells(today, 'ON-01')[VERSION_SUMMARY_FIELD]

    def forbidden(*args, **kwargs):
        raise AssertionError('checklist text must not compare sections or versions')

    monkeypatch.setattr(module, '_section_body', forbidden)
    monkeypatch.setattr(module, '_baseline', forbidden)
    result = module.check_reflection(p, knowledge, synthetic_cutoff(instant(day).date()))
    assert result.status == '확인 필요'
    assert result.reason and all(word in result.reason for word in ('양식', '판 요약 칸', '문구 대조', '반영 기준'))
    assert result.observed_version == ('v1' if day == 10 else 'v2')
    assert result.checked_on == instant(day).date()


def test_e816_checklist_text_decision_takes_priority(e816_checklist_text, monkeypatch):
    p, knowledge = e816_checklist_text
    declined = decision(p.proposal_id)

    def forbidden(*args, **kwargs):
        raise AssertionError('human decision must precede text checking')

    monkeypatch.setattr(module, '_text_check', forbidden)
    result = module.reflect(p, knowledge, [], {}, instant(11), {p.proposal_id: declined})
    assert result.reflection.status == '반영하지 않음'
    assert result.reflection.decision == declined


def test_e816_checklist_text_without_original_preserves_reason(e816_checklist_text):
    p, _ = e816_checklist_text
    result = module.check_reflection(p, KnowledgeBase(()), synthetic_cutoff(instant(11).date()))
    assert result.status == '확인 필요'
    assert result.reason == '원본과 수정 기록이 없어 대조할 수 없음 — HR 확인'
    assert result.observed_version is None
