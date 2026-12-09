"""E8-30-01: synthetic version differences, proposals and reflection."""
from collection_helpers import synthetic_cutoff

from collection_helpers import SuccessfulCollection
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from recon import freshness
from recon.drafter import DraftItem, row_cells
from recon.judge import KST
from recon.knowledge import CHECKLIST_DOC_ID, KnowledgeBase, KnowledgeDoc
from recon.output import ChangeProposal, FreshnessFile, ReflectionCheck
from recon.proposals import build_freshness
from recon.reflection import check_reflection

SYNTHETIC_EMAIL = 'person' + '@' + 'example.invalid'


def instant(day=11):
    return datetime(2026, 2, day, 18, tzinfo=KST)


def doc(id_, version, start, body, items=(), end=None, **extra):
    return KnowledgeDoc(**(dict(observed_at="2000-01-01T00:00:00+09:00",
        id=id_, kind='template' if id_ == CHECKLIST_DOC_ID else 'policy', title='Synthetic',
        source='synthetic:source', version=version, effective_from=date(2026, 2, start),
        effective_to=date(2026, 2, end) if end else None, item_ids=items,
        access_scope='llm_allowed', body=body, path=Path('synthetic.md'), observed_basis='manifest', observed_precision='second', observed_kind='observed') | extra))


HEADER = '## Alpha\n| ID | 항목 | 비고 |\n| --- | --- | --- |\n'
PADDING_ITEMS = tuple(f'ON-{i:02d}' for i in range(10, 30))
PADDING = ''.join(f'| {item} | 무관항목 | 유지 |\n' for item in PADDING_ITEMS)
OLD = HEADER + '| ON-01 | Setup | deprecated legacy restriction |\n| ON-02 | obsolete security requirement | remove |\n' + PADDING
NEW = HEADER + '| ON-01 | Setup | revised security requirement |\n| ON-03 | security training workshop | new |\n' + PADDING
SOURCE = 'deprecated legacy restriction obsolete security requirement revised security requirement security training workshop'


def knowledge(*sources):
    return KnowledgeBase((
        doc(CHECKLIST_DOC_ID, 'v1', 1, OLD, ('ON-01', 'ON-02') + PADDING_ITEMS, end=11),
        doc(CHECKLIST_DOC_ID, 'v2', 11, NEW, ('ON-01', 'ON-03') + PADDING_ITEMS),
        *(sources or (doc('synthetic-policy', 'p1', 5, SOURCE),))))


def check(method, item_id=None, **values):
    return ReflectionCheck(**(dict(method=method, item_id=item_id, fields={}, keywords=[],
                                  expect_present=None, version=None, text=None) | values))


class EmptyCollector(SuccessfulCollection):
    def cases(self, as_of):
        return []


class StubDrafter:
    def __init__(self, drafts=()):
        self.drafts = drafts
        self.calls = 0

    def draft(self, *args, **kwargs):
        self.calls += 1
        return SimpleNamespace(drafts=self.drafts, model='synthetic', prompt_version='synthetic', attempts=1)


def build(kb, drafter, day=11, prev=None):
    return build_freshness(EmptyCollector(), {}, kb, instant(day), prev=prev, drafter=drafter,
                           runner='pipeline', rules_version='synthetic')


@pytest.mark.parametrize(('old', 'new', 'source', 'hits'), [
    ('same', 'same', 'same', 0), ('abc', 'xyz', '12345', 0),
    ('', '가나다 라마바!', '가나다라마바', 4),
    ('obsolete security requirement', '', SOURCE, 25),
])
def test_changed_trigrams(old, new, source, hits):
    baseline = doc(CHECKLIST_DOC_ID, 'v1', 1, HEADER)
    assert freshness.template_source_relevance(old, new, source, baseline) == hits


def test_relevance_uses_changed_spans_only():
    baseline = doc(CHECKLIST_DOC_ID, 'v1', 1, HEADER)
    assert freshness.template_source_relevance('common unchanged abc', 'common unchanged xyz', 'common unchanged', baseline) == 0
    assert freshness.RELEVANCE_MIN_HITS == 6


def test_impacts_unique_source_and_operations():
    impacts = freshness.template_diff_impacts(knowledge(), instant())
    assert [(i.change.item_id, i.change.op) for i in impacts] == [
        ('ON-01', 'modify'), ('ON-02', 'remove'), ('ON-03', 'add')]
    assert all(i.judgement == '확정' and i.reason is None for i in impacts)
    add = impacts[-1]
    assert add.section == 'Alpha' and add.keywords == ('security', 'training', 'workshop')


@pytest.mark.parametrize('extra', [
    dict(effective_from=date(2026, 2, 1)), dict(effective_from=date(2026, 2, 12)),
    dict(effective_to=date(2026, 2, 11)), dict(access_scope='code_only'),
    dict(kind='history'), dict(body='unrelated'), dict(body=SOURCE + ' labels.jsonl'),
])
def test_ineligible_sources_excluded(extra):
    source = doc('synthetic-policy', 'p1', 5, SOURCE).model_copy(update=extra)
    assert freshness.template_diff_impacts(knowledge(source), instant()) == ()


def test_multiple_sources_rank_hits_then_id_and_version():
    a = doc('a-policy', 'p1', 5, SOURCE)
    b = doc('b-policy', 'p1', 5, SOURCE)
    for sources in ((b, a), (a, b)):
        impacts = freshness.template_diff_impacts(knowledge(*sources), instant())
        assert all(i.source.id == 'a-policy' and i.judgement == '확인 필요' and i.reason for i in impacts)
    shorter = a.model_copy(update={'body': 'security'})
    assert freshness.template_diff_impacts(knowledge(shorter, b), instant())[-1].source.id == 'b-policy'


def test_all_observed_pairs_and_future_exclusion():
    kb = knowledge()
    middle = kb.docs[1].model_copy(update={'effective_to': date(2026, 2, 15)})
    third = doc(CHECKLIST_DOC_ID, 'v3', 15, NEW.replace('revised security requirement', 'updated access authorization'), ('ON-01', 'ON-03'))
    later = doc('later-policy', 'p1', 14, 'revised security requirement updated access authorization')
    kb = KnowledgeBase((kb.docs[0], middle, third, kb.docs[2], later))
    assert freshness.template_diff_impacts(kb, instant(10)) == ()
    assert len(freshness.template_diff_impacts(kb, instant(11))) == 3
    pairs = {(i.change.old_version, i.change.new_version) for i in freshness.template_diff_impacts(kb, instant(15))}
    assert pairs == {('v1', 'v2'), ('v2', 'v3')}


def test_keywords_unique_to_other_added_titles_and_source_priority():
    kb = knowledge()
    body = NEW.replace('security training workshop', 'zzqq security training workshop')
    body += '| ON-04 | security unrelated | other |\n'
    new = kb.docs[1].model_copy(update={'body': body, 'item_ids': ('ON-01', 'ON-03', 'ON-04')})
    impacts = freshness.template_diff_impacts(KnowledgeBase((kb.docs[0], new, kb.docs[2])), instant())
    add = next(i for i in impacts if i.change.item_id == 'ON-03')
    assert add.keywords == ('training', 'workshop', 'zzqq')


def test_no_eligible_keywords_marks_impact_uncertain():
    kb = knowledge()
    body = NEW.replace('security training workshop', 'a b c').replace('| new |', '| reference procedure |')
    source = kb.docs[2].model_copy(update={'body': SOURCE + ' reference procedure'})
    new = kb.docs[1].model_copy(update={'body': body})
    add = next(i for i in freshness.template_diff_impacts(KnowledgeBase((kb.docs[0], new, source)), instant())
               if i.change.op == 'add')
    assert add.keywords == () and add.judgement == '확인 필요' and add.reason


def test_build_contract_stable_ids_and_disabled_drafter():
    kb = knowledge()
    drafter = StubDrafter()
    first = build(kb, drafter)
    assert first is not None and len(first.proposals) == 3
    FreshnessFile.model_validate_json(first.model_dump_json())
    assert build(kb, None) is None
    second = build(kb, drafter, 12, first)
    assert [p.proposal_id for p in first.proposals] == [p.proposal_id for p in second.proposals]
    by_op = {p.op: p for p in first.proposals}
    assert by_op['add'].proposal_id.endswith('/new-1003/add')
    assert by_op['add'].target.item_id is None and by_op['add'].reflection.new_item_id == 'ON-03'
    assert by_op['add'].proposed == 'security training workshop'
    assert by_op['remove'].proposed is None and by_op['remove'].check.expect_present is False
    for p in first.proposals:
        assert p.target.version == 'v1' and p.quote is None
        assert p.reflection.status == '반영됨'
        assert set(p.evidence_refs) == {'kms:onboarding-checklist@v1', 'kms:onboarding-checklist@v2', 'kms:synthetic-policy@p1'}
        if p.op != 'add':
            assert p.current in OLD


def test_reflected_draft_claims_add_and_modify_before_diff_merge():
    drafts = (
        DraftItem(item_id=None, section='Alpha', op='add', proposed='security', quote=None,
                  check=check('new_item', keywords=['security'])),
        DraftItem(item_id='ON-01', section=None, op='modify', proposed='revised', quote=None,
                  check=check('field_contains', 'ON-01', fields={'비고': 'revised'})),
    )
    # Draft on the old template, then carry forward and observe the new version.
    first = build(knowledge(), StubDrafter(drafts), day=5)
    assert len(first.proposals) == 2
    result = build(knowledge(), StubDrafter(), prev=first)
    assert len(result.proposals) == 3
    assert {p.proposal_id for p in first.proposals} <= {p.proposal_id for p in result.proposals}
    assert sum(p.op == 'add' for p in result.proposals) == 1


def test_new_item_partial_unique_max_and_tie():
    p = next(p for p in build(knowledge(), StubDrafter()).proposals if p.op == 'add')
    p = ChangeProposal.model_validate(p.model_dump() | {'check': check('new_item', keywords=['security', 'missing']).model_dump()})
    assert check_reflection(p, knowledge(), synthetic_cutoff(instant().date())).new_item_id == 'ON-03'
    kb = knowledge()
    new = kb.docs[1].model_copy(update={'body': NEW + '| ON-04 | security other | other |\n', 'item_ids': ('ON-01', 'ON-03', 'ON-04')})
    result = check_reflection(p, KnowledgeBase((kb.docs[0], new, kb.docs[2])), synthetic_cutoff(instant().date()))
    assert result.status == '확인 필요' and result.reason == '새 항목 후보가 둘 이상'


def test_modify_wrong_field_confirms_unique_source_window_change():
    p = next(p for p in build(knowledge(), StubDrafter()).proposals if p.op == 'modify')
    p = ChangeProposal.model_validate(p.model_dump() | {'check': check('field_contains', 'ON-01', fields={'항목': 'expected title'}).model_dump()})
    result = check_reflection(p, knowledge(), synthetic_cutoff(instant().date()))
    assert result.status == '반영됨'
    kb = knowledge()
    unrelated = kb.docs[2].model_copy(update={'body': 'unrelated'})
    result = check_reflection(p, KnowledgeBase((*kb.docs[:2], unrelated)), synthetic_cutoff(instant().date()))
    assert result.status == '남음'
    assert row_cells(kb.docs[0], 'ON-01')['항목'] == row_cells(kb.docs[1], 'ON-01')['항목']


@pytest.mark.parametrize(('text', 'expected'), [('abcdefg', False), ('abcdefgh', True)])
def test_relevance_threshold_is_inclusive(text, expected):
    old = doc(CHECKLIST_DOC_ID, 'v1', 1, HEADER, (), end=11)
    new = doc(CHECKLIST_DOC_ID, 'v2', 11, HEADER + f'| ON-03 | {text} | |\n', ('ON-03',))
    source = doc('synthetic-policy', 'p1', 11, text)
    impacts = freshness.template_diff_impacts(KnowledgeBase((old, new, source)), instant())
    assert bool(impacts) is expected
    if expected:
        assert impacts[0].hits == 6


def test_pair_failure_logs_and_keeps_other_pairs(monkeypatch, caplog):
    kb = knowledge()
    third = doc(CHECKLIST_DOC_ID, 'v3', 15, NEW + '| ON-04 | security update | |\n', ('ON-01', 'ON-03', 'ON-04'))
    later = doc('later-policy', 'p2', 14, 'security update')
    kb = KnowledgeBase((*kb.docs, third, later))
    original = KnowledgeBase.version

    def fail_first(self, id_, version, day):
        if version == 'v1':
            raise freshness.KnowledgeError('synthetic')
        return original(self, id_, version, day)

    monkeypatch.setattr(KnowledgeBase, 'version', fail_first)
    impacts = freshness.template_diff_impacts(kb, instant(15))
    assert len(impacts) == 1 and impacts[0].change.new_version == 'v3'
    assert 'template_diff_unavailable' in caplog.text


def test_contract_rejection_for_empty_keywords_does_not_invent_words(caplog):
    kb = knowledge()
    new = kb.docs[1].model_copy(update={
        'body': NEW.replace('security training workshop', 'a b c').replace('| new |', '| reference procedure |')})
    source = kb.docs[2].model_copy(update={'body': SOURCE + ' reference procedure'})
    result = build(KnowledgeBase((kb.docs[0], new, source)), StubDrafter())
    assert all(p.op != 'add' for p in result.proposals)
    assert 'proposal_contract_rejected' in caplog.text


def test_same_day_draft_claims_modify():
    draft = DraftItem(item_id='ON-01', section=None, op='modify', proposed='revised', quote=None,
                     check=check('field_contains', 'ON-01', fields={'비고': 'revised'}))
    result = build(knowledge(doc('synthetic-policy', 'p1', 11, SOURCE)), StubDrafter((draft,)))
    assert len(result.proposals) == 3
    assert next(p for p in result.proposals if p.op == 'modify').target.version == 'v2'


def test_source_and_operation_are_part_of_claim_key():
    from recon.proposals import _diff_proposals

    kb = knowledge()
    impacts = freshness.template_diff_impacts(kb, instant())
    claimed = {('other-policy', 'p1', 'ON-01', 'modify'),
               ('synthetic-policy', 'p1', 'ON-02', 'modify'),
               ('synthetic-policy', 'other-version', 'ON-03', 'add')}
    assert len(_diff_proposals(impacts, claimed, kb, [], {}, instant())) == 3


def test_deleted_only_modify_and_unchanged_bump():
    kb = knowledge()
    p = next(p for p in build(kb, StubDrafter()).proposals if p.op == 'modify')
    p = ChangeProposal.model_validate(p.model_dump() | {
        'check': check('field_contains', 'ON-01', fields={'항목': 'expected title', '비고': 'expected note'}).model_dump()})
    deleted = kb.docs[1].model_copy(update={
        'body': OLD.replace('deprecated legacy restriction', '').replace('| ON-02 | obsolete security requirement | remove |\n', '')})
    assert check_reflection(p, KnowledgeBase((kb.docs[0], deleted, kb.docs[2])), synthetic_cutoff(instant().date())).status == '반영됨'
    unchanged = kb.docs[1].model_copy(update={'body': OLD})
    assert check_reflection(p, KnowledgeBase((kb.docs[0], unchanged, kb.docs[2])), synthetic_cutoff(instant().date())).status == '남음'


def test_review_common_grams_removed_at_ratio_boundary():
    items = tuple(f'ON-{i:02d}' for i in range(1, 21))
    rows = ''.join(f'| {item} | {"routine phrase" if i < 2 else "other"} | |\n'
                   for i, item in enumerate(items))
    old = doc(CHECKLIST_DOC_ID, 'v1', 1, HEADER + rows, items)
    assert freshness.COMMON_GRAM_ROW_RATIO == 0.1
    score = freshness.template_source_relevance('', 'routine phrase', 'routine phrase', old)
    assert score < freshness.RELEVANCE_MIN_HITS
    # One of twenty rows is below the inclusive 10% cutoff.
    sparse = old.model_copy(update={'body': old.body.replace('routine phrase', 'unique phrase', 1)})
    assert freshness.template_source_relevance('', 'routine phrase', 'routine phrase', sparse) >= 5


def test_review_header_grams_always_excluded():
    old = doc(CHECKLIST_DOC_ID, 'v1', 1, HEADER.replace('비고', 'administrative guidance'))
    assert freshness.template_source_relevance('', 'administrative guidance', 'administrative guidance', old) == 0


def test_review_common_only_source_not_proposed():
    old = doc(CHECKLIST_DOC_ID, 'v1', 1, HEADER + '| ON-01 | routine phrase | |\n', ('ON-01',), end=11)
    new = doc(CHECKLIST_DOC_ID, 'v2', 11, old.body + '| ON-03 | routine phrase | |\n', ('ON-01', 'ON-03'))
    source = doc('irrelevant-policy', 'p1', 5, 'routine phrase')
    assert freshness.template_diff_impacts(KnowledgeBase((old, new, source)), instant()) == ()


def test_review_redacted_relevance_shared_by_proposal_and_reflection():
    old = doc(CHECKLIST_DOC_ID, 'v1', 1, HEADER)
    assert freshness.template_source_relevance('', SYNTHETIC_EMAIL, SYNTHETIC_EMAIL, old) < 5
    source = doc('synthetic-policy', 'p1', 5, SYNTHETIC_EMAIL)
    new = doc(CHECKLIST_DOC_ID, 'v2', 11, HEADER + f'| ON-03 | {SYNTHETIC_EMAIL} | |\n', ('ON-03',))
    assert freshness.template_diff_impacts(KnowledgeBase((old, new, source)), instant()) == ()


def test_review_nfd_and_nfc_are_equivalent():
    import unicodedata

    text = '가나다라마바사'
    nfd = unicodedata.normalize('NFD', text)
    baseline = doc(CHECKLIST_DOC_ID, 'v1', 1, HEADER)
    assert freshness.template_source_relevance('', nfd, text, baseline) == 5
    assert freshness.template_source_relevance(text, nfd, text, baseline) == 0


def test_review_diff_self_claim_does_not_block_pending_add_cleanup():
    source = doc('synthetic-policy', 'p1', 11, SOURCE)
    draft = DraftItem(item_id=None, section='Alpha', op='add', proposed='security', quote=None,
                      check=check('new_item', keywords=['security']))
    result = build(knowledge(source), StubDrafter((draft,)))
    adds = [p for p in result.proposals if p.op == 'add']
    assert len(adds) == 1
    assert not any(p.proposal_id.endswith('/new-1/add') for p in result.proposals)
    confirmed, = adds
    assert confirmed.proposal_id.endswith('/new-1003/add')
    assert confirmed.judgement == '확정' and confirmed.reflection.new_item_id == 'ON-03'


def test_review_decisions_filtered_once_after_merge(monkeypatch, caplog):
    from recon import proposals as module
    from recon.output import Decision

    pid = 'onboarding-checklist@synthetic-policy@p1/new-1003/add'
    decision = Decision(proposal_id=pid, decision='반영하지 않음', by='Synthetic', at=instant(), note=None, ref='synthetic:decision')
    calls = []
    original = module.known_decisions

    def observe(decisions, ids):
        calls.append(set(ids))
        return original(decisions, ids)

    monkeypatch.setattr(module, 'known_decisions', observe)
    result = build_freshness(EmptyCollector(), {}, knowledge(), instant(), prev=None, drafter=StubDrafter(),
                             runner='pipeline', rules_version='synthetic', decisions={pid: decision})
    assert len(calls) == 1 and calls[0] == {p.proposal_id for p in result.proposals}
    assert next(p for p in result.proposals if p.proposal_id == pid).reflection.status == '반영하지 않음'
    assert 'unknown_proposal' not in caplog.text


def test_review_type_error_propagates(monkeypatch):
    from recon import proposals as module

    def broken(*args, **kwargs):
        raise TypeError('programming error')

    monkeypatch.setattr(module, '_proposal', broken)
    with pytest.raises(TypeError, match='programming error'):
        build(knowledge(), StubDrafter())


def test_review_ambiguous_sources_stay_uncertain_after_reflection():
    result = build(knowledge(doc('a-policy', 'p1', 5, SOURCE), doc('b-policy', 'p1', 5, SOURCE)), StubDrafter())
    assert len(result.proposals) == 3
    assert all(p.judgement == '확인 필요' and p.reason == '관련 원본이 둘 이상' for p in result.proposals)


def test_redecision_whole_row_contributes_with_unique_source():
    kb = knowledge()
    p = next(p for p in build(kb, StubDrafter()).proposals if p.op == 'modify')
    p = ChangeProposal.model_validate(p.model_dump() | {
        'check': check('field_contains', 'ON-01', fields={'항목': 'expected', 'ID': 'other'}).model_dump()})
    new = kb.docs[1].model_copy(update={'body': NEW.replace('| Setup |', '| zzqq |')})
    result = check_reflection(p, KnowledgeBase((kb.docs[0], new, kb.docs[2])), synthetic_cutoff(instant().date()))
    assert result.status == '반영됨'


def wrong_field_proposal(kb):
    p = next(p for p in build(kb, StubDrafter()).proposals if p.op == 'modify')
    return ChangeProposal.model_validate(p.model_dump() | {
        'check': check('field_contains', 'ON-01', fields={'항목': 'expected title'}).model_dump()})


def test_redecision_later_change_outside_source_window_keeps_pending():
    kb = knowledge()
    p = wrong_field_proposal(kb)
    # No relevant change in v1 -> v2. Only the later v2 -> v3 changes the row.
    middle = kb.docs[1].model_copy(update={'body': OLD, 'effective_to': date(2026, 2, 15)})
    later = doc(CHECKLIST_DOC_ID, 'v3', 15, NEW, ('ON-01', 'ON-03') + PADDING_ITEMS)
    observed = KnowledgeBase((kb.docs[0], middle, later, kb.docs[2]))
    assert check_reflection(p, observed, synthetic_cutoff(instant(15).date())).status == '남음'


def test_redecision_two_related_sources_do_not_confirm():
    kb = knowledge()
    p = wrong_field_proposal(kb)
    other = doc('another-policy', 'p1', 6, SOURCE)
    result = check_reflection(p, KnowledgeBase((*kb.docs, other)), synthetic_cutoff(instant().date()))
    assert result.status == '남음'


def test_redecision_matched_source_identity_required():
    kb = knowledge()
    p = wrong_field_proposal(kb)
    # The only related source is another document, not the proposal's source.
    unrelated = kb.docs[2].model_copy(update={'body': 'unrelated'})
    other = doc('another-policy', 'p1', 6, SOURCE)
    result = check_reflection(p, KnowledgeBase((*kb.docs[:2], unrelated, other)), synthetic_cutoff(instant().date()))
    assert result.status == '남음'


def test_review2_baseline_already_new_version_stays_pending():
    kb = knowledge()
    p = wrong_field_proposal(kb)
    p = ChangeProposal.model_validate(p.model_dump() | {'target': p.target.model_dump() | {'version': 'v2'}})
    assert check_reflection(p, kb, synthetic_cutoff(instant().date())).status == '남음'


@pytest.mark.parametrize('body', [OLD, NEW.replace('revised security requirement', 'unrelated later edit')])
def test_review2_reverted_or_reedited_row_not_confirmed(body):
    kb = knowledge()
    p = wrong_field_proposal(kb)
    middle = kb.docs[1].model_copy(update={'effective_to': date(2026, 2, 15)})
    later = doc(CHECKLIST_DOC_ID, 'v3', 15, body, ('ON-01', 'ON-03') + PADDING_ITEMS)
    assert check_reflection(p, KnowledgeBase((kb.docs[0], middle, later, kb.docs[2])), synthetic_cutoff(instant(15).date())).status == '남음'


def test_review2_later_version_with_same_row_is_confirmed():
    kb = knowledge()
    p = wrong_field_proposal(kb)
    middle = kb.docs[1].model_copy(update={'effective_to': date(2026, 2, 15)})
    later = doc(CHECKLIST_DOC_ID, 'v3', 15, NEW + '\nOther prose', ('ON-01', 'ON-03') + PADDING_ITEMS)
    assert check_reflection(p, KnowledgeBase((kb.docs[0], middle, later, kb.docs[2])), synthetic_cutoff(instant(15).date())).status == '반영됨'


def test_review2_expiration_after_pair_does_not_change_impacts():
    kb = knowledge(doc('synthetic-policy', 'p1', 5, SOURCE, end=12))
    before = freshness.template_diff_impacts(kb, instant(11))
    after = freshness.template_diff_impacts(kb, instant(15))
    assert len(before) == 3 and after == before
    p = wrong_field_proposal(kb)
    assert check_reflection(p, kb, synthetic_cutoff(instant(15).date())).status == '반영됨'


def test_review2_common_grams_computed_once_per_immutable_version(monkeypatch):
    baseline = doc(CHECKLIST_DOC_ID, 'cache-test', 1, '| cache sentinel |\n')
    original = freshness._trigrams
    calls = []

    def observe(text):
        if text == '| cache sentinel |':
            calls.append(text)
        return original(text)

    monkeypatch.setattr(freshness, '_trigrams', observe)
    for _ in range(3):
        assert freshness.template_source_relevance('', 'unique training', 'unique training', baseline) >= 6
    assert len(calls) == 1
    changed = baseline.model_copy(update={'body': '| unique training |\n'})
    assert freshness.template_source_relevance('', 'unique training', 'unique training', changed) == 0


def test_review_contract_log_identifies_item_and_source(caplog):
    from recon.proposals import _diff_proposals
    from dataclasses import replace

    kb = knowledge()
    impact = next(i for i in freshness.template_diff_impacts(kb, instant()) if i.change.op == 'add')
    assert _diff_proposals((replace(impact, keywords=()),), set(), kb, [], {}, instant()) == ()
    assert 'item=ON-03 source=synthetic-policy@p1' in caplog.text


def test_new_item_unique_larger_score_wins():
    kb = knowledge()
    p = next(p for p in build(kb, StubDrafter()).proposals if p.op == 'add')
    new = kb.docs[1].model_copy(update={
        'body': NEW + '| ON-04 | security unrelated | other |\n', 'item_ids': ('ON-01', 'ON-03', 'ON-04')})
    assert check_reflection(p, KnowledgeBase((kb.docs[0], new, kb.docs[2])), synthetic_cutoff(instant().date())).new_item_id == 'ON-03'


def test_version_summary_excluded_and_diff_display_redacted():
    from recon.drafter import VERSION_SUMMARY_FIELD

    kb = knowledge()
    def update(template, value):
        return template.model_copy(update={'body': template.body.replace('| 비고 |', f'| 비고 | {VERSION_SUMMARY_FIELD} |')
                                          .replace('requirement |', f'requirement | {value} |')
                                          .replace('restriction |', f'restriction | {value} |')})
    old = update(kb.docs[0], 'v1').model_copy(update={
        'body': update(kb.docs[0], 'v1').body.replace('deprecated legacy restriction', f'deprecated legacy restriction {SYNTHETIC_EMAIL}')})
    result = build(KnowledgeBase((old, update(kb.docs[1], 'v2'), kb.docs[2])), StubDrafter())
    p = next(p for p in result.proposals if p.op == 'modify')
    assert VERSION_SUMMARY_FIELD not in p.check.fields
    assert SYNTHETIC_EMAIL not in p.current
