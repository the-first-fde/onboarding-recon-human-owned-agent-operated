"""E8-30-12: synthetic replacement candidates keep precommit removals pending."""

from collection_helpers import SuccessfulCollection
from datetime import date

import pytest

from test_precommit import document, draft, evidence, instant
from recon.knowledge import CHECKLIST_DOC_ID, KnowledgeBase
from recon.output import Decision, FreshnessFile, SCHEMA_VERSION, make_proposal_id
from recon.freshness import template_diff_impacts
from recon.proposals import _KnowledgeLink, _diff_proposals, build_freshness, to_proposals
from recon.reflection import guard_remove_replacements, reflect


class Collector(SuccessfulCollection):
    def cases(self, as_of):
        return []


def snapshot(proposals):
    proposals = sorted(proposals, key=lambda p: p.proposal_id)
    return FreshnessFile(schema_version=SCHEMA_VERSION, as_of=instant(), runner='pipeline',
                         rules_version='synthetic', knowledge_version='synthetic', signals=[],
                         proposals=list(proposals), summary=FreshnessFile.summarize([], proposals))


def carry(kb, previous, day=11, decisions=None):
    return build_freshness(Collector(), {}, kb, instant(day), prev=previous, drafter=None,
                           runner='pipeline', rules_version='synthetic', decisions=decisions)


def pair(evidence, include_add=True, metadata=False):
    source, template = evidence
    if metadata:
        source = source.model_copy(update={'item_ids': ('ON-01',)})
    kb = KnowledgeBase((source, template))
    drafts = [draft('remove')] + ([draft('add')] if include_add else [])
    return kb, to_proposals(_KnowledgeLink(source, ()), drafts, kb, [], {}, instant())


def removal(proposals):
    return next(p for p in proposals if p.op == 'remove')


def test_draft_replacement_is_pending_and_order_independent(evidence):
    kb, proposals = pair(evidence)
    result = removal(proposals)
    assert result.judgement == '확인 필요'
    assert '새 항목' in result.reason and '대체' in result.reason
    source = kb.docs[0]
    assert to_proposals(_KnowledgeLink(source, ()), [draft('add'), draft('remove')],
                        kb, [], {}, instant()) == proposals
    assert next(p for p in proposals if p.op == 'add').judgement == '확인 필요'


@pytest.mark.parametrize('include_add,metadata', [(False, False), (True, True)])
def test_independent_confirmation_unchanged(evidence, include_add, metadata):
    kb, proposals = pair(evidence, include_add, metadata)
    assert removal(proposals).judgement == '확정'
    assert removal(carry(kb, snapshot(proposals)).proposals).judgement == '확정'


def test_carry_rejudges_legacy_confirmation_and_is_repeatable(evidence):
    kb, proposals = pair(evidence)
    legacy = [p.model_copy(update={'judgement': '확정', 'reason': None})
              if p.op == 'remove' else p for p in proposals]
    first = carry(kb, snapshot(legacy))
    result = removal(first.proposals)
    assert result.judgement == '확인 필요' and '대체' in result.reason
    assert carry(kb, first) == first
    tomorrow = carry(kb, first, day=12)
    assert removal(tomorrow.proposals).reason == result.reason
    assert reflect(result, kb, [], {}, instant(12), {}).judgement == '확인 필요'


def test_supersede_counts_overlapping_add_and_preserves_replacement_pair(evidence, caplog):
    source, template = evidence
    source = source.model_copy(update={'body': source.body + ' security training workshop'})
    kb = KnowledgeBase((source, template))
    replacement = draft('add')
    replacement = replacement.model_copy(update={
        'check': replacement.check.model_copy(update={'keywords': ['replacement']})})
    duplicate = draft('add')
    duplicate = duplicate.model_copy(update={
        'proposed': 'security training workshop',
        'check': duplicate.check.model_copy(update={'keywords': ['workshop']})})
    proposals = to_proposals(_KnowledgeLink(source, ()), [draft('remove'), replacement, duplicate],
                             kb, [], {}, instant())
    assert removal(proposals).judgement == '확인 필요'
    duplicate_id = next(p.proposal_id for p in proposals if p.proposed == duplicate.proposed)
    replacement_id = next(p.proposal_id for p in proposals if p.op == 'add'
                          and p.check.keywords == ['replacement'])
    new = template.model_copy(update={
        'version': 'v2', 'effective_from': date(2026, 2, 11),
        'item_ids': template.item_ids + ('ON-14',),
        'body': template.body + '| ON-14 | security training workshop | HR | original |\n'})
    kb = KnowledgeBase((source, template.model_copy(update={'effective_to': new.effective_from}), new))
    impacts = template_diff_impacts(kb, instant(11))
    assert [(i.change.item_id, i.change.op, i.judgement) for i in impacts] == [
        ('ON-14', 'add', '확정')]
    with caplog.at_level('INFO', logger='recon.proposals'):
        first = carry(kb, snapshot(proposals))
    assert f'proposal_id={duplicate_id} reason=duplicate_add' in caplog.text
    expected_ids = {removal(proposals).proposal_id, replacement_id}
    assert {p.proposal_id for p in first.proposals} == expected_ids
    assert removal(first.proposals).judgement == '확인 필요'
    assert carry(kb, first) == first
    tomorrow = carry(kb, first, day=12)
    assert {p.proposal_id for p in tomorrow.proposals} == expected_ids
    assert removal(tomorrow.proposals).reason == removal(first.proposals).reason


def test_rejected_add_restores_precommit_confirmation(evidence):
    kb, proposals = pair(evidence)
    add = next(p for p in proposals if p.op == 'add')
    decision = Decision(proposal_id=add.proposal_id, decision='반영하지 않음', by='Synthetic HR',
                        at=instant(), note=None, ref='synthetic:decision')
    result = carry(kb, snapshot(proposals), decisions={add.proposal_id: decision})
    assert removal(result.proposals).judgement == '확정'
    assert removal(result.proposals).reason is None
    assert next(p for p in result.proposals if p.op == 'add').reflection.status == '반영하지 않음'
    assert removal(carry(kb, result, day=12, decisions={add.proposal_id: decision}).proposals).judgement == '확정'


@pytest.mark.parametrize('peer', ['other-source', 'other-version', 'other-target'])
def test_only_same_source_version_checklist_add_counts(evidence, peer):
    kb, proposals = pair(evidence)
    add = next(p for p in proposals if p.op == 'add')
    source, target = add.source, add.target
    if peer == 'other-source':
        source = source.model_copy(update={'doc_id': 'synthetic-other'})
    elif peer == 'other-version':
        source = source.model_copy(update={'version': 'v2'})
    else:
        target = target.model_copy(update={'doc_id': 'synthetic-derived'})
    add = add.model_copy(update={'source': source, 'target': target,
                                'proposal_id': make_proposal_id(target.doc_id, source, 'new-1', 'add')})
    # The foreign add remains observable without importing any external data.
    foreign = document(source.doc_id, 'abcdefg', version=source.version,
                       effective_from=source.effective_from)
    kb = KnowledgeBase(kb.docs + ((foreign,) if peer != 'other-target' else ()))
    result = carry(kb, snapshot([removal(proposals), add]))
    assert removal(result.proposals).judgement == '확정'


def test_observed_removal_is_confirmed_despite_add(evidence):
    kb, proposals = pair(evidence)
    source, old = kb.docs
    new = old.model_copy(update={'version': 'v2', 'effective_from': date(2026, 2, 11),
                                 'item_ids': old.item_ids[1:],
                                 'body': old.body.replace('| ON-01 | abcdefg | HR | original |\n', '')})
    kb = KnowledgeBase((source, old.model_copy(update={'effective_to': new.effective_from}), new))
    result = removal(carry(kb, snapshot(proposals)).proposals)
    assert result.reflection.status == '반영됨'
    assert result.judgement == '확정' and result.reason is None


def test_modify_is_unchanged(evidence):
    kb, _ = pair(evidence)
    proposals = to_proposals(_KnowledgeLink(kb.docs[0], ()), [draft(), draft('add')],
                             kb, [], {}, instant())
    assert next(p for p in proposals if p.op == 'modify').judgement == '확정'


def test_confirmed_diff_is_independent_of_precommit_guard(evidence):
    source, template = evidence
    evidence = (source.model_copy(update={'body': 'abcdefgh'}),
                template.model_copy(update={'body': template.body.replace('abcdefg', 'abcdefgh')}))
    kb, proposals = pair(evidence)
    source, old = kb.docs
    new = old.model_copy(update={'version': 'v2', 'effective_from': date(2026, 2, 11),
                                 'item_ids': old.item_ids[1:],
                                 'body': old.body.replace('| ON-01 | abcdefgh | HR | original |\n', '')})
    kb = KnowledgeBase((source, old.model_copy(update={'effective_to': new.effective_from}), new))
    impacts = template_diff_impacts(kb, instant(11))
    diff = removal(_diff_proposals(impacts, set(), kb, [], {}, instant(11)))
    assert diff.target.doc_id == CHECKLIST_DOC_ID and diff.judgement == '확정'
    assert diff.reflection.status == '남음'
    guarded = guard_remove_replacements([diff, next(p for p in proposals if p.op == 'add')],
                                        kb, instant(11))
    assert removal(guarded) == diff


def test_future_rejection_does_not_remove_replacement_guard(evidence):
    kb, proposals = pair(evidence)
    add = next(p for p in proposals if p.op == 'add')
    decision = Decision(proposal_id=add.proposal_id, decision='반영하지 않음', by='Synthetic HR',
                        at=instant(12), note=None, ref='synthetic:future-decision')
    result = carry(kb, snapshot(proposals), decisions={add.proposal_id: decision})
    assert removal(result.proposals).judgement == '확인 필요'


@pytest.mark.parametrize('legacy_confirmed', [False, True])
def test_supersede_preserves_replacement_pair_on_unchanged_row(evidence, legacy_confirmed):
    source, template = evidence
    source = source.model_copy(update={'body': source.body + ' revised security requirement'})
    kb, proposals = pair((source, template))
    assert removal(proposals).judgement == '확인 필요'
    if legacy_confirmed:
        proposals = tuple(p.model_copy(update={'judgement': '확정', 'reason': None})
                          if p.op == 'remove' else p for p in proposals)
    new = template.model_copy(update={
        'version': 'v2', 'effective_from': date(2026, 2, 11),
        'body': template.body.replace('| ON-02 | unrelated |',
                                      '| ON-02 | revised security requirement |')})
    kb = KnowledgeBase((source, template.model_copy(update={'effective_to': new.effective_from}), new))
    impacts = template_diff_impacts(kb, instant(11))
    assert [(i.change.item_id, i.change.op, i.judgement) for i in impacts] == [
        ('ON-02', 'modify', '확정')]
    first = carry(kb, snapshot(proposals))
    assert {p.proposal_id for p in first.proposals} == {p.proposal_id for p in proposals}
    result = removal(first.proposals)
    assert result.judgement == '확인 필요' and '대체' in result.reason
    assert next(p for p in first.proposals if p.op == 'add').judgement == '확인 필요'
    assert carry(kb, first) == first
    tomorrow = carry(kb, first, day=12)
    assert {p.proposal_id for p in tomorrow.proposals} == {p.proposal_id for p in proposals}
    assert removal(tomorrow.proposals).judgement == '확인 필요'
    assert removal(tomorrow.proposals).reason == result.reason
