"""E8-30-08: observed revisions supersede only undecided checklist drafts."""
import logging
import unicodedata

import pytest

from test_template_diff import (
    CHECKLIST_DOC_ID, EmptyCollector, NEW, OLD, SOURCE,
    StubDrafter, check, doc, instant, knowledge,
)
from recon.drafter import DraftItem
from recon.freshness import template_diff_impacts
from recon.knowledge import KnowledgeBase
from recon.output import Decision, FreshnessFile, KnowledgeRef, make_proposal_id
from recon.proposals import build_freshness, to_proposals, _KnowledgeLink


def candidate(kb, op='modify', item='ON-10', keywords=(), source_id='synthetic-policy', day=10):
    source = kb.get(source_id)[0]
    values = (dict(method='new_item', keywords=list(keywords)) if op == 'add' else
              dict(method='item_presence', item_id=item, expect_present=False) if op == 'remove' else
              dict(method='field_contains', item_id=item, fields={'비고': 'unobserved request'}))
    draft = DraftItem(item_id=None if op == 'add' else item, section='Alpha', op=op,
                      proposed=None if op == 'remove' else 'unobserved request',
                      check=check(**values), quote=None)
    return to_proposals(_KnowledgeLink(source, (f'kms:{source.id}@{source.version}',)),
                        [draft], kb, [], {}, instant(day))[0]


def run(kb, proposals, day=11, drafter=None, decisions=None, previous_day=10):
    previous = FreshnessFile(
        schema_version='1.0', as_of=instant(previous_day), runner='pipeline', rules_version='synthetic',
        knowledge_version='synthetic', signals=[], proposals=list(proposals),
        summary=FreshnessFile.summarize([], list(proposals)))
    return build_freshness(EmptyCollector(), {}, kb, instant(day), prev=previous,
                           drafter=drafter, runner='pipeline', rules_version='synthetic',
                           decisions=decisions)


def ids(result):
    return {p.proposal_id for p in result.proposals} if result else set()


@pytest.mark.parametrize('op', ['modify', 'remove'])
def test_unchanged_row_removed_with_safe_info_log(op, caplog):
    kb = knowledge()
    proposal = candidate(kb, op)
    with caplog.at_level(logging.INFO, logger='recon.proposals'):
        result = run(kb, [proposal])
    assert proposal.proposal_id not in ids(result)
    records = [r for r in caplog.records if 'draft_superseded' in r.message]
    assert [(r.levelno, r.message) for r in records] == [
        (logging.INFO, f'draft_superseded proposal_id={proposal.proposal_id} reason=row_unchanged')]
    assert 'unobserved request' not in caplog.text


def test_changed_row_kept_even_without_source_attribution():
    kb = knowledge()
    new = kb.docs[1].model_copy(update={'body': NEW.replace('| ON-10 | 무관항목 | 유지 |',
                                                         '| ON-10 | unrelated edit | 유지 |')})
    kb = KnowledgeBase((kb.docs[0], new, kb.docs[2]))
    assert all(i.change.item_id != 'ON-10' for i in template_diff_impacts(kb, instant()))
    proposal = candidate(kb)
    assert proposal.proposal_id in ids(run(kb, [proposal]))


@pytest.mark.parametrize(('keywords', 'removed'), [
    (('workshop',), True), (('absent', 'training'), True), (('unmatched',), False),
])
def test_add_overlap_and_retro_removed(keywords, removed, caplog):
    from recon.output import RetroTarget
    # Source applies on v2's first day, so E1 legitimately targets v2.
    kb = knowledge(doc('synthetic-policy', 'p1', 11, SOURCE))
    proposal = candidate(kb, 'add', keywords=keywords, day=11)
    assert proposal.target.version == 'v2'
    proposal = proposal.model_copy(update={'retro': [RetroTarget(
        case_id='synthetic-case', name='Synthetic', item_id=None, due=None,
        status='확인 필요', reason='synthetic', evidence_refs=['synthetic:case'])]})
    with caplog.at_level(logging.INFO, logger='recon.proposals'):
        result = run(kb, [proposal], day=12, previous_day=11)
    assert (proposal.proposal_id not in ids(result)) == removed
    if removed:
        assert result is None
        assert f'proposal_id={proposal.proposal_id} reason=duplicate_add' in caplog.text
    else:
        assert result.proposals[0].proposal_id == proposal.proposal_id


def test_add_overlap_normalizes_nfc():
    kb = knowledge()
    new = kb.docs[1].model_copy(update={'body': NEW.replace('security training workshop',
        unicodedata.normalize('NFD', '보안교육 워크숍 security training workshop'))})
    source = kb.docs[2].model_copy(update={'body': SOURCE + ' 보안교육 워크숍'})
    kb = KnowledgeBase((kb.docs[0], new, source))
    proposal = candidate(kb, 'add', keywords=('보안교육',), day=11)
    assert proposal.proposal_id not in ids(run(kb, [proposal]))


@pytest.mark.parametrize('exception', ['confirmed', 'other-source', 'other-version', 'derived',
                                       'rule-page', 'declined', 'decision', 'new-decision'])
def test_excluded_proposals_preserved(exception):
    kb = knowledge(doc('synthetic-policy', 'p1', 5, SOURCE),
                   doc('unrelated-policy', 'p1', 6, 'unrelated source'))
    proposal = candidate(kb)
    decisions = None
    if exception == 'confirmed':
        # Metadata provides deterministic confirmation independently of template diff.
        source = kb.get('synthetic-policy')[0].model_copy(update={'item_ids': ('ON-10',)})
        kb = KnowledgeBase(tuple(source if d.id == source.id else d for d in kb.docs))
        proposal = candidate(kb)
        assert proposal.judgement == '확정'
    elif exception == 'other-source':
        proposal = candidate(kb, source_id='unrelated-policy')
    elif exception == 'other-version':
        proposal = proposal.model_copy(update={'source': KnowledgeRef.model_validate(
            proposal.source.model_dump() | {'version': 'p0'})})
    elif exception in {'derived', 'rule-page'}:
        proposal = proposal.model_copy(update={'target': proposal.target.model_copy(
            update={'doc_id': 'synthetic-' + exception})})
    else:
        decision = Decision(proposal_id=proposal.proposal_id, decision='반영하지 않음',
                            by='Synthetic owner', at=instant(10), note=None, ref='synthetic:decision')
        if exception == 'new-decision':
            decisions = {proposal.proposal_id: decision}
        else:
            proposal = proposal.model_copy(update={'reflection': proposal.reflection.model_copy(
                update={'status': '반영하지 않음'} if exception == 'declined' else {'decision': decision})})
    proposal = proposal.model_copy(update={
        "proposal_id": make_proposal_id(proposal.target.doc_id, proposal.source, "ON-10", proposal.op)
    })
    assert proposal.proposal_id in ids(run(kb, [proposal], decisions=decisions))


@pytest.mark.parametrize('mode', ['future', 'ambiguous', 'unrelated', 'no-pair'])
def test_no_confirmed_source_diff_preserves(mode):
    kb = knowledge()
    if mode == 'ambiguous':
        kb = KnowledgeBase(kb.docs + (doc('second-policy', 'p1', 5, SOURCE),))
    elif mode == 'unrelated':
        kb = knowledge(doc('synthetic-policy', 'p1', 5, 'unrelated'))
    elif mode == 'no-pair':
        kb = KnowledgeBase((kb.docs[0], kb.docs[2]))
    proposal = candidate(kb)
    assert proposal.proposal_id in ids(run(kb, [proposal], day=10 if mode == 'future' else 11))


def test_all_pairs_since_source_and_same_day_repeat():
    kb = knowledge()
    middle = kb.docs[1].model_copy(update={'effective_to': instant(15).date(),
        'body': NEW.replace('| ON-10 | 무관항목 | 유지 |', '| ON-10 | temporary | 유지 |')})
    last = doc(CHECKLIST_DOC_ID, 'v3', 15, NEW, middle.item_ids)
    kb = KnowledgeBase((kb.docs[0], middle, last, kb.docs[2]))
    changed, unchanged = candidate(kb), candidate(kb, item='ON-11')
    first = run(kb, [changed, unchanged], day=15)
    assert ids(first) == {changed.proposal_id}
    second = build_freshness(EmptyCollector(), {}, kb, instant(15), prev=first,
        drafter=None, runner='pipeline', rules_version='synthetic')
    assert second == first


def test_changes_before_source_do_not_prevent_cleanup():
    kb = knowledge()
    older = doc(CHECKLIST_DOC_ID, 'v0', 1, OLD.replace(
        '| ON-10 | 무관항목 | 유지 |', '| ON-10 | earlier | 유지 |'), kb.docs[0].item_ids, end=3)
    baseline = kb.docs[0].model_copy(update={'effective_from': instant(3).date()})
    kb = KnowledgeBase((older, baseline, *kb.docs[1:]))
    assert not ids(run(kb, [candidate(kb)]))


def test_fresh_drafts_cleaned_and_dependent_outputs_invariant(monkeypatch):
    import recon.proposals as module
    kb = knowledge()
    draft = DraftItem(item_id='ON-10', section='Alpha', op='modify', proposed='unobserved request',
                      check=check('field_contains', 'ON-10', fields={'비고': 'unobserved request'}), quote=None)
    registry = (module.DerivedDoc(doc_id='synthetic-derived', title='Synthetic', owner='HR',
                                 items=['ON-01'], source='synthetic:registry'),)
    monkeypatch.setattr(module, 'load_derived_docs', lambda: registry)
    # Include a co-cited rule page so both dependent generators produce real outputs.
    source = kb.docs[2].model_copy(update={'title': 'Source Policy'})
    rule = doc('synthetic-rule', 'r1', 1, 'unchanged rule', kind='rule', title='Rule Page')
    old = kb.docs[0].model_copy(update={'body': OLD.replace('| ID | 항목 | 비고 |',
        '| ID | 항목 | 비고 | 안내 문서 |').replace('| ON-01 | Setup | deprecated legacy restriction |',
        '| ON-01 | Setup | deprecated legacy restriction | Source Policy · Rule Page |')})
    new = kb.docs[1].model_copy(update={'body': NEW.replace('| ID | 항목 | 비고 |',
        '| ID | 항목 | 비고 | 안내 문서 |').replace('| ON-01 | Setup | revised security requirement |',
        '| ON-01 | Setup | revised security requirement | Source Policy · Rule Page |')})
    kb = KnowledgeBase((old, new, source, rule))
    def build(drafts):
        return build_freshness(EmptyCollector(), {}, kb, instant(11), prev=None,
            last_run=instant(4).date(), drafter=StubDrafter(drafts),
            runner='pipeline', rules_version='synthetic')
    with_draft, baseline = build([draft]), build([])
    assert with_draft == baseline
    dependents = [p for p in baseline.proposals if p.target.doc_id != CHECKLIST_DOC_ID]
    assert {p.target.doc_id for p in dependents} == {'synthetic-derived', 'synthetic-rule'}
    FreshnessFile.model_validate_json(with_draft.model_dump_json())


def test_add_without_keywords_is_preserved():
    kb = knowledge()
    proposal = candidate(kb, 'add', keywords=('unmatched',), day=11)
    proposal = proposal.model_copy(update={'check': check('text', text='unobserved request')})
    assert proposal.proposal_id in ids(run(kb, [proposal]))


def test_already_confirmed_add_keeps_identity():
    kb = knowledge()
    proposal = candidate(kb, 'add', keywords=('training',))
    result = run(kb, [proposal])
    carried, = result.proposals
    assert carried.proposal_id == proposal.proposal_id
    assert carried.judgement == '확정' and carried.reflection.new_item_id == 'ON-03'


def test_future_row_edit_does_not_count_as_observed_change():
    kb = knowledge()
    middle = kb.docs[1].model_copy(update={'effective_to': instant(15).date()})
    future = doc(CHECKLIST_DOC_ID, 'v3', 15, NEW.replace(
        '| ON-10 | 무관항목 | 유지 |', '| ON-10 | later edit | 유지 |'), middle.item_ids)
    kb = KnowledgeBase((kb.docs[0], middle, future, kb.docs[2]))
    proposal = candidate(kb)
    assert proposal.proposal_id not in ids(run(kb, [proposal], day=11))
    assert proposal.proposal_id in ids(run(kb, [proposal], day=15))


def test_add_in_other_source_or_ambiguous_diff_does_not_supersede():
    kb = knowledge()
    other = doc('other-policy', 'p1', 6, 'security training workshop')
    kb = KnowledgeBase(kb.docs + (other,))
    impacts = template_diff_impacts(kb, instant())
    assert any(i.judgement == '확정' and i.source.id == 'synthetic-policy' for i in impacts)
    assert next(i for i in impacts if i.change.op == 'add').judgement == '확인 필요'
    proposal = candidate(kb, 'add', keywords=('workshop',), day=11)
    assert proposal.proposal_id in ids(run(kb, [proposal]))


def test_fresh_duplicate_add_removed_despite_diff_proposal_self_claim(monkeypatch):
    from test_proposals import SyntheticCollector
    import recon.proposals as module
    kb = knowledge(doc('synthetic-policy', 'p1', 11, SOURCE))
    draft = DraftItem(item_id=None, section='Alpha', op='add', proposed='security', quote=None,
                      check=check('new_item', keywords=['security']))
    monkeypatch.setattr(module, 'load_derived_docs', lambda: ())
    result = build_freshness(SyntheticCollector(), {}, kb, instant(11), prev=None,
        drafter=StubDrafter([draft]), runner='pipeline', rules_version='synthetic')
    adds = [p for p in result.proposals if p.op == 'add']
    assert len(adds) == 1
    assert not any(p.proposal_id.endswith('/new-1/add') for p in result.proposals)
    confirmed, = adds
    assert confirmed.proposal_id.endswith('/new-1003/add')
    assert confirmed.judgement == '확정' and confirmed.reflection.new_item_id == 'ON-03'
    assert result.summary == FreshnessFile.summarize(result.signals, result.proposals)


def review_add(kb, number, keywords):
    proposal = candidate(kb, 'add', keywords=keywords, day=11)
    return proposal.model_copy(update={'proposal_id': make_proposal_id(
        CHECKLIST_DOC_ID, proposal.source, f'new-{number}', 'add')})


def review_clean(kb, proposals):
    from recon.proposals import _supersede_drafts
    return _supersede_drafts({p.proposal_id: p for p in proposals}, kb, instant(),
                             template_diff_impacts(kb, instant()), set())


def test_review_one_added_item_preserves_two_overlapping_drafts():
    kb = knowledge()
    weaker = review_add(kb, 1, ('training',))
    stronger = review_add(kb, 2, ('security', 'training'))
    assert set(review_clean(kb, [weaker, stronger])) == {weaker.proposal_id, stronger.proposal_id}


def test_review_count_rule_is_independent_of_proposal_order():
    kb = knowledge()
    first, second = review_add(kb, 1, ('training',)), review_add(kb, 2, ('training',))
    assert set(review_clean(kb, [second, first])) == {first.proposal_id, second.proposal_id}
    assert review_clean(kb, [first, second]) == review_clean(kb, [second, first])


def test_review_claimed_item_cannot_supersede_another_draft():
    kb = knowledge()
    claimed = review_add(kb, 1, ('training',))
    claimed = claimed.model_copy(update={'judgement': '확정', 'reason': None,
        'reflection': claimed.reflection.model_copy(update={'new_item_id': 'ON-03'})})
    pending = review_add(kb, 2, ('training',))
    assert set(review_clean(kb, [pending, claimed])) == {pending.proposal_id, claimed.proposal_id}


def test_review_two_added_items_remove_one_draft_once(caplog):
    kb = knowledge()
    new = kb.docs[1].model_copy(update={'body': NEW + '| ON-04 | equipment training session | new |\n',
                                      'item_ids': kb.docs[1].item_ids + ('ON-04',)})
    source = kb.docs[2].model_copy(update={'body': SOURCE + ' equipment training session'})
    kb = KnowledgeBase((kb.docs[0], new, source))
    assert sum(i.change.op == 'add' and i.judgement == '확정'
               for i in template_diff_impacts(kb, instant())) == 2
    pending = review_add(kb, 1, ('training',))
    with caplog.at_level(logging.INFO, logger='recon.proposals'):
        assert not review_clean(kb, [pending])
    assert sum('reason=duplicate_add' in r.message for r in caplog.records) == 1


def test_review_row_comparison_ignores_nfc_and_whitespace_only_changes():
    kb = knowledge()
    new = kb.docs[1].model_copy(update={'body': NEW.replace('| ON-10 | 무관항목 | 유지 |',
        unicodedata.normalize('NFD', '| ON-10 |  무관항목\t | 유지 |'))})
    kb = KnowledgeBase((kb.docs[0], new, kb.docs[2]))
    proposal = candidate(kb)
    assert proposal.proposal_id not in review_clean(kb, [proposal])


def test_review_explicit_sort_for_unordered_template_versions(monkeypatch):
    kb = knowledge()
    middle = kb.docs[1].model_copy(update={'effective_to': instant(15).date()})
    last = doc(CHECKLIST_DOC_ID, 'v3', 15, NEW.replace(
        '| ON-10 | 무관항목 | 유지 |', '| ON-10 | later edit | 유지 |'), middle.item_ids)
    kb = KnowledgeBase((kb.docs[0], middle, last, kb.docs[2]))
    from recon.proposals import _draft_changed_rows
    original_get = KnowledgeBase.get
    monkeypatch.setattr(KnowledgeBase, 'get', lambda self, id_: tuple(reversed(original_get(self, id_))))
    changes = _draft_changed_rows(kb, instant(15))
    assert [day for day, _ in changes] == [instant(11).date(), instant(15).date()]
    assert 'ON-10' not in changes[0][1] and 'ON-10' in changes[1][1]


def test_review_version_lookup_failure_debug_is_safe(monkeypatch, caplog):
    from recon.knowledge import KnowledgeError
    from recon.proposals import _supersede_drafts
    kb = knowledge()
    proposal = candidate(kb)
    impacts = template_diff_impacts(kb, instant())
    def unavailable(*args):
        raise KnowledgeError('PRIVATE ERROR BODY')
    monkeypatch.setattr(KnowledgeBase, 'version', unavailable)
    with caplog.at_level(logging.DEBUG, logger='recon.proposals'):
        assert proposal.proposal_id in _supersede_drafts(
            {proposal.proposal_id: proposal}, kb, instant(), impacts, set())
    records = [r for r in caplog.records if r.name == 'recon.proposals']
    assert records and all(r.levelno == logging.DEBUG for r in records)
    assert 'PRIVATE ERROR BODY' not in caplog.text


def test_review_one_to_one_cleanup_is_stable_on_same_day_carry():
    kb = knowledge()
    weaker = review_add(kb, 1, ('training',))
    stronger = review_add(kb, 2, ('security', 'training'))
    first = run(kb, [weaker, stronger])
    assert ids(first) == {weaker.proposal_id, stronger.proposal_id}
    second = build_freshness(EmptyCollector(), {}, kb, instant(), prev=first,
        drafter=None, runner='pipeline', rules_version='synthetic')
    assert second == first


def review_two_additions():
    kb = knowledge()
    new = kb.docs[1].model_copy(update={'body': NEW + '| ON-04 | equipment training session | new |\n',
                                      'item_ids': kb.docs[1].item_ids + ('ON-04',)})
    source = kb.docs[2].model_copy(update={'body': SOURCE + ' equipment training session'})
    return KnowledgeBase((kb.docs[0], new, source))


def test_review_equal_counts_remove_all_overlapping_only():
    kb = review_two_additions()
    first = review_add(kb, 1, ('training',))
    second = review_add(kb, 2, ('security',))
    unmatched = review_add(kb, 3, ('unmatched',))
    kept = review_clean(kb, [first, second, unmatched])
    assert set(kept) == {unmatched.proposal_id}
    assert review_clean(kb, list(kept.values())) == kept


def test_review_claims_reduce_available_count_before_comparison():
    kb = review_two_additions()
    claimed = review_add(kb, 1, ('session',))
    claimed = claimed.model_copy(update={'judgement': '확정', 'reason': None,
        'reflection': claimed.reflection.model_copy(update={'new_item_id': 'ON-04'})})
    first, second = review_add(kb, 2, ('training',)), review_add(kb, 3, ('security',))
    proposals = [claimed, first, second]
    assert set(review_clean(kb, proposals)) == {p.proposal_id for p in proposals}


def test_review_count_cleanup_with_diff_output_is_idempotent(monkeypatch):
    import recon.proposals as module
    kb = knowledge(doc('synthetic-policy', 'p1', 11, SOURCE))
    draft = DraftItem(item_id=None, section='Alpha', op='add', proposed='security', quote=None,
                      check=check('new_item', keywords=['security']))
    monkeypatch.setattr(module, 'load_derived_docs', lambda: ())
    first = build_freshness(EmptyCollector(), {}, kb, instant(), prev=None,
        drafter=StubDrafter([draft]), runner='pipeline', rules_version='synthetic')
    assert not any(p.proposal_id.endswith('/new-1/add') for p in first.proposals)
    assert any(p.proposal_id.endswith('/new-1003/add') for p in first.proposals)
    second = build_freshness(EmptyCollector(), {}, kb, instant(), prev=first,
        drafter=StubDrafter(), runner='pipeline', rules_version='synthetic')
    assert second == first


def test_review_available_count_is_not_pooled_across_sources():
    from recon.proposals import _counted_draft_adds
    kb = knowledge(doc('synthetic-policy', 'p1', 5, SOURCE),
                   doc('other-policy', 'p1', 5, SOURCE))
    first, second = review_add(kb, 1, ('training',)), review_add(kb, 2, ('training',))
    other = candidate(kb, 'add', keywords=('training',), source_id='other-policy', day=11)
    proposals = {p.proposal_id: p for p in [first, second, other]}
    confirmed = {('synthetic-policy', 'p1'): {'ON-03': 'training'},
                 ('other-policy', 'p1'): {'ON-04': 'training'}}
    assert _counted_draft_adds(proposals, confirmed, proposals) == {other.proposal_id}
