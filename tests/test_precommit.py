"""E8-30-06: synthetic evidence confirms only supported precommit edits."""

from collection_helpers import SuccessfulCollection
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from recon import freshness
from recon.drafter import DraftItem
from recon.judge import KST
from recon.knowledge import CHECKLIST_DOC_ID, KnowledgeBase, KnowledgeDoc
from recon.output import FreshnessFile, ReflectionCheck, SCHEMA_VERSION
from recon.proposals import _KnowledgeLink, build_freshness, to_proposals
from recon.reflection import reflect


def instant(day=10):
    return datetime(2026, 2, day, 18, tzinfo=KST)


def document(doc_id, body, kind='policy', **updates):
    values = dict(observed_at="2000-01-01T00:00:00+09:00", id=doc_id, kind=kind, title='Synthetic', source='synthetic:source',
                  version='v1', effective_from=date(2026, 2, 1), effective_to=None,
                  item_ids=(), access_scope='llm_allowed', body=body, path=Path('synthetic.md'), observed_basis='manifest', observed_precision='second', observed_kind='observed')
    return KnowledgeDoc(**(values | updates))


@pytest.fixture
def evidence():
    body = '| ID | 항목 | 담당 | 비고 |\n| --- | --- | --- | --- |\n'
    body += '| ON-01 | abcdefg | HR | original |\n'
    body += ''.join(f'| ON-{i:02} | unrelated | HR | original |\n' for i in range(2, 14))
    template = document(CHECKLIST_DOC_ID, body, 'template',
                        item_ids=tuple(f'ON-{i:02}' for i in range(1, 14)))
    source = document('synthetic-policy', 'abcdefg', effective_from=date(2026, 2, 2))
    return source, template


@pytest.mark.parametrize('text, expected', [('abcdef', False), ('abcdefg', True)])
@pytest.mark.parametrize('op', ['modify', 'remove'])
def test_relevance_boundary(evidence, text, expected, op):
    source, template = evidence
    source = source.model_copy(update={'body': text})
    assert freshness.template_source_relevance('', template.body.splitlines()[2], text, template) == len(text) - 2
    assert freshness.precommit_confirmed(op, 'ON-01', 'abc', source, template) is expected
    assert freshness.PRECOMMIT_MIN_HITS == 5


@pytest.mark.parametrize('op,item,quote,body', [
    ('add', 'ON-01', 'abc', 'abcdefg'),
    ('modify', 'ON-01', None, 'abcdefg'),
    ('modify', 'ON-01', '', 'abcdefg'),
    ('modify', 'ON-01', '   ', 'abcdefg'),
    ('modify', 'ON-01', 'absent', 'abcdefg'),
    ('modify', None, 'abc', 'abcdefg'),
    ('remove', 'ON-99', 'abc', 'abcdefg'),
    ('modify', 'ON-01', 'original', 'unrelated HR original'),
])
def test_unsupported_evidence_stays_pending(evidence, op, item, quote, body):
    source, template = evidence
    assert not freshness.precommit_confirmed(op, item, quote, source.model_copy(update={'body': body}), template)


def draft(op='modify', quote='abc'):
    item = None if op == 'add' else 'ON-01'
    check = ReflectionCheck(method='new_item' if op == 'add' else 'item_presence' if op == 'remove' else 'field_contains',
                            item_id=item, expect_present=False if op == 'remove' else None,
                            keywords=['new', 'training'] if op == 'add' else [],
                            fields={'항목': 'changed'} if op == 'modify' else {}, version=None, text=None)
    return DraftItem(op=op, item_id=item, section='Synthetic' if op == 'add' else None, proposed=None if op == 'remove' else 'changed',
                     check=check, quote=quote)


@pytest.mark.parametrize('op', ['modify', 'remove', 'add'])
@pytest.mark.parametrize('quote', ['abc', None, 'absent'])
def test_proposal_confirmation_and_daily_carry(evidence, op, quote):
    source, template = evidence
    kb = KnowledgeBase((source, template))
    proposal, = to_proposals(_KnowledgeLink(source, ()), [draft(op, quote)], kb, [], {}, instant())
    confirmed = op != 'add' and quote == 'abc'
    assert proposal.judgement == ('확정' if confirmed else '확인 필요')
    assert proposal.reason == (None if confirmed else '대상 항목 메타데이터 없음 — 후보')
    previous = FreshnessFile(schema_version=SCHEMA_VERSION, as_of=instant(), runner='pipeline',
                             rules_version='synthetic', knowledge_version='synthetic', signals=[],
                             proposals=[proposal], summary=FreshnessFile.summarize([], [proposal]))

    class Collector(SuccessfulCollection):
        def cases(self, as_of):
            return []

    carried = build_freshness(Collector(), {}, kb, instant(11), prev=previous, drafter=None,
                              runner='pipeline', rules_version='synthetic').proposals[0]
    assert (carried.judgement, carried.reason) == (proposal.judgement, proposal.reason)
    assert carried.reflection.status == ('확인 필요' if op == 'add' else '남음')
    assert carried == reflect(carried, kb, [], {}, instant(11), {})


def test_conflict_takes_priority(evidence, monkeypatch):
    from recon import proposals, reflection

    source, template = evidence
    kb = KnowledgeBase((source, template))
    original = freshness.judge_impacts

    def conflicting(candidates, kb, as_of):
        candidate = candidates[0]
        peer = source.model_copy(update={'id': 'synthetic-peer'})
        return original([candidate, freshness.ImpactCandidate(
            peer.id, peer.version, candidate.target_doc_id, candidate.item_id,
            candidate.section, candidate.op, 'candidate', ())],
            KnowledgeBase(kb.docs + (peer,)), as_of)

    monkeypatch.setattr(proposals, 'judge_impacts', conflicting)
    monkeypatch.setattr(reflection, 'judge_impacts', conflicting)
    proposal, = to_proposals(_KnowledgeLink(source, ()), [draft()], kb, [], {}, instant())
    assert proposal.judgement == '확인 필요' and proposal.reason.startswith('같은 kind 충돌')
    confirmed = proposal.model_copy(update={'judgement': '확정', 'reason': None})
    rebuilt = reflect(confirmed, kb, [], {}, instant(11), {})
    assert rebuilt.judgement == '확인 필요' and rebuilt.reason.startswith('같은 kind 충돌')


def test_rebuild_uses_proposal_template_version(evidence):
    source, template = evidence
    kb = KnowledgeBase((source, template))
    proposal, = to_proposals(_KnowledgeLink(source, ()), [draft()], kb, [], {}, instant())
    proposal = proposal.model_copy(update={'judgement': '확정', 'reason': None})
    old = template.model_copy(update={'effective_to': date(2026, 2, 11)})
    new = template.model_copy(update={'version': 'v2', 'effective_from': date(2026, 2, 11),
                                     'body': template.body + '| ON-14 | abcdefg | HR | original |\n'})
    result = reflect(proposal, KnowledgeBase((source, old, new)), [], {}, instant(11), {})
    assert result.judgement == '확정' and result.reason is None


@pytest.mark.parametrize('peer_text, peer_hits, expected', [
    ('klmnopqr', 6, False),  # 대상은 2위
    ('klmnopq', 5, False),   # 공동 1위
    ('klmnop', 4, False),    # 단독 1위, 차이 1
    ('klmno', 3, True),      # 단독 1위, 차이 2
    ('klmn', 2, True),       # 단독 1위, 차이 3
])
@pytest.mark.parametrize('op', ['modify', 'remove'])
def test_unique_top_rank_and_margin(evidence, peer_text, peer_hits, expected, op):
    source, template = evidence
    source = source.model_copy(update={'body': 'abcdefg klmnopqr'})
    template = template.model_copy(update={
        'body': template.body.replace('| ON-02 | unrelated |', f'| ON-02 | {peer_text} |')})
    rows = template.body.splitlines()
    assert freshness.template_source_relevance('', rows[2], source.body, template) == 5
    assert freshness.template_source_relevance('', rows[3], source.body, template) == peer_hits
    assert freshness.precommit_confirmed(op, 'ON-01', 'abc', source, template) is expected
    kb = KnowledgeBase((source, template))
    proposal, = to_proposals(_KnowledgeLink(source, ()), [draft(op)], kb, [], {}, instant())
    assert proposal.judgement == ('확정' if expected else '확인 필요')
    previously_confirmed = proposal.model_copy(update={'judgement': '확정', 'reason': None})
    rebuilt = reflect(previously_confirmed, kb, [], {}, instant(11), {})
    assert rebuilt.judgement == proposal.judgement
    assert rebuilt.reason == proposal.reason
    assert rebuilt.reflection.status == '남음'


def test_rebuild_precommit_uses_kst_day(evidence):
    from recon.reflection import _rebuild

    source, template = evidence
    source = source.model_copy(update={'effective_from': date(2026, 2, 11)})
    template = template.model_copy(update={'effective_from': date(2026, 2, 10)})
    kb = KnowledgeBase((source, template))
    proposal, = to_proposals(_KnowledgeLink(source, ()), [draft()], kb, [], {}, instant(11))
    proposal = proposal.model_copy(update={'judgement': '확정', 'reason': None})
    utc = datetime(2026, 2, 10, 16, tzinfo=timezone.utc)
    result = _rebuild(proposal, proposal.reflection, kb, [], {}, utc)
    assert result.judgement == '확정' and result.reason is None
