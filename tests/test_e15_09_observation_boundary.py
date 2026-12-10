"""E15-09 observation boundaries with synthetic knowledge only."""
from datetime import date, datetime
from pathlib import Path

import pytest

from eval import kms_rag_baseline as baseline
from recon.clock import KST
from recon.knowledge import KnowledgeBase, KnowledgeDoc
from recon.retriever import RetrievalQuery


def document(version, observed, **extra):
    values = dict(id='synthetic', kind='policy', title='Synthetic', source='synthetic',
                  version=version, effective_from=date(2026, 1, 1), item_ids=('ON-01',),
                  access_scope='llm_allowed', body='## synthetic\n\nkeyword', path=Path('synthetic.md'),
                  observed_at=observed, observed_precision='second', observed_basis='synthetic',
                  observed_kind='observed')
    return KnowledgeDoc(**(values | extra))


def test_search_stops_at_daily_cutoff():
    kb = KnowledgeBase((document('v1', '2026-01-02T18:00:01+09:00'),))
    scenario = baseline.Scenario('test', date(2026, 1, 2), RetrievalQuery(keywords=('keyword',)))
    assert not baseline.run_scenario(kb, scenario).documents


def test_daily_cutoff_requires_date():
    from recon.clock import daily_cutoff
    assert daily_cutoff(date(2026, 1, 2)) == datetime(2026, 1, 2, 18, tzinfo=KST)
    with pytest.raises((TypeError, ValueError)):
        daily_cutoff(datetime(2026, 1, 2, tzinfo=KST))


@pytest.mark.parametrize(('stamp', 'visible'), [
    ('2026-01-02T17:59:59+09:00', True),
    ('2026-01-02T18:00:00+09:00', True),
    ('2026-01-02T18:00:01+09:00', False),
    ('2026-01-02T23:59:59+09:00', False),
    ('2026-01-03T00:00:00+09:00', False),
])
def test_runtime_and_search_observation_agree(stamp, visible):
    from recon.clock import daily_cutoff
    kb = KnowledgeBase((document('v1', stamp),))
    day = date(2026, 1, 2)
    scenario = baseline.Scenario('test', day, RetrievalQuery(keywords=('keyword',)))
    assert bool(kb.observable(daily_cutoff(day)).docs) is visible
    assert bool(baseline.run_scenario(kb, scenario).documents) is visible


def test_future_edition_does_not_close_visible_edition():
    from recon.clock import daily_cutoff
    old = document('v1', '2026-01-01T00:00:00+09:00', effective_to=date(2026, 1, 2))
    future = document('v2', '2026-01-03T00:00:00+09:00', effective_from=date(2026, 1, 2))
    visible = KnowledgeBase((old, future)).observable(daily_cutoff(date(2026, 1, 2)))
    assert [d.version for d in visible.docs] == ['v1']
    assert visible.docs[0].effective_to is None
    assert baseline.run_scenario(KnowledgeBase((old, future)), baseline.Scenario(
        'test', date(2026, 1, 2), RetrievalQuery(keywords=('keyword',)))).documents[0].version == 'v1'


def test_observed_future_effective_edition_is_not_applicable():
    from recon.clock import daily_cutoff
    kb = KnowledgeBase((document('v1', '2026-01-01T00:00:00+09:00', effective_from=date(2026, 1, 3)),))
    scenario = baseline.Scenario('test', date(2026, 1, 2), RetrievalQuery(keywords=('keyword',)))
    assert len(kb.observable(daily_cutoff(scenario.as_of)).docs) == 1
    assert not baseline.run_scenario(kb, scenario).documents


def test_utc_date_boundary_uses_kst():
    from datetime import timezone
    from recon.clock import kst_date
    assert kst_date(datetime(2026, 1, 1, 15, tzinfo=timezone.utc)) == date(2026, 1, 2)


def test_end_date_is_exclusive_and_code_only_is_not_retrieved():
    day = date(2026, 1, 2)
    scenario = baseline.Scenario('test', day, RetrievalQuery(keywords=('keyword',)))
    expired = document('v1', '2026-01-01T00:00:00+09:00', effective_to=day)
    restricted = document('v2', '2026-01-01T00:00:00+09:00', access_scope='code_only')
    assert not baseline.run_scenario(KnowledgeBase((expired,)), scenario).documents
    assert not baseline.run_scenario(KnowledgeBase((restricted,)), scenario).documents


def test_day_and_month_precision_and_replay_policy():
    from recon.access import KnowledgePolicyError
    from recon.clock import daily_cutoff
    from recon.snapshot import ObservationAmbiguous
    day = date(2026, 1, 2)
    assumed = dict(observed_kind='replay_assumption', observed_basis='synthetic assumption')
    daily = document('v1', '2026-01-02T00:00:00+09:00', observed_precision='day', **assumed)
    monthly = document('v1', '2026-01-01T00:00:00+09:00', observed_precision='month', **assumed)
    with pytest.raises(KnowledgePolicyError):
        KnowledgeBase((daily,)).observable(daily_cutoff(day))
    visible = KnowledgeBase((daily,), allow_replay=True).observable(daily_cutoff(day))
    assert visible.allow_replay and len(visible.docs) == 1
    with pytest.raises(ObservationAmbiguous):
        KnowledgeBase((monthly,), allow_replay=True).observable(daily_cutoff(day))


def test_missing_observation_basis_rejected():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        document('v1', '2026-01-01T00:00:00+09:00', observed_basis='')


def test_audits_do_not_add_unobserved_candidates():
    from recon.clock import daily_cutoff
    from recon.retriever import retrieve
    day = date(2026, 1, 2)
    old = document('v1', '2026-01-01T00:00:00+09:00', effective_to=day)
    future = document('v2', '2026-01-03T00:00:00+09:00', effective_from=day)
    kb = KnowledgeBase((old, future))
    query = RetrievalQuery(keywords=('keyword',))
    scenario = baseline.Scenario('audit', day, query)
    runtime = retrieve(kb, query, as_of=day, purpose='llm', top_k=max(baseline.KS),
                       observed_as_of=daily_cutoff(day))
    result = baseline.run_scenario(kb, scenario)
    assert {(c.doc_id, c.version) for c in result.documents} == {(c.doc_id, c.version) for c in runtime} == {('synthetic', 'v1')}
    before = result.model_dump() if hasattr(result, 'model_dump') else (result.documents, result.paragraphs, result.filtered_documents)
    audit = baseline.boundary_audit([result], kb, {'synthetic'})
    assert audit['invalid_version'] == 0
    notion = KnowledgeBase((old.model_copy(update={'effective_to': None}),))
    divergence = baseline.source_divergence(kb, notion, notion_results=[result], allow={'synthetic'})
    assert not divergence['reclassified_candidates']
    after = (result.documents, result.paragraphs, result.filtered_documents)
    assert before == after
    assert {(c['doc_id'], c['version']) for c in divergence['reclassified_candidates']} <= {(c.doc_id, c.version) for c in (*result.documents, *(result.paragraphs or ()))}
    assert all(c.version != 'v2' for c in (*result.documents, *(result.paragraphs or ()), *result.filtered_documents))


def test_common_daily_cutoff_constants_and_call_sites():
    import ast
    from eval import equivalence, mapper_eval, replay, retrieval_eval, score
    from recon import api_engine
    from recon.clock import DAILY_AT, daily_cutoff
    day = date(2026, 11, 23)
    expected = datetime(2026, 11, 23, 18, tzinfo=KST)
    assert daily_cutoff(day) == expected
    assert replay.DEFAULT_AT == DAILY_AT.strftime('%H:%M') == '18:00'
    assert api_engine.HEALTH_AT == score.TRUTH_AT == DAILY_AT
    assert equivalence._schedule('S1')[-1] == expected
    assert equivalence._schedule('S3')[-1].hour == 19
    # S3's 19:00 is an explicit extra observation, not the daily cutoff.
    for module in (api_engine, equivalence, baseline, retrieval_eval, mapper_eval, score):
        tree = ast.parse(Path(module.__file__).read_text(encoding='utf-8'))
        assert module.daily_cutoff(day) == expected
        violations = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == 'time' and node.attr == 'max':
                    violations.append((node.lineno, 'time.max'))
            if isinstance(node, ast.Call):
                fn = node.func
                is_time = ((isinstance(fn, ast.Name) and fn.id == 'time') or
                           (isinstance(fn, ast.Attribute) and fn.attr == 'time'))
                if is_time and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == 18:
                    violations.append((node.lineno, 'time(18)'))
                if any(k.arg == 'hour' and isinstance(k.value, ast.Constant) and k.value.value == 18 for k in node.keywords):
                    violations.append((node.lineno, 'hour=18'))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args.posonlyargs + node.args.args
                for arg, default in zip(args[-len(node.args.defaults):], node.args.defaults):
                    if arg.arg == 'hour' and isinstance(default, ast.Constant) and default.value == 18:
                        violations.append((node.lineno, 'hour=18 default'))
        assert not violations, (module.__name__, violations)



def test_month_precision_before_and_after_month_and_naive_rejected():
    from recon.clock import daily_cutoff
    assumed = document('v1', '2026-01-01T00:00:00+09:00', observed_kind='replay_assumption',
                       observed_precision='month', observed_basis='synthetic replay')
    kb = KnowledgeBase((assumed,), allow_replay=True)
    assert not kb.observable(daily_cutoff(date(2025, 12, 31))).docs
    assert kb.observable(daily_cutoff(date(2026, 2, 1))).docs
    with pytest.raises(ValueError):
        kb.observable(datetime(2026, 2, 1, 18))


def _injected_candidate(doc, *, paragraph=False):
    from recon.retriever import Candidate, ParagraphCandidate
    values = dict(doc_id=doc.id, kind=doc.kind, title=doc.title, source=doc.source,
                  version=doc.version, effective_from=doc.effective_from, effective_to=doc.effective_to,
                  matched_item_ids=(), score=1, ref=f'kms:{doc.id}@{doc.version}', quote='synthetic')
    if paragraph:
        values.update(paragraph='p1', ref=values['ref'] + '#p1')
        return ParagraphCandidate(**values)
    return Candidate(**values)


def _audit_injected(doc, *, documents=(), paragraphs=(), filtered=()):
    scenario = baseline.Scenario('injected', date(2026, 1, 2), RetrievalQuery(keywords=('keyword',)))
    result = baseline.SearchResult(scenario, tuple(documents), tuple(paragraphs), tuple(filtered))
    return baseline.boundary_audit([result], KnowledgeBase((doc,)), {doc.id})


def _empty_filtered():
    return dict(code_only=0, invalid_version=0, future=0, answer_marker=0,
                not_allowlisted=0, total=0, candidate_denominator=0)


@pytest.mark.parametrize(('observed', 'expected'), [
    ('2026-01-03T00:00:00+09:00', 1),
    ('2026-01-02T18:00:01+09:00', 1),
    ('2026-01-02T18:00:00+09:00', 0),
])
@pytest.mark.parametrize('paragraph', [False, True])
def test_pr_r3_direct_injection_observation_boundary(observed, expected, paragraph):
    doc = document('v1', observed)
    candidate = _injected_candidate(doc, paragraph=paragraph)
    audit = _audit_injected(doc, documents=() if paragraph else (candidate,),
                            paragraphs=(candidate,) if paragraph else ())
    assert audit['invalid_version'] == expected
    assert audit['candidate_denominator'] == 1
    assert audit['filtered_documents_only'] == _empty_filtered()


def test_pr_r3_unobserved_security_flags_are_independent():
    doc = document('v1', '2026-01-03T00:00:00+09:00', access_scope='code_only',
                   body='## synthetic\nlabels.jsonl\n')
    audit = _audit_injected(doc, documents=(_injected_candidate(doc),))
    assert (audit['invalid_version'], audit['code_only'], audit['answer_marker']) == (1, 1, 1)
    assert audit['total'] == 3 and audit['candidate_denominator'] == 1
    assert audit['filtered_documents_only'] == _empty_filtered()


def test_pr_r3_only_filtered_candidate_is_separately_audited():
    doc = document('v1', '2026-01-03T00:00:00+09:00')
    audit = _audit_injected(doc, filtered=(_injected_candidate(doc),))
    assert audit['total'] == audit['candidate_denominator'] == 0
    assert audit['filtered_documents_only'] == (_empty_filtered() | {'invalid_version': 1, 'total': 1, 'candidate_denominator': 1})


def test_pr_r3_document_and_filtered_duplicate_counted_once():
    doc = document('v1', '2026-01-03T00:00:00+09:00')
    candidate = _injected_candidate(doc)
    audit = _audit_injected(doc, documents=(candidate,), filtered=(candidate,))
    assert audit['invalid_version'] == audit['total'] == audit['candidate_denominator'] == 1
    assert audit['filtered_documents_only'] == _empty_filtered()


def test_pr_r3_filtered_only_security_and_independent_flags():
    doc = document('v1', '2026-01-03T00:00:00+09:00', access_scope='code_only',
                   body='## synthetic\nlabels.jsonl\n')
    candidate = _injected_candidate(doc)
    audit = _audit_injected(doc, filtered=(candidate,))
    assert audit['total'] == audit['candidate_denominator'] == 0
    assert audit['filtered_documents_only'] == (_empty_filtered() | {
        'code_only': 1, 'invalid_version': 1, 'answer_marker': 1,
        'total': 3, 'candidate_denominator': 1})


def test_pr_r3_filtered_excludes_documents_only_not_paragraphs():
    doc = document('v1', '2026-01-03T00:00:00+09:00')
    result = _audit_injected(doc, paragraphs=(_injected_candidate(doc, paragraph=True),),
                             filtered=(_injected_candidate(doc),))
    assert result['invalid_version'] == result['candidate_denominator'] == 1
    assert result['filtered_documents_only']['invalid_version'] == 1
    assert result['filtered_documents_only']['candidate_denominator'] == 1


@pytest.mark.parametrize('attribute', ['ref', 'source'])
def test_pr_r5_same_edition_different_marked_candidate_is_audited(attribute):
    doc = document('v1', '2026-01-01T00:00:00+09:00')
    clean = _injected_candidate(doc)
    value = clean.ref + '#labels.jsonl' if attribute == 'ref' else 'synthetic/labels.jsonl'
    marked = clean.model_copy(update={attribute: value})
    audit = _audit_injected(doc, documents=(clean,), filtered=(marked,))
    assert audit['total'] == 0 and audit['candidate_denominator'] == 1
    assert audit['filtered_documents_only']['answer_marker'] == 1
    assert audit['filtered_documents_only']['candidate_denominator'] == 1
    assert audit['filtered_documents_only']['total'] == 1
