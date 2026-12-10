"""PR58 human review boundaries, using synthetic data only."""
from datetime import date
from pathlib import Path

import pytest
from types import SimpleNamespace

from recon import pipeline
from recon.access import default_access_policy
from recon.context import CandidateItem
from recon.knowledge import KnowledgeBase, KnowledgeError
from recon.mapper import MappingOutcome
from recon.models import MappingResult
from recon.retriever import RetrievalQuery, retrieve
from test_snapshot_time import document, instant
from test_pipeline import make_case, make_event


def test_h1_event_boundary_and_memo_fingerprint(monkeypatch):
    event = make_event(channel='chat', kind='space_post', actor='가온', text='가온 합성',
                       ts=instant('2026-11-18T12:00:00+09:00'))
    old = document(observed_at=instant('2026-11-17T12:00:00+09:00'), body='Synthetic old')
    later = document(id='later', observed_at=instant('2026-11-19T12:00:00+09:00'), body='Synthetic later')
    kb = KnowledgeBase((old, later))
    selected = []
    def select(*args, kb, **kwargs):
        selected.append(tuple((d.id, d.version) for d in kb.docs))
        return pipeline.RuleCandidates((CandidateItem(item_id='ON-01', name=' '.join(d.body for d in kb.docs), owner='HR'),), {'ON-01': frozenset({'done'})})
    monkeypatch.setattr(pipeline, 'candidates_for', select)
    inputs = []
    class Mapper:
        general_affairs = ()
        def __init__(self): self.kb = kb
        def map(self, event, **kwargs):
            quotes = retrieve(self.kb, RetrievalQuery(doc_ids=('synthetic', 'later')),
                              as_of=kwargs['as_of'], observed_as_of=kwargs['observed_as_of'])
            inputs.append((kwargs['candidates'], quotes, kwargs['as_of'], kwargs['observed_as_of']))
            return MappingOutcome(status='accepted', event_ref=event.ref, model='synthetic', attempts=0,
                result=MappingResult(case='가온', item_id='ON-01', signal='done', confidence=0.9,
                                     quote='합성', reason='Synthetic'))
    mapper, memo, policy = Mapper(), {}, default_access_policy()
    def run(at, cache, knowledge=kb):
        return pipeline._mapped_evidence(mapper, make_case(), {}, [event], knowledge.observable(at), cache, policy)
    first = run(instant(), memo)
    continuous = run(instant('2026-11-20T18:00:00+09:00'), memo)
    standalone = run(instant('2026-11-20T18:00:00+09:00'), {})
    assert first == continuous == standalone
    assert first['ON-01'][0].grade == 'B'
    assert inputs[0] == inputs[1]
    assert len(inputs) == 2
    assert all(value == (('synthetic', 'v1'),) for value in selected)
    assert inputs[0][2:] == (event.ts.date(), event.ts)
    changed = old.model_copy(update={'version': 'v2'})
    mapper.kb = KnowledgeBase((changed,))
    run(instant(), memo, KnowledgeBase((changed,)))
    assert len(inputs) == 3  # Same event, different observed/applicable edition: no reuse.


@pytest.mark.parametrize('status', ['missing', 'access_denied', 'collection_failed'])
def test_h2_direct_freshness_requires_complete_collection(status):
    from recon.proposals import build_freshness
    from recon.snapshot import CollectionFailed, CollectionReport, SourceOutcome
    class Collector:
        def cases(self, at): return []
        if status != 'missing':
            def report(self, at):
                return CollectionReport(at, (SourceOutcome('gmail:received', status, at),))
    with pytest.raises(CollectionFailed, match='collection_failed' if status == 'missing' else status):
        build_freshness(Collector(), {}, KnowledgeBase(()), instant(), prev=None,
                        drafter=None, runner='pipeline', rules_version='synthetic')


def test_h2_policy_exclusion_and_double_wrap_are_normal():
    from recon.collectors import PolicyCollector
    from recon.proposals import build_freshness
    from test_pipeline import SyntheticCollector
    policy = default_access_policy()
    collector = SyntheticCollector(cases=[])
    args = dict(prev=None, drafter=None, runner='pipeline', rules_version='synthetic')
    direct = build_freshness(collector, {}, KnowledgeBase(()), instant(), **args)
    wrapped = build_freshness(PolicyCollector(collector, policy), {}, KnowledgeBase(()), instant(), **args)
    assert direct == wrapped


@pytest.mark.parametrize('at,visible', [('2026-08-27T14:59:59+00:00', False),
                                       ('2026-08-27T15:00:00+00:00', True)])
def test_h3_record_version_observation_kst_boundary(tmp_path, at, visible):
    from recon.api_engine import ApiEngine
    engine = ApiEngine(root=tmp_path)
    doc = document(id='ga-procedure', effective_from=date(2026, 8, 1),
                   observed_at=instant('2026-08-28T00:00:00+09:00'))
    engine._record_version('pipeline', 'status', SimpleNamespace(as_of=instant(at), rules_version='synthetic'),
                           KnowledgeBase((doc,)))
    assert ('ga-procedure' in engine._versions['pipeline']['status']['knowledge_version']) is visible


def test_h3_health_uses_default_to_18kst(tmp_path, monkeypatch):
    from recon.api_engine import ApiEngine, DEFAULT_TO
    engine = ApiEngine(root=tmp_path)
    at = instant(f'{DEFAULT_TO}T18:00:00+09:00')
    docs = (document(id='visible', effective_from=date(2026,1,1), observed_at=at),
            document(id='later', effective_from=date(2026,1,1), observed_at=at.replace(hour=19)))
    monkeypatch.setattr(engine, '_metadata_input_signature', lambda: 'synthetic')
    monkeypatch.setattr(engine, '_knowledge', lambda: KnowledgeBase(docs))
    standard, _ = engine._health_metadata()
    assert standard['knowledge_version'] == 'visible v1'


def test_h4_synthetic_eval_declares_replay_and_optin(tmp_path):
    from eval.retrieval_eval import synthetic_fixture, synthetic_paragraph_fixture, run_queries
    from recon.knowledge import KnowledgePolicyError
    for kb in (synthetic_fixture(tmp_path/'docs')[0], synthetic_paragraph_fixture(tmp_path)[0]):
        assert kb.allow_replay
        assert all(d.observed_kind == 'replay_assumption' and d.observed_basis and d.observed_precision for d in kb.docs)
        with pytest.raises(KnowledgePolicyError) as caught:
            KnowledgeBase(kb.docs).observable(instant())
        assert caught.value.code == 'replay_assumption_not_allowed'
    kb, queries, _ = synthetic_fixture(tmp_path/'queries')
    assert run_queries(kb, queries)


@pytest.mark.parametrize('error_type', [ValueError, KnowledgeError])
def test_h5_existing_invalid_knowledge_never_skipped(tmp_path, monkeypatch, error_type):
    from eval import replay
    def fail(*args, **kwargs): raise error_type('SYNTHETIC_PRIVATE_PATH')
    monkeypatch.setattr(replay, 'load_knowledge', fail)
    with pytest.raises(ValueError): replay._load_freshness_knowledge(tmp_path)
    assert replay._load_freshness_knowledge(tmp_path/'absent') is None


@pytest.mark.parametrize('period', [[], ['--from','2026-11-18','--to','2026-11-18']])
def test_h5_baseline_cli_invalid_metadata_is_code_only(tmp_path, monkeypatch, capsys, period):
    from eval import replay
    root = tmp_path
    mock = root/'data/mock'
    mock.mkdir(parents=True)
    (mock/'cases.json').write_text('[]', encoding='utf-8', newline='\n')
    for name in ('events.jsonl','distractors.jsonl','checklist.jsonl'):
        (mock/name).write_text('', encoding='utf-8', newline='\n')
    knowledge = root/'bad-knowledge'
    knowledge.mkdir()
    (knowledge/'doc.md').write_text('---\nid: synthetic\n---\nSYNTHETIC_PRIVATE_BODY', encoding='utf-8', newline='\n')
    monkeypatch.setattr(replay, 'ROOT', root)
    monkeypatch.setattr(replay, 'RULES_PATH', Path(__file__).resolve().parents[1]/'rules/evidence_rules.yaml')
    code = replay.main(['--runner','baseline','--knowledge',str(knowledge),'--out',str(root/'out/result'),
                        '--decisions',str(mock/'decisions.jsonl')] + period)
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ''
    assert captured.err == 'knowledge_unavailable\n'
    assert not (root/'out/result').exists()


def test_h5_existing_file_is_not_missing_directory(tmp_path):
    from eval import replay
    from recon.knowledge import KnowledgeError
    path = tmp_path/'not-directory'
    path.write_text('Synthetic', encoding='utf-8', newline='\n')
    with pytest.raises(KnowledgeError): replay._load_freshness_knowledge(path)


def test_h4_trace_input_assumption_and_snapshot_capture_are_distinct(tmp_path, monkeypatch):
    from eval import equivalence, equivalence_trace
    from recon import notion_normalize
    from recon.knowledge import load_knowledge
    root = tmp_path/'checkout'
    root.mkdir()
    monkeypatch.setattr(equivalence, 'ROOT', root)
    monkeypatch.setattr(notion_normalize, 'OUT_ROOT', root/'out')
    _, snapshots = equivalence_trace.synthetic_inputs(root/'out/synthetic')
    kb = load_knowledge(root/'out/synthetic/knowledge', allow_replay=True)
    assert all(d.observed_kind == 'replay_assumption' for d in kb.docs)
    captured = load_knowledge(next(snapshots.iterdir()))
    assert all(d.observed_kind == 'observed' and d.observed_basis == 'manifest' for d in captured.docs)


def test_h3_live_health_uses_latest_snapshot_cutoff(tmp_path, monkeypatch):
    from recon import api_engine
    engine = api_engine.ApiEngine(root=tmp_path)
    at = instant(f'{api_engine.DEFAULT_TO}T18:00:00+09:00')
    kb = KnowledgeBase((document(id='later', effective_from=date(2026,1,1), observed_at=at.replace(hour=19)),))
    monkeypatch.setattr(engine, '_metadata_input_signature', lambda: 'synthetic')
    monkeypatch.setattr(engine, '_observations', lambda: (SimpleNamespace(observed_at=at.replace(hour=19)),))
    monkeypatch.setattr(api_engine, 'fold', lambda observations: kb)
    _, live = engine._health_metadata()
    assert live['knowledge_version'] == api_engine.NOTION_PREFIX + 'later v1'


def test_h4_synthetic_probe_explicit_optin_with_observed_corpus():
    from eval.retrieval_eval import probe_paragraph_blocks
    kb = KnowledgeBase((document(observed_at=instant('2026-11-01T12:00:00+09:00')),))
    leaks, blocked = probe_paragraph_blocks(kb, date(2026,11,18))
    assert leaks.total == 0
    assert blocked['dm'] == 1
    assert kb.allow_replay is False


def test_h3_empty_live_health_keeps_version_unavailable(tmp_path, monkeypatch):
    from recon import api_engine
    engine = api_engine.ApiEngine(root=tmp_path)
    monkeypatch.setattr(engine, '_metadata_input_signature', lambda: 'synthetic')
    monkeypatch.setattr(engine, '_observations', lambda: ())
    _, live = engine._health_metadata()
    assert live['knowledge_version'] is None
