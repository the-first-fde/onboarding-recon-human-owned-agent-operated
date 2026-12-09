"""PR58 H6-H9 regressions with synthetic inputs only."""
from datetime import date, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from recon import pipeline
from recon.access import default_access_policy
from recon.collectors import PolicyCollector
from recon.context import CandidateItem
from recon.knowledge import KnowledgeBase, KnowledgeError
from recon.mapper import MappingOutcome
from recon.snapshot import CollectionFailed, ObservationAmbiguous
from test_pipeline import SyntheticCollector, make_case, make_event, make_rules
from test_snapshot_time import document, instant


def mapping_setup(monkeypatch, kb):
    event = make_event(channel='chat', kind='space_post', actor='가온', text='가온 합성',
                       ts=instant('2026-11-18T12:00:00+09:00'))
    def select(*args, kb, **kwargs):
        return pipeline.RuleCandidates((CandidateItem(item_id='ON-01',
            name=' '.join(doc.body for doc in kb.docs), owner='HR'),), {})
    monkeypatch.setattr(pipeline, 'candidates_for', select)
    class Mapper:
        general_affairs = ()
        def __init__(self): self.kb, self.calls = kb, []
        def map(self, event, **kwargs):
            self.calls.append(kwargs)
            return MappingOutcome(status='rejected', event_ref=event.ref, model='synthetic', attempts=0)
    mapper = Mapper()
    def run(cache, candidates_kb=kb):
        return pipeline._mapped_evidence(mapper, make_case(), {}, [event], candidates_kb, cache,
                                         default_access_policy())
    return mapper, run, event


@pytest.mark.parametrize('field,value', [('body','Synthetic changed body'), ('title','Synthetic changed title'),
    ('item_ids',('ON-01',)), ('path',Path('synthetic/labels.jsonl')), ('access_scope','code_only'),
    ('observed_at',instant('2026-11-16T12:00:00+09:00'))])
def test_h6_same_edition_changed_mapper_content_invalidates_memo(monkeypatch, field, value):
    doc = document(observed_at=instant('2026-11-17T12:00:00+09:00'))
    mapper, run, _ = mapping_setup(monkeypatch, KnowledgeBase((doc,)))
    memo = {}
    run(memo)
    run(memo)
    assert len(mapper.calls) == 1
    mapper.kb = KnowledgeBase((doc.model_copy(update={field:value}),))
    run(memo)
    assert len(mapper.calls) == 2
    assert len(memo) == 2
    assert all('Synthetic changed' not in str(key) for key in memo)


def test_h6_candidate_knowledge_content_also_invalidates_memo(monkeypatch):
    doc = document(observed_at=instant('2026-11-17T12:00:00+09:00'))
    mapper, run, _ = mapping_setup(monkeypatch, KnowledgeBase((doc,)))
    memo = {}
    run(memo)
    run(memo, KnowledgeBase((doc.model_copy(update={'body':'Synthetic candidate changed'}),)))
    assert len(mapper.calls) == 2


def test_h6_replay_wrapper_exposes_actual_mapper_knowledge():
    from eval.replay import _make_mapper
    kb = KnowledgeBase(())
    mapper = _make_mapper('fake', kb, 0, rules=make_rules())
    assert mapper.kb is kb


def test_h7_mapping_within_assumed_observation_month_is_ambiguous(monkeypatch):
    doc = document(effective_from=date(2026,7,1), observed_at=instant('2026-07-01T00:00:00+09:00'),
                   observed_precision='month', observed_kind='replay_assumption')
    kb = KnowledgeBase((doc,), allow_replay=True)
    mapper, _, event = mapping_setup(monkeypatch, kb)
    event = event.model_copy(update={'ts':instant('2026-07-20T12:00:00+09:00')})
    memo = {}
    with pytest.raises(ObservationAmbiguous, match='observation_ambiguous'):
        pipeline._mapped_evidence(mapper, make_case(confirmed_on=date(2026,7,1)), {}, [event], kb.observable(instant('2026-08-01T18:00:00+09:00')),
                                  memo, default_access_policy())
    assert memo == {} and mapper.calls == []


class CountingCollector(SyntheticCollector):
    def __init__(self):
        super().__init__(cases=[])
        self.reports = []
    def report(self, at):
        self.reports.append(at)
        return super().report(at)


def test_h8_report_cache_is_per_instance_and_timestamp():
    raw = CountingCollector()
    collector = PolicyCollector(raw, default_access_policy())
    first = collector.report(instant())
    assert collector.report(instant().astimezone(timezone.utc)) is first
    assert len(raw.reports) == 1
    collector.report(instant()+timedelta(seconds=1))
    PolicyCollector(raw, default_access_policy()).report(instant())
    assert len(raw.reports) == 3


@pytest.mark.parametrize('code', ['access_denied','collection_failed'])
def test_h8_failed_report_is_not_recollected_at_same_timestamp(code):
    raw = CountingCollector()
    def report(at):
        raw.reports.append(at)
        raise CollectionFailed(code)
    raw.report = report
    collector = PolicyCollector(raw, default_access_policy())
    for _ in range(2):
        with pytest.raises(CollectionFailed, match=code): collector.report(instant())
    assert len(raw.reports) == 1


def test_h8_freshness_reuses_policy_collector_instance(monkeypatch):
    from recon import proposals
    raw = CountingCollector()
    collector = PolicyCollector(raw, default_access_policy())
    observed = []
    original = proposals.require_collection
    def require(current, *args):
        observed.append(current)
        return original(current, *args)
    monkeypatch.setattr(proposals, 'require_collection', require)
    proposals.build_freshness(collector, {}, KnowledgeBase(()), instant(), prev=None, drafter=None,
                              runner='pipeline', rules_version='synthetic')
    assert observed == [collector]


def test_h8_replay_collects_report_once_each_day(tmp_path):
    from eval import replay
    raw = CountingCollector()
    replay.replay(raw, make_rules(), date(2026,11,18), date(2026,11,19), runner=pipeline.run,
                  runner_name='pipeline', run_dir=tmp_path/'run', kb=KnowledgeBase(()),
                  decisions_path=tmp_path/'absent-decisions.jsonl')
    assert raw.reports == [instant(), instant('2026-11-19T18:00:00+09:00')]


def test_h9_broken_knowledge_link_is_not_missing(tmp_path):
    from eval import replay
    path = tmp_path/'absent'
    # Model a broken link without creating symlinks (Windows requires extra privileges).
    with patch.object(Path, 'is_symlink', lambda current: current == path):
        with pytest.raises(KnowledgeError, match='knowledge_unavailable'):
            replay._load_freshness_knowledge(path)
    assert replay._load_freshness_knowledge(path) is None


def test_h9_unused_mapping_cutoff_is_removed():
    import inspect
    assert 'observed_as_of' not in inspect.signature(pipeline._mapped_evidence).parameters


def test_h9_health_cutoff_has_named_constant():
    from datetime import time
    from recon import api_engine
    assert api_engine.HEALTH_AT == time(18)
