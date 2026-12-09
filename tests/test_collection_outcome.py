"""E10-02 collection failures must never look like successful empty evidence."""
from datetime import datetime

import pytest

from recon.snapshot import CollectionFailed, CollectionReport, SourceOutcome

AS_OF = datetime.fromisoformat('2026-11-18T18:00:00+09:00')


def outcome(status='ok', source='gmail:received', **changes):
    return SourceOutcome(source=source, status=status, observed_at=AS_OF,
                         count=0, **changes)


def test_zero_and_policy_exclusion_are_distinct_successes():
    report = CollectionReport(AS_OF, (outcome(), outcome('excluded', 'chat:dm')))
    report.require_complete({'gmail:received'})
    assert report.failures() == ()
    assert report.outcomes[0].status != report.outcomes[1].status


@pytest.mark.parametrize('status', ['access_denied', 'collection_failed'])
def test_failures_are_distinct_and_redacted(status):
    with pytest.raises(CollectionFailed) as caught:
        CollectionReport(AS_OF, (outcome(status),)).require_complete({'gmail:received'})
    assert caught.value.code == status
    assert str(caught.value) == status


def test_missing_report_is_not_successful_zero():
    with pytest.raises(CollectionFailed, match='collection_failed'):
        CollectionReport(AS_OF, ()).require_complete({'gmail:received'})


def test_future_result_cannot_prove_collection():
    future = SourceOutcome('gmail:received', 'ok', datetime.fromisoformat('2026-11-19T18:00:00+09:00'), 0)
    with pytest.raises(CollectionFailed):
        CollectionReport(AS_OF, (future,)).require_complete({'gmail:received'})


def test_pipeline_missing_report_stops_even_without_cases():
    from recon.pipeline import run
    class MissingReport:
        def cases(self, as_of):
            return []
    with pytest.raises(CollectionFailed):
        run(MissingReport(), {'items': [], 'roles': {}, 'version': 1, 'template': 'v1'}, AS_OF)


def test_api_freshness_missing_report_stops_even_without_cases(tmp_path, monkeypatch):
    from recon.api_engine import ApiEngine, ApiError
    from recon.access import default_access_policy
    from recon.notion_live import Observation
    class MissingReport:
        def cases(self, as_of):
            return []
    engine = ApiEngine(root=tmp_path)
    monkeypatch.setattr(engine, '_policy', default_access_policy)
    monkeypatch.setattr(engine, '_observations', lambda: (Observation(tmp_path, AS_OF, ()),))
    monkeypatch.setattr(engine, '_inputs', lambda *args, **kwargs: (MissingReport(), {}))
    monkeypatch.setattr(engine, '_decisions', lambda *args: {})
    monkeypatch.setattr(engine, 'clients', lambda *args, **kwargs: (None, None))
    with pytest.raises(ApiError) as caught:
        engine.freshness()
    assert (caught.value.status_code, caught.value.detail) == (503, 'collection_failed')
    assert not any(engine._live.values())


def test_api_distinguishes_collection_failures(tmp_path, monkeypatch):
    from recon.api_engine import ApiError, ApiEngine
    from recon.access import default_access_policy
    engine = ApiEngine(root=tmp_path)
    monkeypatch.setattr(engine, '_policy', default_access_policy)
    def fail(*args):
        raise CollectionFailed('access_denied')
    monkeypatch.setattr(engine, '_group_status', fail)
    with pytest.raises(ApiError) as caught:
        engine.status()
    assert caught.value.status_code == 503
    assert caught.value.detail == 'access_denied'


@pytest.mark.parametrize('error,code', [(PermissionError('PRIVATE'), 'access_denied'), (OSError('PRIVATE'), 'collection_failed')])
def test_collector_read_failures_are_sanitized(error, code):
    from recon.collectors import PolicyCollector
    from recon.access import default_access_policy
    class Broken:
        def cases(self, as_of):
            raise error
    with pytest.raises(CollectionFailed) as caught:
        PolicyCollector(Broken(), default_access_policy()).cases(AS_OF)
    assert str(caught.value) == code


def test_replay_failure_does_not_publish_partial_results(tmp_path):
    from eval.replay import replay
    from eval import baseline
    from recon.output import status_path
    destination = tmp_path / 'run'
    destination.mkdir()
    sentinel = destination / 'keep.txt'
    sentinel.write_text('keep', encoding='utf-8', newline='\n')
    class Missing:
        def cases(self, as_of):
            return []
    with pytest.raises(CollectionFailed):
        replay(Missing(), {}, AS_OF.date(), AS_OF.date(), runner=baseline.run,
               runner_name='baseline', run_dir=destination)
    assert sentinel.read_text(encoding='utf-8') == 'keep'
    assert not status_path(AS_OF.date(), destination).exists()
    assert not list(tmp_path.glob('.*.partial'))


@pytest.mark.parametrize('code', ['access_denied', 'collection_failed'])
def test_api_collection_failure_is_not_cached_and_can_recover(tmp_path, monkeypatch, code):
    from recon.api_engine import ApiEngine, ApiError
    from recon.access import default_access_policy
    engine = ApiEngine(root=tmp_path)
    policy = default_access_policy()
    attempts = []
    def compute(*args):
        attempts.append(1)
        raise CollectionFailed(code)
    monkeypatch.setattr(engine, '_policy', lambda: policy)
    monkeypatch.setattr(engine, '_compute', compute)
    for _ in range(2):
        with pytest.raises(ApiError) as caught:
            engine.status()
        assert (caught.value.status_code, caught.value.detail) == (503, code)
        assert engine._members == {} and engine._status == {}
    assert len(attempts) == 2


def test_live_collection_denial_stops_before_reading_cases(roots):
    from recon import notion_live as live
    from recon.access import default_access_policy
    from test_notion_live import snapshot
    snapshots, runs = roots
    snapshot(snapshots, 'first')
    class Denied:
        def report(self, as_of):
            return CollectionReport(as_of, tuple(
                SourceOutcome(f'{channel}:{kind}', 'access_denied', as_of)
                for channel, kind in sorted(default_access_policy().allowed)))
        def cases(self, as_of):
            pytest.fail('collection must stop before reading cases')
    with pytest.raises(live.LiveRunError) as caught:
        live.run_live(snapshots, runs, Denied(), {}, None, {}, rules_version='synthetic')
    assert caught.value.code == 'access_denied'
    assert not runs.exists()


from test_notion_live import roots
