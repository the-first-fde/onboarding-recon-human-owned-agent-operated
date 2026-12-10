from types import SimpleNamespace

import pytest

from recon import knowledge
from recon.access import FailClosedError


@pytest.mark.parametrize('code', ['replay_assumption_not_allowed', 'observed_knowledge_cannot_be_promoted', 'observation_precision_invalid'])
def test_policy_codes_and_message(code):
    error = knowledge.KnowledgePolicyError(code, 'private marker')
    assert isinstance(error, FailClosedError)
    assert not isinstance(error, knowledge.KnowledgeError)
    assert error.code == code
    assert error.message == 'private marker'
    assert str(error) == code


def test_unknown_code_is_sanitized():
    assert knowledge.KnowledgePolicyError('private marker').code == 'knowledge_policy_refused'


@pytest.mark.parametrize(('kind', 'precision', 'code'), [
    ('observed', 'day', 'observation_precision_invalid'),
    ('replay_assumption', 'day', 'replay_assumption_not_allowed'),
])
def test_validate_observation_rejects(kind, precision, code):
    with pytest.raises(knowledge.KnowledgePolicyError) as caught:
        knowledge.validate_observation(SimpleNamespace(observed_kind=kind, observed_precision=precision), allow_replay=False)
    assert caught.value.code == code


def test_optional_loader_propagates_policy(tmp_path, monkeypatch):
    from eval import replay
    def deny(*args, **kwargs):
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', 'private marker')
    monkeypatch.setattr(replay, 'load_knowledge', deny)
    with pytest.raises(knowledge.KnowledgePolicyError) as caught:
        replay._load_freshness_knowledge(tmp_path)
    assert caught.value.code == 'observation_precision_invalid'


@pytest.mark.parametrize('message', ['first synthetic secret', '/private/synthetic token'])
def test_replay_initial_policy_stops_without_output(cli_inputs, monkeypatch, capsys, message):
    module, root, _, _ = cli_inputs
    def deny(*args, **kwargs):
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', message)
    monkeypatch.setattr(module, 'load_knowledge', deny)
    assert module.main(['--from', '2026-09-01', '--to', '2026-09-01']) == 1
    captured = capsys.readouterr()
    assert captured.err == 'observation_precision_invalid\n'
    assert message not in captured.out
    assert not (root / 'out').exists()


def test_replay_freshness_policy_preserves_previous_output(tmp_path, monkeypatch, caplog):
    from datetime import date
    from eval import replay
    from recon.access import default_access_policy
    from test_snapshot_time import document
    target = tmp_path / 'run'
    target.mkdir()
    marker = target / 'run.json'
    marker.write_text('previous', encoding='utf-8', newline='\n')
    # A knowledge base substitute passes replay_view; inject the failure in the
    # freshness call after the daily status has already been staged.
    kb = knowledge.KnowledgeBase((document(),))
    def deny(self, as_of):
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', 'secret')
    monkeypatch.setattr(knowledge.KnowledgeBase, 'observable', deny)
    from test_replay import FakeCollector, RULES
    from eval.baseline import run as fake_runner
    with pytest.raises(knowledge.KnowledgePolicyError) as caught:
        replay.replay(FakeCollector(), RULES, date(2026, 9, 1), date(2026, 9, 1),
                      runner=fake_runner, runner_name='baseline', run_dir=target, kb=kb,
                      policy=default_access_policy())
    assert caught.value.code == 'observation_precision_invalid'
    assert marker.read_text(encoding='utf-8') == 'previous'
    assert sorted(p.name for p in target.iterdir()) == ['run.json']
    assert 'freshness_failed' not in marker.read_text(encoding='utf-8')
    assert 'freshness_build_failed' not in caplog.text


# Reuse the synthetic CLI fixture; it never calls a real model.
from test_replay import cli_inputs


@pytest.mark.parametrize('message', ['synthetic secret A', '/synthetic/secret B'])
@pytest.mark.parametrize('step', ['source', 'client'])
def test_equivalence_policy_exit_and_no_report(tmp_path, monkeypatch, capsys, step, message):
    from eval import equivalence
    def deny(*args, **kwargs):
        raise knowledge.KnowledgePolicyError('replay_assumption_not_allowed', message)
    monkeypatch.setattr(equivalence, 'input_path', deny)
    assert equivalence.main(['--step', step, '--out', str(tmp_path / 'report')]) == 2
    captured = capsys.readouterr()
    assert captured.err == 'replay_assumption_not_allowed\n'
    assert message not in captured.out
    assert not (tmp_path / 'report').exists()


@pytest.mark.parametrize('message', ['synthetic secret A', '/synthetic/secret B'])
def test_kms_policy_exit_preserves_report(tmp_path, monkeypatch, capsys, message):
    from eval import kms_rag_baseline
    destination = tmp_path / 'report'
    destination.mkdir()
    marker = destination / 'report.json'
    marker.write_text('previous', encoding='utf-8', newline='\n')
    def deny(*args, **kwargs):
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', message)
    monkeypatch.setattr(kms_rag_baseline, '_select_input', deny)
    assert kms_rag_baseline.main(['--side', 'syn', '--knowledge', str(tmp_path), '--labels', str(tmp_path), '--out', str(destination), '--data-root', str(tmp_path)]) == 2
    captured = capsys.readouterr()
    assert captured.err == 'observation_precision_invalid\n'
    assert message not in captured.out
    assert marker.read_text(encoding='utf-8') == 'previous'


def test_general_knowledge_error_remains_separate(tmp_path, monkeypatch):
    from eval import replay
    def deny(*args, **kwargs):
        raise knowledge.KnowledgeError('synthetic path')
    monkeypatch.setattr(replay, 'load_knowledge', deny)
    with pytest.raises(knowledge.KnowledgeError, match='^knowledge_unavailable$'):
        replay._load_freshness_knowledge(tmp_path)


def test_api_failure_logs_code_only(capsys):
    from recon.api_engine import log_failure
    log_failure(knowledge.KnowledgePolicyError('observation_precision_invalid', 'synthetic secret'), 'pipeline', 'status')
    assert capsys.readouterr().err == 'api_failure code=observation_precision_invalid runner=pipeline stage=status\n'


def test_freshness_auxiliary_loader_cli_refusal(cli_inputs, monkeypatch, capsys):
    module, root, _, _ = cli_inputs
    def deny(*args, **kwargs):
        raise knowledge.KnowledgePolicyError('replay_assumption_not_allowed', 'synthetic secret')
    monkeypatch.setattr(module, '_load_freshness_knowledge', deny)
    assert module.main(['--runner', 'baseline', '--from', '2026-09-01', '--to', '2026-09-01']) == 1
    assert capsys.readouterr().err == 'replay_assumption_not_allowed\n'
    assert not (root / 'out').exists()


def test_snapshot_collection_keeps_original_failure_conversion(monkeypatch):
    from recon.snapshot import require_collection
    from recon.access import default_access_policy
    from test_snapshot_time import instant
    class Collector:
        def report(self, as_of):
            raise knowledge.KnowledgePolicyError('observation_precision_invalid', 'synthetic secret')
    from recon.snapshot import CollectionFailed
    with pytest.raises(CollectionFailed):
        require_collection(Collector(), instant(), default_access_policy())


@pytest.mark.parametrize('message', ['synthetic secret A', '/synthetic/secret B'])
def test_synth_cli_reports_policy_code(tmp_path, monkeypatch, capsys, message):
    from scripts import run_synth_replay as module
    monkeypatch.setattr(module, '_folders', lambda *args: [])
    monkeypatch.setattr(module, '_inside', lambda path, *roots: path)
    monkeypatch.setattr(module, '_protect_outputs', lambda *args: None)
    monkeypatch.setattr(module, 'validate_output', lambda path: None)
    monkeypatch.setattr(module, 'safe_path', lambda path, root: path)
    monkeypatch.setattr(module, '_read_runs', lambda path: {})
    def deny(*args, **kwargs):
        raise knowledge.KnowledgePolicyError('replay_assumption_not_allowed', message)
    monkeypatch.setattr(module, 'load_knowledge', deny)
    output = tmp_path / 'results' / 'runs'
    with pytest.raises(SystemExit) as caught:
        module.main(['--data-root', str(tmp_path / 'd'), '--knowledge', str(tmp_path / 'k'),
                     '--mock-root', str(tmp_path / 'm'), '--out', str(output)])
    assert caught.value.code == 2
    captured = capsys.readouterr()
    assert captured.err == 'replay_assumption_not_allowed\n'
    assert message not in captured.out
    assert not output.parent.exists()


@pytest.mark.parametrize('message', ['synthetic secret A', '/synthetic/secret B'])
def test_build_knowledge_cli_reports_policy_code(tmp_path, monkeypatch, capsys, message):
    from scripts import build_knowledge
    monkeypatch.setattr(build_knowledge, 'checked_output', lambda path: path)
    def deny(*args):
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', message)
    monkeypatch.setattr(build_knowledge, 'build_all', deny)
    out = tmp_path / 'knowledge'
    assert build_knowledge.main(['--out', str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.err == 'observation_precision_invalid\n'
    assert message not in captured.out
    assert not out.exists()


def test_model_guard_keeps_original_failure_conversion(monkeypatch):
    from recon import access
    def deny(*args):
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', 'synthetic secret')
    monkeypatch.setattr(access, 'check_model_input', deny)
    with pytest.raises(access.ModelGateError):
        access.enforce_model_input('synthetic', 'synthetic')


def test_snapshot_policy_after_commit_cleans_destination(tmp_path, monkeypatch):
    import yaml
    from recon import notion_normalize
    from test_snapshot_time import document, instant
    doc = document()
    metadata = doc.model_dump(mode='json', exclude={'body', 'path'})
    text = '---\n' + yaml.safe_dump(metadata) + '---\nSynthetic\n'
    target = tmp_path / 'snapshot'
    monkeypatch.setattr(notion_normalize, 'checked_path', lambda path: path)
    original = notion_normalize.load_knowledge
    def load(path):
        if path == target:
            raise knowledge.KnowledgePolicyError('observation_precision_invalid', 'secret')
        return original(path)
    monkeypatch.setattr(notion_normalize, 'load_knowledge', load)
    with pytest.raises(knowledge.KnowledgePolicyError):
        notion_normalize.write_snapshot({doc.id: text}, target, instant())
    assert not target.exists()
    assert not list(tmp_path.iterdir())


def test_health_metadata_logs_policy_code(tmp_path, monkeypatch, capsys):
    from recon.api_engine import ApiEngine
    engine = ApiEngine(root=tmp_path)
    monkeypatch.setattr(engine, '_metadata_input_signature', lambda: ('synthetic',))
    def deny():
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', 'secret')
    monkeypatch.setattr(engine, '_knowledge', deny)
    engine._health_metadata()
    captured = capsys.readouterr()
    assert 'code=observation_precision_invalid' in captured.err
    assert 'secret' not in captured.err


@pytest.mark.parametrize('message', ['synthetic secret A', '/synthetic/secret B'])
def test_mapper_eval_cli_policy(tmp_path, monkeypatch, capsys, message):
    from eval import mapper_eval
    monkeypatch.setattr(mapper_eval, '_inside', lambda path, root: path)
    def deny(**kwargs):
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', message)
    monkeypatch.setattr(mapper_eval, 'load_inputs', deny)
    out = tmp_path / 'results'
    assert mapper_eval.main(['--out', str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.err == 'observation_precision_invalid\n'
    assert message not in captured.out
    assert not out.exists()


@pytest.mark.parametrize('message', ['synthetic secret A', '/synthetic/secret B'])
def test_notion_freshness_cli_policy(cli_inputs, tmp_path, monkeypatch, capsys, message):
    from scripts import run_notion_freshness
    _, root, _, _ = cli_inputs
    def deny(*args, **kwargs):
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', message)
    monkeypatch.setattr(run_notion_freshness, 'run_live', deny)
    out = tmp_path / 'live-results'
    assert run_notion_freshness.main(['--mock', str(root / 'data' / 'mock'), '--runs', str(out), '--drafter', 'none']) == 1
    captured = capsys.readouterr()
    assert captured.err == 'observation_precision_invalid\n'
    assert message not in captured.out
    assert not out.exists()


def test_replay_cli_refuses_observed_promotion(cli_inputs, capsys):
    module, root, _, _ = cli_inputs
    assert module.main(['--from', '2026-09-01', '--to', '2026-09-01', '--allow-replay-assumptions']) == 1
    assert capsys.readouterr().err == 'observed_knowledge_cannot_be_promoted\n'
    assert not (root / 'out').exists()


@pytest.mark.parametrize('message', ['synthetic secret A', '/synthetic/secret B'])
@pytest.mark.parametrize('tool', ['retrieval', 'link', 'security', 'trace'])
def test_other_eval_cli_policy(tool, message, tmp_path, monkeypatch, capsys):
    from eval import retrieval_eval, kms_link_probe, kms_security_page, equivalence_trace
    def deny(*args, **kwargs):
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', message)
    out = tmp_path / 'result'
    if tool == 'retrieval':
        monkeypatch.setattr(retrieval_eval, 'run_local', deny)
        result = retrieval_eval.main(['--mode', 'local'])
        expected = 1
    elif tool == 'link':
        monkeypatch.setattr(kms_link_probe, 'link_output_path', deny)
        result = kms_link_probe.main(['--allowlist', str(tmp_path / 'a'), '--labels', str(tmp_path / 'l'), '--out', str(out), '--as-of', '2026-11-18'])
        expected = 2
    elif tool == 'security':
        monkeypatch.setattr(kms_security_page, '_output', lambda path: path)
        monkeypatch.setattr(kms_security_page, 'build_fixture', deny)
        result = kms_security_page.main(['--mode', 'synthetic', '--out', str(out)])
        expected = 2
    else:
        monkeypatch.setattr(equivalence_trace, 'output_path', lambda path: path)
        monkeypatch.setattr(equivalence_trace, 'compare_trace', deny)
        result = equivalence_trace.main(SimpleNamespace(live=False, out=out))
        expected = 2
    assert result == expected
    captured = capsys.readouterr()
    assert captured.err == 'observation_precision_invalid\n'
    assert message not in captured.out
    assert not (out / 'report.json').exists()
    assert not (out / 'report.md').exists()


@pytest.mark.parametrize('message', ['synthetic secret A', '/synthetic/secret B'])
def test_fetch_notion_cli_policy(tmp_path, monkeypatch, capsys, message):
    from scripts import fetch_notion
    monkeypatch.setattr(fetch_notion, 'load_allowlist', lambda path: SimpleNamespace(entries=[]))
    async def fake_fetch(allow):
        return {}
    monkeypatch.setattr(fetch_notion, 'fetch_pages', fake_fetch)
    def deny(*args, **kwargs):
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', message)
    monkeypatch.setattr(fetch_notion, 'write_snapshot', deny)
    out = tmp_path / 'snapshot'
    assert fetch_notion.main(['--allowlist', str(tmp_path / 'allow'), '--out', str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.err == 'observation_precision_invalid\n'
    assert message not in captured.out
    assert not out.exists()


def test_notion_observation_loader_propagates_policy(tmp_path, monkeypatch):
    import json
    from recon import notion_live
    folder = tmp_path / 'capture'
    folder.mkdir()
    (folder / 'manifest.json').write_text(json.dumps({'documents': {'synthetic': {'observed_at': '2026-11-18T09:00:00+09:00'}}}), encoding='utf-8', newline='\n')
    monkeypatch.setattr(notion_live, '_path', lambda path: path)
    monkeypatch.setattr(notion_live, '_tree', lambda path: None)
    def deny(*args, **kwargs):
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', 'secret')
    monkeypatch.setattr(notion_live, 'load_knowledge', deny)
    with pytest.raises(knowledge.KnowledgePolicyError):
        notion_live.load_observations(tmp_path)


def test_notion_live_freshness_propagates_policy(tmp_path, monkeypatch):
    from recon import notion_live
    from test_snapshot_time import instant
    monkeypatch.setattr(notion_live, '_path', lambda path: path)
    monkeypatch.setattr(notion_live, 'load_observations', lambda path: [SimpleNamespace(observed_at=instant())])
    monkeypatch.setattr(notion_live, 'fold', lambda observations: knowledge.KnowledgeBase(()))
    monkeypatch.setattr(notion_live, 'latest_run', lambda *args, **kwargs: None)
    def deny(*args, **kwargs):
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', 'secret')
    monkeypatch.setattr(notion_live, 'require_collection', deny)
    with pytest.raises(knowledge.KnowledgePolicyError):
        notion_live.run_live(tmp_path, tmp_path / 'runs', object(), {}, None, {}, rules_version='synthetic')
    assert not (tmp_path / 'runs').exists()


def test_health_live_metadata_logs_policy_code(tmp_path, monkeypatch, capsys):
    from recon import api_engine
    from test_snapshot_time import instant
    engine = api_engine.ApiEngine(root=tmp_path)
    monkeypatch.setattr(engine, '_metadata_input_signature', lambda: ('synthetic',))
    monkeypatch.setattr(engine, '_observations', lambda: [SimpleNamespace(observed_at=instant())])
    class Refused:
        def observable(self, as_of):
            raise knowledge.KnowledgePolicyError('observation_precision_invalid', 'secret')
    monkeypatch.setattr(api_engine, 'fold', lambda observations: Refused())
    engine._health_metadata()
    captured = capsys.readouterr()
    assert 'code=observation_precision_invalid' in captured.err
    assert 'secret' not in captured.err


@pytest.mark.parametrize('message', ['synthetic secret A', '/synthetic/secret B'])
def test_mapper_eval_execution_policy(tmp_path, monkeypatch, capsys, message):
    from eval import mapper_eval
    from test_snapshot_time import document
    monkeypatch.setattr(mapper_eval, '_inside', lambda path, root: path)
    monkeypatch.setattr(mapper_eval, 'load_inputs', lambda **kwargs: (object(), {}, knowledge.KnowledgeBase((document(),)), []))
    monkeypatch.setattr(mapper_eval, '_rules_version', lambda rules: 'synthetic')
    monkeypatch.setattr(mapper_eval, '_knowledge_version', lambda kb: 'synthetic')
    out = tmp_path / 'results'
    def deny(*args, **kwargs):
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', message)
    monkeypatch.setattr(mapper_eval, 'run_eval', deny)
    assert mapper_eval.main(['--out', str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.err == 'observation_precision_invalid\n'
    assert message not in captured.out
    parent = out / 'fake'
    assert parent.is_dir()
    assert list(parent.iterdir()) == []
    assert not list(out.rglob('rows.jsonl'))
    assert not list(out.rglob('summary.json'))
    assert not list(out.rglob('summary.md'))


def test_health_rules_metadata_logs_policy_code(tmp_path, monkeypatch, capsys):
    from recon.api_engine import ApiEngine
    engine = ApiEngine(root=tmp_path)
    monkeypatch.setattr(engine, '_metadata_input_signature', lambda: ('synthetic',))
    def deny():
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', 'secret')
    monkeypatch.setattr(engine, '_rules', deny)
    engine._health_metadata()
    captured = capsys.readouterr()
    assert 'code=observation_precision_invalid' in captured.err
    assert 'secret' not in captured.err


def test_runner_listing_logs_policy_code_and_keeps_empty_snapshots(tmp_path, monkeypatch, capsys):
    from recon.api_engine import ApiEngine
    engine = ApiEngine(root=tmp_path)
    def deny():
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', 'synthetic private message')
    monkeypatch.setattr(engine, '_observations', deny)
    listings = engine._list_runners()
    assert listings
    assert all(row['snapshot_dates'] == [] and row['observed_at'] is None for row in listings)
    captured = capsys.readouterr()
    assert 'api_failure code=observation_precision_invalid runner=pipeline stage=snapshots' in captured.err
    assert 'synthetic private message' not in captured.err + captured.out


@pytest.mark.parametrize(('code', 'expected'), [
    ('replay_assumption_not_allowed', 'replay_assumption_not_allowed'),
    ('observed_knowledge_cannot_be_promoted', 'observed_knowledge_cannot_be_promoted'),
    ('observation_precision_invalid', 'observation_precision_invalid'),
    ('synthetic_unknown', 'knowledge_policy_refused'),
])
def test_notion_trace_records_policy_failure(cli_inputs, tmp_path, monkeypatch, capsys, code, expected):
    import json
    from eval.equivalence_trace import Receiver
    from scripts import run_notion_freshness
    _, root, _, _ = cli_inputs
    receiver = Receiver()
    def deny(*args, **kwargs):
        raise knowledge.KnowledgePolicyError(code, 'SYNTHETIC PRIVATE BODY /private/location')
    monkeypatch.setattr(run_notion_freshness, 'run_live', deny)
    output = tmp_path / 'live-results'
    result = run_notion_freshness.main(
        ['--mock', str(root / 'data' / 'mock'), '--runs', str(output), '--drafter', 'none', '--trace', 'langsmith'],
        client_factory=lambda **kwargs: receiver,
        tracing_env={'LANGSMITH_API_KEY': 'synthetic-private-key'},
    )
    assert result == 1
    captured = capsys.readouterr()
    assert captured.err == expected + '\n'
    assert not output.exists()
    assert {record['name'] for record in receiver.runs} == {'run', 'freshness'}
    for record in receiver.runs:
        assert record['error'] == expected
        assert record['outputs']['error_code'] == expected
    payload = json.dumps(receiver.runs, default=str) + captured.out + captured.err
    for secret in ('SYNTHETIC PRIVATE BODY', '/private/location', 'synthetic-private-key'):
        assert secret not in payload


def test_mapper_policy_keeps_nonempty_execution_directory(tmp_path, monkeypatch, capsys):
    from eval import mapper_eval
    from test_snapshot_time import document
    monkeypatch.setattr(mapper_eval, '_inside', lambda path, root: path)
    monkeypatch.setattr(mapper_eval, 'load_inputs', lambda **kwargs: (object(), {}, knowledge.KnowledgeBase((document(),)), []))
    monkeypatch.setattr(mapper_eval, '_rules_version', lambda rules: 'synthetic')
    monkeypatch.setattr(mapper_eval, '_knowledge_version', lambda kb: 'synthetic')
    out = tmp_path / 'results'
    def deny(*args, **kwargs):
        folder, = (out / 'fake').iterdir()
        (folder / 'retained.txt').write_text('synthetic', encoding='utf-8', newline='\n')
        raise knowledge.KnowledgePolicyError('observation_precision_invalid', 'secret')
    monkeypatch.setattr(mapper_eval, 'run_eval', deny)
    assert mapper_eval.main(['--out', str(out)]) == 1
    assert capsys.readouterr().err == 'observation_precision_invalid\n'
    assert len(list(out.rglob('retained.txt'))) == 1
    assert not list(out.rglob('rows.jsonl'))
