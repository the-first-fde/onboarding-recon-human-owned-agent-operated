"""E8-31 independent review: all requests are in-process, inputs synthetic."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from threading import Event

from collection_helpers import write_snapshot_fixture_manifest
import pytest
from fastapi.testclient import TestClient

from recon.api import create_app, main
from recon.api_engine import ApiEngine
from test_api_engine import inputs, offline, populate_case
from ui import api_client


@pytest.mark.parametrize('host', ['evil.example', '127.0.0.1.evil', 'testserver',
                                  'localhost@example.com', '[::1].evil', 'localhost:99999'])
def test_host_rejection(tmp_path, host):
    client = TestClient(create_app(ApiEngine(root=tmp_path)))
    response = client.get('/api/health', headers={'host': host})
    assert response.status_code == 400
    assert host not in response.text


@pytest.mark.parametrize('host', ['127.0.0.1', '127.0.0.1:8000', 'localhost', 'localhost:9000', '[::1]', '[::1]:8000'])
def test_loopback_host_accepted(tmp_path, host):
    client = TestClient(create_app(ApiEngine(root=tmp_path)))
    assert client.get('/api/health', headers={'host': host}).status_code == 200


def test_env_roots_and_cli_override(inputs, monkeypatch):
    root, data = inputs
    alternate = data.rename(root / 'configured-inputs')
    out = root / 'configured-output'
    monkeypatch.setenv('RECON_DATA_ROOT', alternate.as_posix())
    monkeypatch.setenv('RECON_OUT_ROOT', out.as_posix())
    engine = ApiEngine(root=root)
    assert engine.data_root == alternate and engine.out_root == out
    assert engine.status('pipeline', date(2026, 9, 1)).runner == 'pipeline'
    monkeypatch.setattr('uvicorn.run', lambda *args, **kw: None)
    seen = []
    monkeypatch.setattr('recon.api.create_app', lambda engine=None: seen.append(engine))
    assert main(['--data-root', data.as_posix(), '--out-root', (root / 'cli-out').as_posix()]) == 0
    assert seen[0].data_root == data and seen[0].out_root == root / 'cli-out'


def test_start_failure_reason_is_short(capsys):
    assert main(['--host', 'evil.example']) == 1
    message = capsys.readouterr().err
    assert message.strip() and 'evil.example' not in message


def test_health_does_not_wait_for_runner_or_scan_disk(inputs, monkeypatch):
    root, data = inputs
    engine = ApiEngine(root=root, data_root=data)
    engine._health_metadata()
    engine._metadata_lock.acquire()
    acquired, release = Event(), Event()
    def block():
        with engine._locks['pipeline']:
            acquired.set()
            release.wait(5)
    def forbidden(*args, **kwargs):
        pytest.fail('health performed disk I/O')
    with ThreadPoolExecutor(max_workers=2) as pool:
        worker = pool.submit(block)
        assert acquired.wait(2)
        monkeypatch.setattr(engine, '_rules', forbidden)
        monkeypatch.setattr(engine, '_knowledge', forbidden)
        monkeypatch.setattr(engine, '_observations', forbidden)
        try:
            assert pool.submit(engine.health).result(timeout=1)['status'] == 'ok'
        finally:
            release.set()
            worker.result(timeout=2)
            engine._metadata_lock.release()


def test_runners_directory_signature_cache(inputs, monkeypatch):
    import recon.api_engine as module
    root, data = inputs
    engine = ApiEngine(root=root, data_root=data)
    first = engine.runners()
    original = module._safe_tree
    def no_full_scan(*args, **kwargs):
        pytest.fail('unchanged listing scanned entire tree')
    monkeypatch.setattr(module, '_safe_tree', no_full_scan)
    assert engine.runners() == first
    monkeypatch.setattr(module, '_safe_tree', original)
    (data / 'mock_normal_notion' / 'cases.json').unlink()
    assert next(r for r in engine.runners() if r['name'] == 'pipeline')['available'] is False


@pytest.mark.parametrize('url,expected', [
    ('http://localhost:9000', 'http://localhost:9000'),
    ('http://127.0.0.1:1234', 'http://127.0.0.1:1234'),
    ('http://[::1]:8001/', 'http://[::1]:8001'),
    ('https://evil.example', api_client.BASE_URL),
    ('http://127.0.0.1.evil:8000', api_client.BASE_URL),
    ('http://user@localhost:8000', api_client.BASE_URL),
    ('http://localhost:8000/private', api_client.BASE_URL),
])
def test_ui_url_is_loopback_configuration(monkeypatch, url, expected):
    from test_ui_api_client import Transport, payload
    transport = Transport(payload())
    monkeypatch.setenv('RECON_API_URL', url)
    monkeypatch.setattr(api_client, '_opener', lambda: transport)
    api_client.get_status()
    assert transport.calls[0][0].startswith(expected + '/api/status')


def test_ui_timeout_has_specific_guidance(monkeypatch):
    class Timeout:
        def open(self, *args, **kwargs):
            raise TimeoutError('PRIVATE PATH')
    monkeypatch.setattr(api_client, '_opener', Timeout)
    with pytest.raises(api_client.ApiClientError) as error:
        api_client.get_status()
    assert '첫 요청' in str(error.value) and '시간' in str(error.value)
    assert 'PRIVATE' not in str(error.value)


def test_status_and_freshness_versions_independent(inputs, monkeypatch):
    from recon.output import FreshnessFile
    root, data = inputs
    populate_case(root, data)
    engine = ApiEngine(root=root, data_root=data)
    monkeypatch.setattr(engine, '_live_freshness', lambda *a: FreshnessFile(
        schema_version='1.0', as_of='2026-09-03T12:30:00+09:00', runner='pipeline',
        rules_version='snapshot-rules', knowledge_version='snapshot-knowledge', signals=[], proposals=[],
        summary=FreshnessFile.summarize([], [])))
    engine.freshness('pipeline', date(2026, 9, 3))
    engine.status('pipeline', date(2026, 9, 3))
    info = engine.health()['runners']['pipeline']
    assert info['freshness']['knowledge_version'] == 'snapshot-knowledge'
    assert info['status']['rules_version'] != info['freshness']['rules_version']


def test_failure_log_has_type_runner_stage_only(inputs, monkeypatch, capsys):
    root, data = inputs
    engine = ApiEngine(root=root, data_root=data)
    capsys.readouterr()
    def fail(*args):
        raise RuntimeError('PRIVATE/path and message')
    monkeypatch.setattr(engine, '_compute', fail)
    client = TestClient(create_app(engine), base_url='http://127.0.0.1')
    assert client.get('/api/status?runner=pipeline').status_code == 500
    message = capsys.readouterr().err
    assert 'RuntimeError' in message and 'pipeline' in message and 'status' in message
    assert 'PRIVATE' not in message and 'message' not in message


def make_snapshot(out, data, name='first', day=3):
    import json
    import shutil
    folder = out / 'notion' / 'snapshots' / name
    folder.mkdir(parents=True)
    shutil.copy2(data / 'knowledge' / 'template.md', folder / 'template.md')
    write_snapshot_fixture_manifest((folder / 'manifest.json').parent, {'onboarding-checklist': {
        'observed_at': f'2026-09-{day:02}T12:30:00+09:00'}})
    return folder


def test_external_output_root_and_snapshot_signature_cache(inputs, monkeypatch):
    from recon.output import FreshnessFile
    root, data = inputs
    out = root / 'operator-output'
    first = make_snapshot(out, data)
    engine = ApiEngine(root=root, data_root=data, out_root=out)
    original = engine._load_observations
    loads = []
    def spy(path):
        loads.append(path)
        return original(path)
    monkeypatch.setattr(engine, '_load_observations', spy)
    def build(*args, **kwargs):
        return FreshnessFile(schema_version='1.0', as_of=args[3], runner='pipeline',
                             rules_version='synthetic', knowledge_version='synthetic', signals=[], proposals=[],
                             summary=FreshnessFile.summarize([], []))
    monkeypatch.setattr('recon.api_engine.build_freshness', build)
    engine.runners()
    engine.runners()
    assert len(loads) == 1  # lazy first load, second listing reuses the observation
    assert engine.freshness('pipeline').as_of.day == 3
    make_snapshot(out, data, 'second', 5)
    assert engine.freshness('pipeline').as_of.day == 5
    assert len(loads) == 2
    # Same directory/file count, changed manifest still invalidates the signature.
    path = first / 'manifest.json'
    path.write_text(path.read_text(encoding='utf-8') + '\n', encoding='utf-8', newline='\n')
    engine.runners()
    assert len(loads) == 3


def test_relocated_saved_responses_keep_existing_cache_format(inputs, monkeypatch):
    import hashlib
    import json
    from recon.drafter import PROMPT_VERSION as DRAFT_VERSION
    from recon.mapper import PROMPT_VERSION as MAP_VERSION
    root, data = inputs
    data = data.rename(root / 'operator-input')
    folder = data / 'mock' / 'llm_cache'
    folder.mkdir()
    engine = ApiEngine(root=root, data_root=data)
    mapper, drafter = engine.clients('pipeline')
    for client, version, response, prefix, field in (
        (mapper.client, MAP_VERSION, 'synthetic response', 'map-', 'responses'),
        (drafter.client, DRAFT_VERSION, '{"drafts": []}', '', 'response'),
    ):
        key = hashlib.sha256(json.dumps([client.model, version, 'system', 'user'], ensure_ascii=False).encode('utf-8')).hexdigest()
        value = [response] if field == 'responses' else response
        path = folder / f'{prefix}{key}.json'
        path.write_text(json.dumps(dict(model=client.model, prompt_version=version) | {field: value}),
                        encoding='utf-8', newline='\n')
        original = path.read_bytes()
        assert client.complete('system', 'user') == response
        assert path.read_bytes() == original


def test_factory_host_guard_and_environment_roots(inputs, monkeypatch):
    root, data = inputs
    monkeypatch.setenv('RECON_DATA_ROOT', data.as_posix())
    monkeypatch.setenv('RECON_OUT_ROOT', (root / 'external-out').as_posix())
    app = create_app()  # same zero-argument factory path as uvicorn --factory
    client = TestClient(app, base_url='http://localhost:9000')
    assert client.get('/api/health').status_code == 200
    assert client.get('/api/health', headers={'host': 'evil.example'}).status_code == 400


def test_public_junction_helper_fallback(monkeypatch, tmp_path):
    from pathlib import Path
    from types import SimpleNamespace
    import recon.api_engine as module
    target = tmp_path / 'synthetic-junction'
    original = module.os.lstat
    monkeypatch.delattr(Path, 'is_junction', raising=False)
    monkeypatch.setattr(module.os, 'lstat', lambda path, **kw: SimpleNamespace(st_reparse_tag=0xA0000003)
                        if path == target else original(path, **kw))
    assert module.is_junction(target)


def test_latest_snapshot_selected_by_time_not_input_order(inputs, monkeypatch):
    root, data = inputs
    engine = ApiEngine(root=root, data_root=data)
    # The loader normally sorts, but selection must state observed_at ordering explicitly.
    make_snapshot(root / 'out', data, 'later', 5)
    make_snapshot(root / 'out', data, 'earlier', 3)
    observations = engine._observations()
    monkeypatch.setattr(engine, '_observations', lambda: tuple(reversed(observations)))
    from recon.output import FreshnessFile
    monkeypatch.setattr('recon.api_engine.build_freshness', lambda *a, **kw: FreshnessFile(
        schema_version='1.0', as_of=a[3], runner='pipeline', rules_version='synthetic',
        knowledge_version='synthetic', signals=[], proposals=[], summary=FreshnessFile.summarize([], [])))
    assert engine.freshness('pipeline').as_of.day == 5


@pytest.mark.parametrize('runner', ['pipeline', 'baseline'])
def test_same_observed_at_content_change_invalidates_live_result(inputs, monkeypatch, runner):
    from recon.output import FreshnessFile
    root, data = inputs
    folder = make_snapshot(root / 'out', data)
    engine = ApiEngine(root=root, data_root=data)
    calls = []
    def build(*args, **kwargs):
        body = args[2].docs[0].body
        calls.append(body)
        return FreshnessFile(schema_version='1.0', as_of=args[3], runner='pipeline',
                             rules_version='synthetic', knowledge_version=body, signals=[], proposals=[],
                             summary=FreshnessFile.summarize([], []))
    monkeypatch.setattr('recon.api_engine.build_freshness', build)
    first = engine.freshness(runner)
    path = folder / 'template.md'
    path.write_text(path.read_text(encoding='utf-8') + '\nUpdated synthetic content.\n', encoding='utf-8', newline='\n')
    second = engine.freshness(runner)
    assert first.as_of == second.as_of
    assert first.knowledge_version != second.knowledge_version
    assert len(calls) == 2
    engine.freshness(runner)
    assert len(calls) == 2


def test_engine_constructor_does_no_filesystem_io(inputs, monkeypatch):
    from pathlib import Path
    root, data = inputs
    def forbidden(*args, **kwargs):
        pytest.fail('constructor performed disk I/O')
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'stat', forbidden)
        patch.setattr(Path, 'read_text', forbidden)
        patch.setattr(Path, 'iterdir', forbidden)
        ApiEngine(root=root, data_root=data)


def test_metadata_refreshes_when_input_signature_changes(inputs):
    root, data = inputs
    engine = ApiEngine(root=root, data_root=data)
    before = engine._health_metadata()[0]
    path = root / 'rules' / 'evidence_rules.yaml'
    path.write_text(path.read_text(encoding='utf-8').replace('synthetic', 'synthetic-updated'),
                    encoding='utf-8', newline='\n')
    after = engine._health_metadata()[0]
    assert before['rules_version'] != after['rules_version']


def test_metadata_retries_empty_values_without_signature_change(inputs, monkeypatch):
    from recon.api_engine import ApiError
    root, data = inputs
    engine = ApiEngine(root=root, data_root=data)
    original = engine._knowledge
    calls = []
    def unavailable_once():
        calls.append(1)
        if len(calls) == 1:
            raise ApiError(503, 'synthetic missing')
        return original()
    monkeypatch.setattr(engine, '_knowledge', unavailable_once)
    assert engine._health_metadata()[0]['knowledge_version'] is None
    assert engine._health_metadata()[0]['knowledge_version']
    assert len(calls) == 2


def test_health_returns_while_lazy_metadata_io_is_blocked(inputs, monkeypatch):
    root, data = inputs
    engine = ApiEngine(root=root, data_root=data)
    started, release = Event(), Event()
    original = engine._rules
    def blocked_rules():
        started.set()
        assert release.wait(3)
        return original()
    monkeypatch.setattr(engine, '_rules', blocked_rules)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(engine.health).result(timeout=1)
            assert result['status'] == 'ok'
            assert started.wait(1)
            assert pool.submit(engine.health).result(timeout=1)['status'] == 'ok'
    finally:
        release.set()
        thread = getattr(engine, '_metadata_thread', None)
        if thread is not None:
            thread.join(timeout=2)
            assert not thread.is_alive()
    assert engine._metadata[0]['rules_version']


def test_https_loopback_url_falls_back_to_default(monkeypatch):
    monkeypatch.setenv('RECON_API_URL', 'https://localhost:9443')
    assert api_client.api_url() == api_client.BASE_URL


def test_response_cache_initial_fields_match_parent(inputs, monkeypatch):
    from recon.api_engine import _ResponseCache
    from recon.drafter import CachedClient
    root, data = inputs
    path = data / 'mock' / 'llm_cache'
    monkeypatch.setenv('RECON_DRAFT_MODEL', 'synthetic-draft-model')
    parent = CachedClient(None, path)
    adapter = _ResponseCache(path)
    assert vars(adapter) == vars(parent)
    assert adapter.inner is None


def test_background_metadata_refresh_reaches_health_after_signature_change(inputs):
    root, data = inputs
    make_snapshot(root / 'out', data)
    engine = ApiEngine(root=root, data_root=data)
    def refreshed_health():
        engine.health()
        engine._metadata_thread.join(timeout=2)
        assert not engine._metadata_thread.is_alive()
        with engine._metadata_lock:
            return engine.health()['runners']['pipeline']['status']
    before = refreshed_health()
    path = data / 'knowledge' / 'template.md'
    path.write_text(path.read_text(encoding='utf-8').replace('version: v3', 'version: v3.1'),
                    encoding='utf-8', newline='\n')
    after = refreshed_health()
    assert before['knowledge_version'] == 'onboarding-checklist v3'
    assert after['knowledge_version'] == 'onboarding-checklist v3.1'


def test_complete_unchanged_metadata_avoids_document_reload(inputs, monkeypatch):
    root, data = inputs
    make_snapshot(root / 'out', data)
    engine = ApiEngine(root=root, data_root=data)
    before = engine._health_metadata()
    def forbidden(*args, **kwargs):
        pytest.fail('unchanged complete metadata reloaded documents')
    monkeypatch.setattr(engine, '_rules', forbidden)
    monkeypatch.setattr(engine, '_knowledge', forbidden)
    monkeypatch.setattr(engine, '_observations', forbidden)
    assert engine._health_metadata() == before


def test_inflight_old_snapshot_cannot_republish_stale_result_cache(inputs, monkeypatch):
    from recon.output import FreshnessFile
    root, data = inputs
    folder = make_snapshot(root / 'out', data)
    engine = ApiEngine(root=root, data_root=data)
    started, release = Event(), Event()
    calls = []
    def build(*args, **kwargs):
        body = args[2].docs[0].body
        calls.append(body)
        if len(calls) == 1:
            started.set()
            assert release.wait(3)
        return FreshnessFile(schema_version='1.0', as_of=args[3], runner='pipeline',
                             rules_version='synthetic', knowledge_version=body, signals=[], proposals=[],
                             summary=FreshnessFile.summarize([], []))
    monkeypatch.setattr('recon.api_engine.build_freshness', build)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(engine.freshness, 'pipeline')
        try:
            assert started.wait(2)
            path = folder / 'template.md'
            path.write_text(path.read_text(encoding='utf-8') + '\nUpdated during computation.\n',
                            encoding='utf-8', newline='\n')
            engine._observations()  # same invalidation as the background metadata worker
        finally:
            release.set()
        before = pending.result(timeout=2)
    after = engine.freshness('pipeline')
    assert before.as_of == after.as_of and before.knowledge_version != after.knowledge_version
    assert len(calls) == 2
