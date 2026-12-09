"""E8-31: in-process API contract and safe errors; no network or datapack."""
from datetime import date

import pytest
import httpx
import uvicorn
from fastapi.testclient import TestClient

from recon.api import create_app, main
from recon.api_engine import ApiEngine
from recon.output import StatusFile


@pytest.fixture(autouse=True)
def isolated_startup_settings(tmp_path, monkeypatch):
    monkeypatch.setenv('RECON_DATA_ROOT', (tmp_path / 'data').as_posix())
    monkeypatch.setenv('RECON_OUT_ROOT', (tmp_path / 'out').as_posix())
    monkeypatch.delenv('RECON_API_URL', raising=False)


def test_routes_and_missing_inputs(tmp_path):
    (tmp_path / 'rules').mkdir()
    (tmp_path / 'rules' / 'sources.yaml').write_text('sources: {chat: [space_post]}',
                                                  encoding='utf-8', newline='\n')
    client = TestClient(create_app(ApiEngine(data_root=tmp_path / 'data', root=tmp_path)), base_url='http://127.0.0.1')
    assert client.get('/api/health').status_code == 200
    runners = client.get('/api/runners').json()
    assert [r['name'] for r in runners] == ['pipeline', 'baseline']
    response = client.get('/api/status', params={'runner': 'pipeline', 'date': '2026-09-01'})
    assert response.status_code == 503
    assert 'collection_failed' == response.json()['detail']
    assert tmp_path.as_posix() not in response.text
    assert client.get('/api/health').status_code == 200


@pytest.mark.parametrize('params', [
    {'runner': '../secret', 'date': '2026-09-01'},
    {'runner': 'pipeline', 'date': 'secret/path'},
    {'runner': 'pipeline', 'date': '20260901'},
    {'runner': 'pipeline', 'date': '2026-02-30'},
    {'runner': 'pipeline', 'date': '2027-01-01'},
    {'runner': 'pipeline', 'date': '2026-09-01', 'path': '/secret/path'},
])
def test_invalid_arguments_are_short_and_do_not_echo(tmp_path, params):
    client = TestClient(create_app(ApiEngine(root=tmp_path, data_root=tmp_path / 'data')), base_url='http://127.0.0.1')
    response = client.get('/api/status', params=params)
    assert 400 <= response.status_code < 500
    assert 'secret' not in response.text
    assert 'traceback' not in response.text.lower()
    assert len(response.text) < 150


def test_contract_compare_and_failure_isolation(tmp_path, monkeypatch):
    engine = ApiEngine(root=tmp_path, data_root=tmp_path / 'data')
    calls = []
    def status(runner, day):
        calls.append(runner)
        return StatusFile(schema_version='1.0', as_of='2026-09-01T18:00:00+09:00',
                          runner='pipeline', rules_version='synthetic', cases=[])
    monkeypatch.setattr(engine, 'status', status)
    client = TestClient(create_app(engine), base_url='http://127.0.0.1')
    doc = StatusFile.model_validate(client.get('/api/status?date=2026-09-01').json())
    assert doc.cases == []
    assert client.get('/api/compare?date=2026-09-01').status_code == 404
    def failed(*args):
        raise RuntimeError('/secret/private/person')
    monkeypatch.setattr(engine, 'status', failed)
    response = client.get('/api/status?date=2026-09-01')
    assert response.status_code == 500 and 'secret' not in response.text
    assert client.get('/api/health').status_code == 200


@pytest.mark.parametrize('host', ['127.0.0.1', 'localhost', '::1'])
def test_loopback_entrypoint(monkeypatch, host):
    seen = []
    monkeypatch.setattr('uvicorn.run', lambda *a, **kw: seen.append(kw))
    assert main(['--host', host]) == 0
    assert seen[0]['host'] == host


@pytest.mark.parametrize('host', ['0.0.0.0', '::', 'example.com', '127.0.0.1.example.com'])
def test_reject_external_bind(monkeypatch, host):
    monkeypatch.setattr('uvicorn.run', lambda *a, **kw: pytest.fail('server started'))
    assert main(['--host', host]) != 0


def test_freshness_contract_route_and_sanitized_validation(tmp_path, monkeypatch):
    from recon.output import FreshnessFile
    engine = ApiEngine(root=tmp_path, data_root=tmp_path / 'data')
    doc = FreshnessFile(schema_version='1.0', as_of='2026-09-01T12:30:00+09:00', runner='pipeline',
                        rules_version='synthetic', knowledge_version='synthetic', signals=[], proposals=[],
                        summary=FreshnessFile.summarize([], []))
    monkeypatch.setattr(engine, 'freshness', lambda *args: doc)
    client = TestClient(create_app(engine), base_url='http://127.0.0.1')
    assert FreshnessFile.model_validate(client.get('/api/freshness').json()) == doc
    response = client.get('/api/status?runner=pipeline&runner=secret&date=2026-09-01')
    assert response.status_code == 400 and 'secret' not in response.text


def test_default_entrypoint_host_and_port(monkeypatch):
    seen = []
    monkeypatch.setattr('uvicorn.run', lambda *a, **kw: seen.append(kw))
    assert main([]) == 0
    assert seen == [{'host': '127.0.0.1', 'port': 8000, 'access_log': False}]


@pytest.mark.parametrize('port', ['0', '65536'])
def test_invalid_port_does_not_start_server(monkeypatch, port):
    monkeypatch.setattr('uvicorn.run', lambda *a, **kw: pytest.fail('server started'))
    assert main(['--port', port]) != 0
