"""E8-31: UI API contract validation and safe, fixed-loopback requests."""
import json
from datetime import date
from io import BytesIO
from urllib.error import URLError

import pytest

from ui_helpers import APP_TEST_TIMEOUT

from ui import api_client
from ui.viewer_data import api_source
from ui.freshness_data import api_source as freshness_source, case_progress


@pytest.fixture(autouse=True)
def isolated_api_url(monkeypatch):
    monkeypatch.delenv('RECON_API_URL', raising=False)


def payload():
    return dict(schema_version='1.0', as_of='2026-09-01T18:00:00+09:00',
                runner='pipeline', rules_version='synthetic', cases=[])


class Transport:
    def __init__(self, data):
        self.data, self.calls = data, []
    def open(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return BytesIO(json.dumps(self.data).encode('utf-8'))


def test_status_validation_and_fixed_url(monkeypatch):
    transport = Transport(payload())
    monkeypatch.setattr(api_client, '_opener', lambda: transport)
    doc = api_client.get_status('pipeline', date(2026, 9, 1))
    src = api_source(doc)
    assert src.path is None and src.kind == 'api'
    assert src.days[date(2026, 9, 1)] == doc
    assert transport.calls[0][0] == 'http://127.0.0.1:8000/api/status?runner=pipeline&date=2026-09-01'
    assert transport.calls[0][1]['timeout'] > 0


@pytest.mark.parametrize('value', [{}, {'private': '/secret/path'}, ['bad']])
def test_invalid_response_does_not_expose_body(monkeypatch, value):
    monkeypatch.setattr(api_client, '_opener', lambda: Transport(value))
    with pytest.raises(api_client.ApiClientError) as error:
        api_client.get_status('pipeline', date(2026, 9, 1))
    assert 'secret' not in str(error.value)


def test_connection_failure_and_source_choice(monkeypatch):
    class Failed:
        def open(self, *args, **kwargs):
            raise URLError('/private/secret')
    monkeypatch.setattr(api_client, '_opener', Failed)
    with pytest.raises(api_client.ApiClientError, match='파일 모드'):
        api_client.get_status('pipeline', date(2026, 9, 1))
    class Widget:
        def radio(self, label, options, **kwargs):
            assert options == ('API', '파일')
            assert kwargs['index'] == 0
            return options[0]
    assert api_client.select_source(Widget()) == 'API'
    assert api_client.source_label('API') == 'API 결과'
    assert api_client.source_label('파일') == '파일 결과'


def test_freshness_and_compare_sources(monkeypatch):
    from recon.output import FreshnessFile
    fresh = dict(schema_version='1.0', as_of='2026-09-01T18:00:00+09:00', runner='pipeline',
                 rules_version='synthetic', knowledge_version='synthetic', signals=[], proposals=[],
                 summary=FreshnessFile.summarize([], []).model_dump())
    monkeypatch.setattr(api_client, '_opener', lambda: Transport(fresh))
    doc = api_client.get_freshness('pipeline', date(2026, 9, 1))
    src = freshness_source(doc)
    assert case_progress(src, date(2026, 9, 1)) == {}


def test_api_progress_does_not_join_different_observation_time():
    from recon.output import FreshnessFile, StatusFile
    status = StatusFile.model_validate(payload())
    fresh = FreshnessFile(schema_version='1.0', as_of='2026-09-01T12:30:00+09:00', runner='pipeline',
                          rules_version='synthetic', knowledge_version='synthetic', signals=[], proposals=[],
                          summary=FreshnessFile.summarize([], []))
    src = freshness_source(fresh, status)
    with pytest.raises(ValueError):
        case_progress(src, date(2026, 9, 1))


def test_redirects_are_rejected_and_proxies_disabled():
    from urllib.request import ProxyHandler
    assert api_client._NoRedirect().redirect_request(None, None, 302, '', {}, 'https://example.com') is None
    opener = api_client._opener()
    assert not any(isinstance(h, ProxyHandler) and h.proxies for h in opener.handlers)


@pytest.mark.parametrize('mode', ['status', 'freshness'])
def test_server_choices_used_by_ui(monkeypatch, mode):
    info = {'name': 'pipeline', 'available': True, 'from': '2026-09-01', 'to': '2026-09-03',
            'dates': ['2026-09-01', '2026-09-03'], 'snapshot_dates': ['2026-09-02']}
    monkeypatch.setattr(api_client, 'get_runners', lambda: [info])
    class Widget:
        def caption(self, message):
            pass
        def selectbox(self, label, options, **kwargs):
            return options[0]
    def calendar(widget, dates, *, key, snapshots):
        assert dates == ([date(2026, 9, 2)] if mode == 'freshness' else [date.fromisoformat(d) for d in info['dates']])
        assert list(snapshots) == ([date(2026, 9, 2)] if mode == 'freshness' else [])
        return dates[-1]
    monkeypatch.setattr(api_client, 'choose_day', calendar)
    assert api_client.choose_request(Widget(), freshness=mode == 'freshness') == (
        'pipeline', date(2026, 9, 2 if mode == 'freshness' else 3))



@pytest.mark.parametrize('page', ['status_page.py', 'freshness_page.py'])
def test_pages_render_api_source_without_network(monkeypatch, page):
    from pathlib import Path
    from recon.output import StatusFile, FreshnessFile
    testing = pytest.importorskip('streamlit.testing.v1')
    status = StatusFile.model_validate(payload())
    fresh = FreshnessFile(schema_version='1.0', as_of=status.as_of, runner='pipeline',
                          rules_version='synthetic', knowledge_version='synthetic', signals=[], proposals=[],
                          summary=FreshnessFile.summarize([], []))
    monkeypatch.setattr(api_client, 'get_runners', lambda: [dict(
        name='pipeline', available=True, dates=['2026-09-01'], snapshot_dates=['2026-09-01'],
        **{'from': '2026-09-01', 'to': '2026-09-01'})])
    monkeypatch.setattr(api_client, 'get_status', lambda *args: status)
    monkeypatch.setattr(api_client, 'get_freshness', lambda *args: fresh)
    app = testing.AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'ui' / page)).run(timeout=APP_TEST_TIMEOUT)
    assert not app.exception and not app.error
    assert 'API 결과' in [caption.value for caption in app.caption]


def test_app_defaults_to_api_and_keeps_file_choice(monkeypatch):
    from pathlib import Path
    testing = pytest.importorskip('streamlit.testing.v1')
    def fail(*args, **kwargs):
        raise api_client.ApiClientError('API 연결 실패. 파일 모드로 바꿔 볼 수 있습니다.')
    monkeypatch.setattr(api_client, 'get_runners', fail)
    app = testing.AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'ui' / 'app.py')).run(timeout=APP_TEST_TIMEOUT)
    assert not app.exception
    selector = next(radio for radio in app.radio if radio.label == '데이터 출처')
    assert selector.value == 'API' and selector.options == ['API', '파일']
    assert app.error and '파일 모드' in app.error[0].value


@pytest.mark.parametrize('code,detail', [(404, '해당 날짜까지 관측된 스냅샷 없음'), (503, '입력 생성 필요')])
def test_http_response_reason_is_distinct_from_connection_failure(monkeypatch, code, detail):
    from urllib.error import HTTPError
    class Failed:
        def open(self, *args, **kwargs):
            raise HTTPError('http://127.0.0.1/api/freshness', code, 'response', {},
                            BytesIO(json.dumps({'detail': detail}, ensure_ascii=False).encode('utf-8')))
    monkeypatch.setattr(api_client, '_opener', Failed)
    with pytest.raises(api_client.ApiClientError) as caught:
        api_client.get_freshness()
    assert detail in str(caught.value) and str(code) in str(caught.value)
    assert '연결할 수 없습니다' not in str(caught.value)


@pytest.mark.parametrize('body', [b'private invalid body', b'{"detail":{"private":"secret"}}'])
def test_http_error_without_text_detail_does_not_dump_body(monkeypatch, body):
    from urllib.error import HTTPError
    class Failed:
        def open(self, *args, **kwargs):
            raise HTTPError('http://127.0.0.1/api/freshness', 503, 'response', {}, BytesIO(body))
    monkeypatch.setattr(api_client, '_opener', Failed)
    with pytest.raises(api_client.ApiClientError) as caught:
        api_client.get_freshness()
    assert '503' in str(caught.value)
    assert 'private' not in str(caught.value) and 'secret' not in str(caught.value)


@pytest.mark.parametrize('page', ['status_page.py', 'freshness_page.py'])
@pytest.mark.parametrize('code,detail', [(404, '해당 날짜까지 관측된 스냅샷 없음'), (503, '입력 생성 필요')])
def test_pages_show_http_reason_without_connection_message(monkeypatch, no_external_network, page, code, detail):
    from pathlib import Path
    from urllib.error import HTTPError
    testing = pytest.importorskip('streamlit.testing.v1')
    listing = [dict(name='pipeline', available=True, dates=['2026-09-01'], snapshot_dates=['2026-09-01'],
                    **{'from': '2026-09-01', 'to': '2026-09-01'})]
    class Responses:
        def open(self, url, **kwargs):
            if url.endswith('/runners'):
                return BytesIO(json.dumps(listing).encode('utf-8'))
            raise HTTPError(url, code, 'response', {},
                            BytesIO(json.dumps({'detail': detail}, ensure_ascii=False).encode('utf-8')))
    monkeypatch.setattr(api_client, '_opener', Responses)
    app = testing.AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'ui' / page)).run()
    assert not app.exception
    assert any(detail in e.value and str(code) in e.value for e in app.error)
    assert not any('연결할 수 없습니다' in e.value for e in app.error)
