"""E8-32: synthetic, offline multi-case status and UI regression tests."""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pytest

from ui_helpers import APP_TEST_TIMEOUT
from fastapi.testclient import TestClient

from recon.api import create_app
from recon.api_engine import ApiEngine, ApiError
from recon.output import StatusFile
from test_api_engine import inputs, offline, populate_case
from test_pipeline import make_case
from ui import api_client

MEMBERS = ('mock_notion', 'mock_normal_notion')
GROUP = 'pipeline'
DAY = date(2026, 9, 3)


@pytest.fixture
def engine(inputs):
    root, data = inputs
    populate_case(root, data)
    case = make_case(case_id='synthetic-2', name='나래',
                     template_history=[{'from': '2026-08-10', 'version': 'v3'}])
    folder = data / 'mock_normal_notion'
    (folder / 'cases.json').write_text(json.dumps([case.model_dump(mode='json')]),
                                     encoding='utf-8', newline='\n')
    # Unlabelled evidence must stay in its original input folder.
    (folder / 'events.jsonl').write_text('', encoding='utf-8', newline='\n')
    return ApiEngine(root=root, data_root=data, out_root=root / 'out')


@pytest.mark.parametrize('runner', ['pipeline', 'baseline'])
def test_combines_exact_cases_and_reuses_member_cache(engine, monkeypatch, runner):
    calls = []
    compute = engine._compute
    def spy(name, folder, policy):
        calls.append(folder)
        compute(name, folder, policy)
    monkeypatch.setattr(engine, '_compute', spy)
    members = [engine._member_status(runner, name, DAY) for name in MEMBERS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        docs = list(pool.map(lambda _: engine.status(runner, DAY), range(3)))
    expected = members[0].model_dump() | {'cases': [c.model_dump() for d in members for c in d.cases]}
    assert all(doc.model_dump() == expected for doc in docs)
    assert calls == list(MEMBERS)
    assert docs[0].cases[0].items[0].status == ('완료' if runner == 'pipeline' else '예정')
    assert docs[0].cases[1].items[0].status == '예정'
    docs[0].cases[0].items.clear()
    assert engine.status(runner, DAY).model_dump() == expected


def test_cold_concurrent_group_and_member_requests(engine, monkeypatch):
    calls = []
    compute = engine._compute
    def spy(name, folder, policy):
        calls.append(folder)
        compute(name, folder, policy)
    monkeypatch.setattr(engine, '_compute', spy)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(engine.status, name, DAY) for name in (GROUP, GROUP, GROUP, GROUP)]
        docs = [f.result(timeout=10) for f in futures]
    assert docs[0] == docs[-1]
    assert sorted(calls) == sorted(MEMBERS)


def test_second_group_request_does_not_call_member_status(engine, monkeypatch):
    first = engine.status(GROUP, DAY)
    monkeypatch.setattr(engine, '_member_status', lambda *args: pytest.fail('cached group reread members'))
    assert engine.status(GROUP, DAY) == first


@pytest.mark.parametrize('failure', ['as_of', 'rules_version', 'duplicate', 'missing_day'])
def test_invalid_members_fail_without_caching_partial_result(engine, failure):
    for name in MEMBERS:
        engine._member_status(GROUP, name, DAY)
    # Inject otherwise unreachable cached inconsistencies to verify rejection and recovery.
    original = engine._members[GROUP, MEMBERS[1], engine._policy().allowed][DAY]
    if failure == 'missing_day':
        del engine._members[GROUP, MEMBERS[1], engine._policy().allowed][DAY]
    else:
        changed = original.model_copy(deep=True)
        if failure == 'as_of':
            changed.as_of += timedelta(hours=1)
        elif failure == 'rules_version':
            changed.rules_version = 'different'
        else:
            changed.cases[0].case_id = engine._members[GROUP, MEMBERS[0], engine._policy().allowed][DAY].cases[0].case_id
        engine._members[GROUP, MEMBERS[1], engine._policy().allowed][DAY] = changed
    with pytest.raises(ApiError) as error:
        engine.status(GROUP, DAY)
    assert error.value.status_code == (503 if failure == 'missing_day' else 500)
    assert 'synthetic' not in str(error.value) and engine.root.as_posix() not in str(error.value)
    engine._members[GROUP, MEMBERS[1], engine._policy().allowed][DAY] = original
    assert len(engine.status(GROUP, DAY).cases) == 2


@pytest.mark.parametrize('folder', ['mock_notion', 'mock_normal_notion'])
def test_missing_input_gives_503_and_unavailable_listing(engine, folder):
    (engine.data_root / folder / 'cases.json').unlink()
    client = TestClient(create_app(engine), base_url='http://127.0.0.1')
    info = next(r for r in client.get('/api/runners').json() if r['name'] == GROUP)
    assert not info['available']
    response = client.get('/api/status', params={'runner': GROUP, 'date': DAY.isoformat()})
    assert response.status_code == 503 and 'collection_failed' == response.json()['detail']
    assert 'cases' not in response.json() and engine.root.as_posix() not in response.text
    # Inspect the private cache because an HTTP error alone cannot rule out a partial cache entry.
    assert DAY not in engine._status.get((GROUP, engine._policy().allowed), {})


def test_listing_health_freshness_and_no_path_arguments(engine):
    client = TestClient(create_app(engine), base_url='http://127.0.0.1')
    listing = {r['name']: r for r in client.get('/api/runners').json()}
    group = listing[GROUP]
    assert set(listing) == {'pipeline', 'baseline'}
    assert group['available'] and group['dates'] == listing['baseline']['dates']
    assert group['from'] == group['dates'][0] and group['to'] == group['dates'][-1]
    assert group['supports_freshness'] is True
    for index, folder in enumerate(MEMBERS, 1):
        mapper, drafter = engine.clients(GROUP, folder)
        mapper.client.misses = index
        drafter.client.misses = index + 1
    info = client.get('/api/health').json()['runners'][GROUP]
    assert info['mapper_cache_misses'] == 3 and info['draft_cache_misses'] == 5
    assert info['refresh_required']
    for key in ('path', 'cases', 'folders'):
        assert client.get('/api/status', params={'runner': GROUP, key: 'secret'}).status_code == 400
    response = client.get('/api/status', params={'runner': GROUP, 'date': DAY.isoformat()})
    assert len(StatusFile.model_validate(response.json()).cases) == 2


def test_status_page_selects_both_cases(engine, monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    monkeypatch.setattr(api_client, 'get_runners', lambda: [r for r in engine.runners() if r['name'] == GROUP])
    monkeypatch.setattr(api_client, 'get_status', lambda *args: engine.status(GROUP, DAY))
    app = testing.AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'ui' / 'status_page.py')).run(timeout=APP_TEST_TIMEOUT)
    assert not app.exception and not app.error
    from ui_helpers import select_row
    assert len(app.dataframe[0].value) == 2
    select_row(app, 1)
    assert not app.exception and app.title[0].value == '나래 온보딩'


def test_app_resets_removed_runner_selection(engine, monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    monkeypatch.setattr(api_client, 'get_runners', engine.runners)
    app = testing.AppTest.from_string("""
import streamlit as st
from ui.api_client import choose_request
runner, day = choose_request(st)
st.write(runner)
""")
    app.session_state['api_runner'] = 'notion-live-all'
    app.run(timeout=APP_TEST_TIMEOUT)
    assert not app.exception and not app.error
    assert app.selectbox[0].value == 'pipeline'
    assert app.session_state['api_runner'] == 'pipeline'


@pytest.mark.parametrize('overlap', [True, False])
def test_group_dates_are_intersection_even_with_different_member_ranges(engine, monkeypatch, overlap):
    from recon import api_engine
    first = [date(2026, 9, 1), DAY]
    second = [DAY, date(2026, 9, 4)] if overlap else [date(2026, 9, 4)]
    ranges = iter([first, second])
    monkeypatch.setattr(api_engine, 'days', lambda *args: next(ranges))
    listing = engine.runners()
    group = next(r for r in listing if r['name'] == GROUP)
    assert group['dates'] == ([DAY.isoformat()] if overlap else [])
    assert group['from'] == group['to'] == (DAY.isoformat() if overlap else None)
    monkeypatch.setattr(api_client, '_get', lambda *args: listing)
    assert api_client.get_runners() == listing
    if not overlap:
        monkeypatch.setattr(api_client, 'get_runners', lambda: [group])
        class Widget:
            def caption(self, *args):
                pass
            def selectbox(self, label, options, **kwargs):
                return options[0]
        with pytest.raises(api_client.ApiClientError, match='고를 수 있는 날짜'):
            api_client.choose_request(Widget())


def test_group_restart_is_read_only_and_offline(engine):
    originals = {p: p.read_bytes() for p in engine.root.rglob('*') if p.is_file()}
    first = engine.status(GROUP, DAY)
    restarted = ApiEngine(root=engine.root, data_root=engine.data_root, out_root=engine.out_root)
    assert restarted.status(GROUP, DAY) == first
    assert {p: p.read_bytes() for p in engine.root.rglob('*') if p.is_file()} == originals
