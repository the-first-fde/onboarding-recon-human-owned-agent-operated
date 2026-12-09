"""E8-33 acceptance tests: synthetic folders and observations, no external I/O."""
import json
from datetime import datetime
from pathlib import Path

from collection_helpers import write_snapshot_fixture_manifest
import pytest

from ui_helpers import APP_TEST_TIMEOUT
from fastapi.testclient import TestClient

from recon.api import create_app
from recon.api_engine import ApiEngine, ApiError
from recon.judge import KST
from test_api_engine import inputs, offline, populate_case
from test_api_review import make_snapshot
from test_pipeline import make_case


@pytest.fixture
def engine(inputs):
    root, data = inputs
    populate_case(root, data)
    other = make_case(case_id='synthetic-2', name='나래',
                      template_history=[{'from': '2026-08-10', 'version': 'v3'}])
    folder = data / 'mock_normal_notion'
    (folder / 'cases.json').write_text(json.dumps([other.model_dump(mode='json')]), encoding='utf-8', newline='\n')
    (folder / 'events.jsonl').write_text('', encoding='utf-8', newline='\n')
    make_snapshot(root / 'out', data)
    return ApiEngine(root=root, data_root=data)


def test_only_two_runners_and_removed_routes(engine):
    client = TestClient(create_app(engine), base_url='http://127.0.0.1')
    listing = client.get('/api/runners').json()
    assert [r['name'] for r in listing] == ['pipeline', 'baseline']
    assert all(r['supports_freshness'] and r['snapshot_dates'] == ['2026-09-03'] for r in listing)
    for runner in ('normal', 'notion-live', 'notion-live-normal', 'notion-live-all', 'unknown'):
        for endpoint in ('status', 'freshness'):
            assert client.get('/api/' + endpoint, params={'runner': runner}).status_code == 400
    assert client.get('/api/compare').status_code == 404
    for endpoint in ('status', 'freshness'):
        assert client.get('/api/' + endpoint, params={'folders': 'private'}).status_code == 400


@pytest.mark.parametrize('runner', ['pipeline', 'baseline'])
def test_folder_status_and_collector_isolation(engine, runner):
    doc = engine.status(runner, '2026-09-03')
    assert len(doc.cases) == 2 and doc.runner == runner
    collector, _ = engine._inputs(runner)
    at = datetime(2026, 9, 3, 18, tzinfo=KST)
    first, second = collector.cases(at)
    since = datetime(2026, 1, 1, tzinfo=KST)
    assert collector.events(first, since, at)
    assert collector.events(second, since, at) == []
    assert [c.case_id for c in collector.cases(at)] == [c.case_id for c in doc.cases]


def decision(note='synthetic'):
    return dict(proposal_id='synthetic-proposal', decision='반영하지 않음', by='담당자',
                at='2026-09-03T09:00:00+09:00', ref='synthetic:decision', note=note)


def put_decisions(engine, folder, rows):
    path = engine.data_root / folder / 'decisions.jsonl'
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
                    encoding='utf-8', newline='\n')


def test_decisions_missing_identical_future_and_first_valid(engine):
    at = datetime(2026, 9, 3, 18, tzinfo=KST)
    assert engine._decisions('pipeline', at) == {}
    put_decisions(engine, 'mock_notion', [decision(), decision('later same-file ignored')])
    put_decisions(engine, 'mock_normal_notion', [decision()])
    assert len(engine._decisions('pipeline', at)) == 1
    assert engine._decisions('baseline', at) == engine._decisions('pipeline', at)
    assert engine._decisions('pipeline', at.replace(day=2)) == {}


@pytest.mark.parametrize('runner', ['pipeline', 'baseline'])
def test_decision_conflict_no_partial_freshness_and_recovery(freshness_engine, monkeypatch, runner):
    from recon import api_engine
    from recon.output import Decision
    engine = freshness_engine
    first = Decision.model_validate(decision())
    # The current contract has only one decision literal. Simulate a differing
    # loader result at the adapter boundary to exercise its defensive branch.
    different = first.model_copy(update={'decision': 'synthetic-other-decision'})
    conflict = True
    def load(path, as_of):
        value = different if conflict and path.parent.name == 'mock_normal_notion' else first
        return {value.proposal_id: value}
    monkeypatch.setattr(api_engine, 'load_decisions', load)
    client = TestClient(create_app(engine), base_url='http://127.0.0.1')
    response = client.get('/api/freshness', params={'runner': runner})
    assert response.status_code == 500 and response.json() == {'detail': '사람 결정 충돌'}
    assert not engine._live.get((runner, engine._policy().allowed))
    conflict = False
    assert engine.freshness(runner).runner == runner
    conflict = True
    with pytest.raises(ApiError, match='^사람 결정 충돌$'):
        engine.freshness(runner)
    assert not engine._live.get((runner, engine._policy().allowed))


def test_app_has_no_demo_or_compare():
    root = Path(__file__).resolve().parents[1]
    content = (root / 'ui' / 'app.py').read_text(encoding='utf-8')
    assert '시연 모드' not in content and 'compare_page' not in content
    assert not (root / 'ui' / 'compare_page.py').exists()
    assert not (root / 'ui' / 'compare_data.py').exists()


@pytest.fixture
def freshness_engine(engine):
    """Synthetic observation plus a saved draft response, using the real drafter."""
    import hashlib
    import yaml
    from recon.drafter import PROMPT_VERSION, build_draft_context
    from recon.notion_live import fold
    from test_drafter import check, draft
    folder = engine.out_root / 'notion' / 'snapshots' / 'first'
    template = (engine.data_root / 'knowledge' / 'template.md').read_text(encoding='utf-8')
    front = template.split('---')[1]
    (folder / 'template.md').write_text('---' + front + '---\n## Synthetic section\n'
        '| ID | 제목 | 담당 |\n| --- | --- | --- |\n| ON-01 | Old | HR |\n',
        encoding='utf-8', newline='\n')
    meta = dict(observed_at="2000-01-01T00:00:00+09:00", id='sample-policy', kind='policy', title='Synthetic', source='synthetic/policy',
                version='v1', effective_from='2026-09-03', effective_to=None,
                item_ids=[], access_scope='llm_allowed', observed_basis='manifest', observed_precision='second', observed_kind='observed')
    (folder / 'policy.md').write_text('---\n' + yaml.safe_dump(meta) + '---\n'
        'Synthetic policy requires safer setup and training.\n', encoding='utf-8', newline='\n')
    write_snapshot_fixture_manifest((folder / 'manifest.json').parent, {name: {
        'observed_at': '2026-09-03T18:00:00+09:00'} for name in ('onboarding-checklist', 'sample-policy')})
    knowledge = fold(engine._observations())
    policy = knowledge.get('sample-policy')[0]
    template = knowledge.get('onboarding-checklist')[0]
    system, user = build_draft_context(policy, template, as_of=policy.observed_at)
    _, drafter = engine.clients('pipeline')
    model = drafter.client.model
    key = hashlib.sha256(json.dumps([model, PROMPT_VERSION, system, user], ensure_ascii=False).encode('utf-8')).hexdigest()
    response = {'drafts': [draft(op='add', item_id=None, section='Synthetic section', proposed=word,
        check=check(method='new_item', item_id=None, fields={}, keywords=[word]))
        for word in ('training', 'safer setup')]}
    cache = engine.data_root / 'mock' / 'llm_cache'
    cache.mkdir(parents=True)
    (cache / (key + '.json')).write_text(json.dumps(dict(model=model, prompt_version=PROMPT_VERSION,
        response=json.dumps(response))), encoding='utf-8', newline='\n')
    return engine


@pytest.mark.parametrize('runner', ['pipeline', 'baseline'])
def test_real_freshness_retro_two_cases_and_folder_events(freshness_engine, monkeypatch, runner):
    from recon import api_engine
    engine = freshness_engine
    original = api_engine.build_freshness
    routed = []
    def capture(collector, rules, kb, as_of, **kwargs):
        since = datetime(2026, 1, 1, tzinfo=KST)
        routed.extend((case.case_id, [event.ref for event in collector.events(case, since, as_of)])
                      for case in collector.cases(as_of))
        return original(collector, rules, kb, as_of, **kwargs)
    monkeypatch.setattr(api_engine, 'build_freshness', capture)
    before = {p: p.read_bytes() for p in engine.root.rglob('*') if p.is_file()}
    doc = engine.freshness(runner)
    assert doc.runner == runner and len(doc.proposals) == 2
    assert all({r.case_id for r in proposal.retro} == {'synthetic-1', 'synthetic-2'} for proposal in doc.proposals)
    assert routed == [('synthetic-1', ['mail:done']), ('synthetic-2', [])]
    assert engine.health()['runners'][runner]['draft_cache_misses'] == 0
    assert engine.freshness(runner) == doc
    restarted = ApiEngine(root=engine.root, data_root=engine.data_root, out_root=engine.out_root)
    assert restarted.freshness(runner) == doc
    assert {p: p.read_bytes() for p in engine.root.rglob('*') if p.is_file()} == before


def page_app(page):
    testing = pytest.importorskip('streamlit.testing.v1')
    return testing.AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'ui' / page))


def assert_body_filters(app, labels):
    assert not app.exception and not app.error
    assert {item.label for item in app.sidebar.multiselect}.isdisjoint(labels)
    assert labels <= {item.label for item in app.main.multiselect}


def test_status_body_filters_and_person_selection(engine, monkeypatch):
    from ui import api_client
    monkeypatch.setattr(api_client, 'get_runners', engine.runners)
    monkeypatch.setattr(api_client, 'get_status', lambda *args: engine.status('pipeline', '2026-09-03'))
    app = page_app('status_page.py').run(timeout=APP_TEST_TIMEOUT)
    from ui_helpers import select_row
    assert not app.exception and not app.error
    assert app.title[0].value == '온보딩 상태'
    assert not app.sidebar.toggle
    assert {item.label for item in app.sidebar.selectbox} == {'판정기'}
    assert len(app.dataframe[0].value) == 2
    select_row(app, 1)
    assert_body_filters(app, {'상태', '담당', '단계'})
    assert [item.label for item in app.main.toggle] == ['불일치만']
    app.main.toggle[0].set_value(True).run(timeout=APP_TEST_TIMEOUT)
    assert app.title[0].value == '나래 온보딩'
    assert any('조건에 맞는 항목이 없습니다' in item.value for item in app.info)


def test_freshness_body_column_filters_and_intersection(freshness_engine, monkeypatch):
    from recon.output import FreshnessFile
    from ui import api_client
    engine = freshness_engine
    doc = engine.freshness()
    # Different synthetic audiences allow us to observe filtering, including no-retro proposals.
    proposals = [p.model_copy(deep=True) for p in doc.proposals]
    proposals[0].retro = proposals[0].retro[:1]
    proposals[1].retro = proposals[1].retro[1:]
    proposals.append(proposals[1].model_copy(update={'proposal_id': proposals[1].proposal_id.rsplit('/', 2)[0] + '/new-3/add', 'retro': []}, deep=True))
    proposals[-1].target.owner = '가상추가담당'
    doc = FreshnessFile.model_validate(doc.model_dump() | {'proposals': [p.model_dump() for p in proposals],
        'summary': FreshnessFile.summarize(doc.signals, proposals).model_dump()})
    monkeypatch.setattr(api_client, 'get_runners', engine.runners)
    monkeypatch.setattr(api_client, 'get_freshness', lambda *args: doc)
    monkeypatch.setattr(api_client, 'get_status', lambda *args: engine.status('pipeline', '2026-09-03'))
    app = page_app('freshness_page.py').run(timeout=APP_TEST_TIMEOUT)
    assert_body_filters(app, {'반영 확인', '판정', '고칠 사람', '바뀐 규칙', '변경'})
    assert {item.label for item in app.sidebar.selectbox} == {'판정기'}
    assert not any(item.label == '입사자' for item in app.multiselect)
    assert [item.label for item in app.metric] == ['남음', '확인 필요', '반영됨', '소급 확인']
    assert '남음 + 확인 필요' in app.metric[3].proto.help
    assert all(m.proto.placeholder == '전체' for m in app.multiselect)
    assert len(app.dataframe[0].key) < 90
    assert not any(tab.label == '초안 상세' for tab in app.tabs)
    assert not any(item.label == '고칠 곳' for item in app.selectbox)
    assert len(app.dataframe[0].value) == 3
    for label, expected in [
        ('반영 확인', {p.reflection.status for p in doc.proposals}),
        ('판정', {p.judgement for p in doc.proposals}),
        ('고칠 사람', {p.target.owner for p in doc.proposals}),
        ('바뀐 규칙', {p.source.doc_id for p in doc.proposals}),
        ('변경', {'추가'}),
    ]:
        assert set(next(item for item in app.multiselect if item.label == label).options) == expected
    summary_values = [item.value for item in app.metric]
    next(item for item in app.toggle if item.label == '소급 대상 있음').set_value(True).run()
    assert len(app.dataframe[0].value) == 2
    next(item for item in app.multiselect if item.label == '고칠 사람').set_value(['가상추가담당']).run()
    assert not app.exception and any('조건에 맞는 곳이 없습니다' in item.value for item in app.info)
    next(item for item in app.multiselect if item.label == '고칠 사람').set_value([]).run()
    next(item for item in app.toggle if item.label == '소급 대상 있음').set_value(False).run()
    assert len(app.dataframe[0].value) == 3
    headline_count = len(app.subheader)
    app.session_state[app.dataframe[0].key] = {'selection': {'rows': [0], 'columns': [], 'cells': []}}
    app.run()
    assert not app.exception and len(app.subheader) == headline_count + 1
    assert [item.value for item in app.metric] == summary_values
    assert any('고칠 사람:' in item.value for item in app.caption)
    next(item for item in app.multiselect if item.label == '고칠 사람').set_value(['가상추가담당']).run()
    assert len(app.subheader) == headline_count


@pytest.mark.parametrize('page', ['status_page.py', 'freshness_page.py'])
def test_file_mode_keeps_sidebar_selection_with_synthetic_files(freshness_engine, monkeypatch, page):
    from ui import api_client, viewer_data, freshness_data
    engine = freshness_engine
    folder = engine.root / 'viewer-results'
    folder.mkdir()
    status = engine.status('pipeline', '2026-09-03')
    fresh = engine.freshness()
    status_path = folder / 'status.json'
    fresh_path = folder / 'freshness.json'
    status_path.write_text(status.model_dump_json(), encoding='utf-8', newline='\n')
    fresh_path.write_text(fresh.model_dump_json(), encoding='utf-8', newline='\n')
    def forbidden(*args, **kwargs):
        pytest.fail('file mode called API')
    monkeypatch.setattr(api_client, 'get_runners', forbidden)
    monkeypatch.setattr(api_client, 'get_status', forbidden)
    monkeypatch.setattr(api_client, 'get_freshness', forbidden)
    # Keep the actual loaders and their path checks, supplying explicit temporary allowed roots.
    load_status = viewer_data.load
    load_fresh = freshness_data.load_source
    monkeypatch.setattr(viewer_data, 'available_files', lambda: [status_path])
    monkeypatch.setattr(viewer_data, 'load', lambda path: load_status(path, allowed=(folder,)))
    monkeypatch.setattr(freshness_data, 'available_sources', lambda: [fresh_path])
    monkeypatch.setattr(freshness_data, 'load_source', lambda path: load_fresh(path, allowed=(folder,)))
    app = page_app(page)
    app.session_state['data_source'] = '파일'
    app.run(timeout=APP_TEST_TIMEOUT)
    assert not app.exception and not app.error
    expected = '파일' if page == 'status_page.py' else '결과'
    assert [item.label for item in app.sidebar.selectbox] == [expected]
    assert '파일 결과' in [item.value for item in app.caption]
    assert not app.sidebar.multiselect


@pytest.mark.parametrize('failure', ['duplicate', 'missing'])
def test_combined_freshness_rejects_bad_input_without_partial_cache(freshness_engine, failure):
    engine = freshness_engine
    path = engine.data_root / 'mock_normal_notion' / 'cases.json'
    if failure == 'missing':
        path.unlink()
    else:
        path.write_text((engine.data_root / 'mock_notion' / 'cases.json').read_text(encoding='utf-8'),
                        encoding='utf-8', newline='\n')
    with pytest.raises(ApiError) as error:
        engine.freshness()
    assert error.value.status_code == (503 if failure == 'missing' else 500)
    assert not engine._live.get(('pipeline', engine._policy().allowed))


def test_concurrent_runners_keep_separate_status_and_freshness(freshness_engine):
    from concurrent.futures import ThreadPoolExecutor
    engine = freshness_engine
    tasks = [(kind, runner) for kind in ('status', 'freshness') for runner in ('pipeline', 'baseline')]
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = [pool.submit(getattr(engine, kind), runner, '2026-09-03') for kind, runner in tasks]
        results = [future.result(timeout=10) for future in pending]
    assert [doc.runner for doc in results] == ['pipeline', 'baseline', 'pipeline', 'baseline']
    assert all(len(doc.cases) == 2 for doc in results[:2])
    assert all(len(doc.proposals) == 2 for doc in results[2:])


@pytest.mark.parametrize('changed', [
    {'by': '다른 담당자'}, {'at': '2026-09-03T10:00:00+09:00'},
    {'ref': 'synthetic:other-reference'}, {'note': '다른 합성 메모'},
    {'by': '다른 담당자', 'at': '2026-09-03T10:00:00+09:00',
     'ref': 'synthetic:other-reference', 'note': '다른 합성 메모'},
])
def test_review_same_decision_keeps_first_record_despite_metadata(engine, changed):
    from recon.output import Decision
    first = decision()
    put_decisions(engine, 'mock_notion', [first])
    put_decisions(engine, 'mock_normal_notion', [first | changed])
    at = datetime(2026, 9, 3, 18, tzinfo=KST)
    for runner in ('pipeline', 'baseline'):
        assert engine._decisions(runner, at) == {first['proposal_id']: Decision.model_validate(first)}


def test_review_conflict_has_dedicated_error(engine, monkeypatch):
    from recon import api_engine
    from recon.output import Decision
    first = Decision.model_validate(decision())
    different = first.model_copy(update={'decision': 'synthetic-other-decision'})
    monkeypatch.setattr(api_engine, 'load_decisions', lambda path, as_of: {
        first.proposal_id: first if path.parent.name == 'mock_notion' else different})
    with pytest.raises(ApiError) as error:
        engine._decisions('pipeline', datetime(2026, 9, 3, 18, tzinfo=KST))
    assert isinstance(error.value, api_engine.DecisionConflictError)
    assert error.value.status_code == 500 and error.value.detail == '사람 결정 충돌'


def test_review_conflict_cache_cleanup_does_not_depend_on_message(freshness_engine, monkeypatch):
    from recon import api_engine
    engine = freshness_engine
    engine.freshness()
    assert engine._live['pipeline', engine._policy().allowed]
    error = api_engine.DecisionConflictError()
    error.detail = '합성 변경 문구'
    def fail(*args):
        raise error
    monkeypatch.setattr(engine, '_live_freshness', fail)
    with pytest.raises(ApiError):
        engine.freshness()
    assert not engine._live.get(('pipeline', engine._policy().allowed))


@pytest.mark.parametrize('page', ['status_page.py', 'freshness_page.py'])
def test_review_versions_below_title_and_only_request_widgets_in_sidebar(freshness_engine, monkeypatch, page):
    from ui import api_client
    engine = freshness_engine
    monkeypatch.setattr(api_client, 'get_runners', engine.runners)
    monkeypatch.setattr(api_client, 'get_status', lambda *args: engine.status('pipeline', '2026-09-03'))
    monkeypatch.setattr(api_client, 'get_freshness', lambda *args: engine.freshness())
    testing = pytest.importorskip('streamlit.testing.v1')
    path = Path(__file__).resolve().parents[1] / 'ui' / page
    app = testing.AppTest.from_string(
        "import runpy\nimport streamlit as st\nfrom ui.api_client import select_source\n"
        "with st.sidebar:\n    select_source(st)\n"
        f"runpy.run_path({str(path)!r})\n").run(timeout=APP_TEST_TIMEOUT)
    assert not app.exception and not app.error
    assert [item.label for item in app.sidebar.radio] == ['데이터 출처']
    assert [item.label for item in app.sidebar.selectbox] == ['판정기']
    assert not app.sidebar.select_slider
    assert any(item.label == '◀' for item in app.sidebar.button)
    assert any(item.label == '▶' for item in app.sidebar.button)
    assert any(item.value.startswith('선택:') for item in app.sidebar.caption)
    assert not app.sidebar.multiselect and not app.sidebar.toggle
    sidebar_captions = [item.value for item in app.sidebar.caption]
    assert 'API 결과' in sidebar_captions
    assert not any(value.startswith(('지식:', '규칙 · 양식:')) for value in sidebar_captions)
    nodes = [item for item in app.main if item.type in ('title', 'caption')]
    title = next(i for i, item in enumerate(nodes) if item.type == 'title')
    prefixes = ('규칙 · 양식:',) if page == 'status_page.py' else ('지식:', '규칙 · 양식:')
    for prefix in prefixes:
        assert next(i for i, item in enumerate(nodes) if item.type == 'caption' and item.value.startswith(prefix)) > title


def test_freshness_filters_match_columns_without_mutating(freshness_engine):
    from ui.freshness_data import filter_proposals
    proposals = freshness_engine.freshness().proposals
    before = [p.model_dump() for p in proposals]
    first = proposals[0]
    for keyword, value in [('owners', first.target.owner), ('sources', first.source.doc_id), ('ops', first.op)]:
        assert first in filter_proposals(proposals, **{keyword: [value]})
        assert filter_proposals(proposals, **{keyword: ['absent']}) == []
    assert filter_proposals(proposals, owners=[first.target.owner], sources=['absent']) == []
    assert filter_proposals(proposals, only_retro=True) == [p for p in proposals if p.retro]
    assert [p.model_dump() for p in proposals] == before
