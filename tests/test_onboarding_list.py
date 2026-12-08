"""E8-34: 합성 응답만 사용하는 목록 · 계약 회귀 검증."""
from pathlib import Path

import pytest

from recon import pipeline
from recon.models import Case
from recon.output import CaseStatus, StatusFile
from test_pipeline import SyntheticCollector, make_case, make_event, make_rules, stamp
from ui import api_client, viewer_data
from ui_helpers import APP_TEST_TIMEOUT, select_row


@pytest.mark.parametrize('department', [None, '', '가상개발팀'])
def test_department_roundtrip_preserves_judgment(department):
    case = make_case(department=department)
    result = pipeline.run(SyntheticCollector(cases=[case], events=[make_event()]), make_rules(), stamp())
    plain = pipeline.run(SyntheticCollector(events=[make_event()]), make_rules(), stamp())
    assert case.department == department
    assert Case.model_validate_json(case.model_dump_json()).department == department
    assert result.cases[0].department == department
    assert CaseStatus.model_validate_json(result.cases[0].model_dump_json()).department == department
    assert result.cases[0].model_dump(exclude={'department'}) == plain.cases[0].model_dump(exclude={'department'})
    assert make_case().department is None
    assert CaseStatus.model_validate(plain.cases[0].model_dump(exclude={'department'})).department is None


def test_case_rows_and_filters_use_response_values():
    doc = status_doc()
    rows = viewer_data.case_rows(doc.cases)
    assert rows[0]['부서'] == '가상개발팀' and rows[1]['부서'] == '—'
    assert rows[0]['지연'] == doc.cases[0].summary.status['지연']
    assert rows[0]['체크 제안'] == doc.cases[0].summary.mismatch['체크 제안']
    assert viewer_data.filter_cases(doc.cases, name='나래') == doc.cases[1:]
    assert viewer_data.filter_cases(doc.cases, departments=['가상개발팀']) == doc.cases[:1]
    assert viewer_data.filter_cases(doc.cases, delayed=True) == doc.cases[1:]
    assert viewer_data.filter_cases(doc.cases, mismatch=True) == doc.cases[:1]
    assert viewer_data.filter_cases(doc.cases, delayed=True, mismatch=True) == []


def status_doc():
    first = pipeline.run(SyntheticCollector(cases=[make_case(department='가상개발팀')],
                        events=[make_event()]), make_rules(), stamp(7))
    second = pipeline.run(SyntheticCollector(cases=[make_case('synthetic-2', name='나래')]),
                          make_rules(), stamp(7))
    return StatusFile.model_validate(first.model_dump() | {'cases': first.cases + second.cases})


@pytest.fixture
def app(monkeypatch, no_external_network):
    testing = pytest.importorskip('streamlit.testing.v1')
    monkeypatch.setattr(api_client, 'get_runners', lambda: [dict(name='pipeline', available=True,
        dates=['2026-09-07'], snapshot_dates=['2026-09-07'], **{'from': '2026-09-07', 'to': '2026-09-07'})])
    monkeypatch.setattr(api_client, 'get_status', lambda *args: status_doc())
    return testing.AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'ui/status_page.py'))




def test_list_navigation_filters_and_missing_id(app):
    app.run(timeout=APP_TEST_TIMEOUT)
    assert not app.exception
    assert app.title[0].value == '온보딩 상태'
    assert [m.value for m in app.metric] == ['2명']
    assert list(app.dataframe[0].value.columns) == ['이름', '부서', '입사일', '지연', '진행 중', '체크 제안', '근거 확인', '날짜 차이', '막힘 신호',
        '완료', '늦게 완료', '예정', '해당 없음', '양식']
    assert {s.label for s in app.sidebar.selectbox} == {'판정기'}
    assert not any(s.label == '입사자' for s in app.selectbox)
    next(s for s in app.multiselect if s.label == '부서').set_value(['가상개발팀']).run()
    assert len(app.dataframe[0].value) == 1
    select_row(app)
    assert not app.exception and app.query_params['case'] == 'synthetic-1'
    assert app.title[0].value == '가온 온보딩'
    assert {s.label for s in app.multiselect} == {'상태', '담당', '단계'}
    assert not any(s.label == '항목' for s in app.selectbox)
    next(b for b in app.button if b.label == '← 목록으로').click().run()
    assert 'case' not in app.query_params and app.title[0].value == '온보딩 상태'
    app.query_params['case'] = 'missing'
    app.run()
    assert app.title[0].value == '온보딩 상태' and app.info
    app.query_params['case'] = 'synthetic-2'
    app.run()
    assert app.title[0].value == '나래 온보딩'
    app.query_params.clear()  # 브라우저가 이전 주소로 돌아오는 경우
    app.run()
    assert app.title[0].value == '온보딩 상태'


def test_department_schema_and_sample():
    import json
    root = Path(__file__).resolve().parents[1]
    for filename in ('status.schema.json', 'bundle.schema.json'):
        schema = json.loads((root / 'schemas' / filename).read_text(encoding='utf-8'))
        case = schema['$defs']['CaseStatus']
        assert case['properties']['department'] == {
            'anyOf': [{'type': 'string'}, {'type': 'null'}], 'default': None, 'title': 'Department'}
        assert 'department' not in case['required']
    sample = StatusFile.model_validate_json((root / 'docs/samples/status.sample.json').read_text(encoding='utf-8'))
    assert sample.cases[0].department is None
    assert 'department' in json.loads((root / 'docs/samples/status.sample.json').read_text(encoding='utf-8'))['cases'][0]


def test_item_row_opens_evidence_and_history(app):
    app.query_params['case'] = 'synthetic-1'
    app.run()
    assert not app.subheader
    app.session_state[app.dataframe[0].key] = {'selection': {'rows': [0], 'columns': [], 'cells': []}}
    app.run()
    assert not app.exception and app.subheader[0].value.startswith('ON-01')
    assert any(item.value == '**근거**' for item in app.markdown)
    assert any(item.value == '**상태가 바뀐 날**' for item in app.markdown)
    assert len(app.dataframe) == 3
    next(s for s in app.multiselect if s.label == '상태').set_value(['완료']).run()
    assert not app.subheader  # 필터 변경 시 이전 행의 상세가 남지 않는다


def test_list_search_toggles_empty_and_blank_department(app, monkeypatch):
    doc = status_doc()
    doc.cases[1].department = '   '
    monkeypatch.setattr(api_client, 'get_status', lambda *args: doc)
    app.run()
    assert app.dataframe[0].value.iloc[1]['부서'] == '—'
    assert app.multiselect[0].options == ['가상개발팀']
    app.toggle[0].set_value(True).run()
    assert app.dataframe[0].value['이름'].tolist() == ['나래']
    app.toggle[1].set_value(True).run()
    assert not app.dataframe and app.info
    app.toggle[0].set_value(False).run()
    assert app.dataframe[0].value['이름'].tolist() == ['가온']
    app.toggle[1].set_value(False).run()
    app.text_input[0].set_value('나래').run()
    assert app.dataframe[0].value['이름'].tolist() == ['나래']
    monkeypatch.setattr(api_client, 'get_status', lambda *args: doc.model_copy(update={'cases': []}))
    app.run()
    assert not app.exception and app.title[0].value == '온보딩 상태'
    assert app.metric[0].value == '0명'


def test_review_detail_columns_hint_placeholders_and_short_key(app):
    app.query_params['case'] = 'synthetic-1'
    app.run()
    columns = list(app.dataframe[0].value.columns)
    assert columns[:8] == ['항목', '이름', '상태', '체크박스', '불일치', '기한', '단계', '담당']
    assert columns[-1] == '경로'
    assert any('행을 누르면 근거 · 이력이 아래에 열립니다' in c.value for c in app.caption)
    assert all(m.proto.placeholder == '전체' for m in app.multiselect)
    assert len(app.dataframe[0].key) < 90


def test_review_empty_department_filter_is_hidden_and_summary_kept(app, monkeypatch):
    doc = status_doc()
    for case in doc.cases:
        case.department = None
    monkeypatch.setattr(api_client, 'get_status', lambda *args: doc)
    app.run()
    assert not any(m.label == '부서' for m in app.multiselect)
    assert app.metric[0].label == '온보딩 중' and app.metric[0].value == '2명'
    assert len(app.dataframe[0].key) < 90
    assert 'synthetic' not in app.dataframe[0].key
