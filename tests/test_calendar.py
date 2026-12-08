"""E8-34 AC-13~17: 합성 날짜/응답만 사용하는 공용 달력 검증."""
from datetime import date
from pathlib import Path

import pytest

from ui_helpers import APP_TEST_TIMEOUT

from ui import api_client


SCRIPT = '''
import streamlit as st
from datetime import date
from ui.calendar import choose_day
with st.sidebar:
    day = choose_day(st, [date.fromisoformat(d) for d in st.session_state['dates']],
                     key='test_calendar', snapshots=[date.fromisoformat(d) for d in st.session_state['snapshots']])
st.write(day.isoformat())
'''


def button(app, day):
    return next(b for b in app.sidebar.button if b.help == day)


def calendar_app(dates, snapshots=()):
    testing = pytest.importorskip('streamlit.testing.v1')
    app = testing.AppTest.from_string(SCRIPT)
    app.session_state['dates'] = dates
    app.session_state['snapshots'] = snapshots
    return app.run(timeout=APP_TEST_TIMEOUT)


def test_calendar_latest_click_and_disabled_dates(no_external_network):
    app = calendar_app(['2026-09-01', '2026-10-02', '2026-10-04'])
    assert not app.exception
    assert '2026년 10월' in [m.value for m in app.sidebar.markdown]
    assert app.main.markdown[0].value == '2026-10-04'
    assert button(app, '2026-10-04').proto.type == 'primary'
    assert button(app, '2026-10-03').disabled
    assert not button(app, '2026-10-02').disabled
    button(app, '2026-10-02').click().run()
    assert app.main.markdown[0].value == '2026-10-02'
    assert button(app, '2026-10-02').proto.type == 'primary'
    assert not app.query_params
    assert [m.value for m in app.sidebar.markdown if m.value in ('월', '화', '수', '목', '금', '토', '일')] == [
        '월', '화', '수', '목', '금', '토', '일']


def test_month_boundaries_and_selection_persists(no_external_network):
    app = calendar_app(['2025-12-31', '2026-01-02'])
    assert app.sidebar.button[-1]  # 달력 자체가 표시됨
    assert next(b for b in app.sidebar.button if b.label == '▶').disabled
    next(b for b in app.sidebar.button if b.label == '◀').click().run()
    assert '2025년 12월' in [m.value for m in app.sidebar.markdown]
    assert next(b for b in app.sidebar.button if b.label == '◀').disabled
    assert app.main.markdown[0].value == '2026-01-02'
    button(app, '2025-12-31').click().run()
    assert app.main.markdown[0].value == '2025-12-31'
    next(b for b in app.sidebar.button if b.label == '▶').click().run()
    assert app.main.markdown[0].value == '2025-12-31'
    app.session_state['dates'] = ['2026-03-03', '2026-03-06']
    app.run()
    assert app.main.markdown[0].value == '2026-03-06'
    assert '2026년 3월' in [m.value for m in app.sidebar.markdown]


def test_single_day_leap_day_and_snapshot_dots(no_external_network):
    app = calendar_app(['2024-02-29'], ['2024-02-29'])
    assert not app.exception
    assert button(app, '2024-02-29').label == '29 ·'
    assert button(app, '2024-02-28').disabled
    assert next(b for b in app.sidebar.button if b.label == '◀').disabled
    assert next(b for b in app.sidebar.button if b.label == '▶').disabled
    assert button(app, '2024-02-29').proto.type == 'primary'


@pytest.mark.parametrize('page', ['status_page.py', 'freshness_page.py'])
def test_api_pages_calendar_dates_snapshot_gap_and_runner_reset(monkeypatch, no_external_network, page):
    from recon.output import FreshnessFile, StatusFile
    testing = pytest.importorskip('streamlit.testing.v1')
    runners = [dict(name=name, available=True, dates=days, snapshot_dates=snapshots,
                    **{'from': days[0], 'to': days[-1]}) for name, days, snapshots in [
        ('pipeline', ['2026-09-01', '2026-09-02', '2026-09-03'], ['2026-09-01', '2026-09-03']),
        ('baseline', ['2026-10-01', '2026-10-02'], ['2026-10-01'])]]
    calls = []
    def status(runner, day):
        return StatusFile(schema_version='1.0', as_of=f'{day}T15:30:00+09:00', runner=runner,
                          rules_version='synthetic', cases=[])
    def freshness(runner, day):
        calls.append((runner, day))
        snapshots = next(r['snapshot_dates'] for r in runners if r['name'] == runner)
        observed = max(d for d in snapshots if d <= day.isoformat())
        return FreshnessFile(schema_version='1.0', as_of=f'{observed}T15:30:00+09:00', runner=runner,
            rules_version='synthetic', knowledge_version='synthetic', signals=[], proposals=[],
            summary=FreshnessFile.summarize([], []))
    monkeypatch.setattr(api_client, 'get_runners', lambda: runners)
    monkeypatch.setattr(api_client, 'get_status', status)
    monkeypatch.setattr(api_client, 'get_freshness', freshness)
    app = testing.AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'ui' / page)).run()
    assert not app.exception and not app.error
    assert not app.select_slider and not app.segmented_control
    assert button(app, '2026-09-04').disabled
    button(app, '2026-09-02').click().run()
    assert not app.exception and not app.error
    if page == 'freshness_page.py':
        assert button(app, '2026-09-01').label == '1 ·'
        assert button(app, '2026-09-02').label == '2'
        assert calls[-1] == ('pipeline', date(2026, 9, 2))
        assert any('09-01' in m.value and '15:30' in m.value for m in app.subheader)
        assert button(app, '2026-09-02').proto.type == 'primary'
    next(s for s in app.selectbox if s.label == '판정기').select('baseline').run()
    assert not app.exception and not app.error
    assert button(app, '2026-10-01' if page == 'freshness_page.py' else '2026-10-02').proto.type == 'primary'
    assert '2026년 10월' in [m.value for m in app.sidebar.markdown]
    if page == 'freshness_page.py':
        assert calls[-1] == ('baseline', date(2026, 10, 1))


@pytest.mark.parametrize('page', ['status_page.py', 'freshness_page.py'])
@pytest.mark.parametrize('count', [1, 3, 8])
def test_file_pages_always_use_calendar(tmp_path, monkeypatch, no_external_network, page, count):
    from datetime import timedelta
    from recon.output import FreshnessFile, StatusFile
    from ui import viewer_data, freshness_data
    testing = pytest.importorskip('streamlit.testing.v1')
    days = [date(2026, 9, 1) + timedelta(days=i) for i in range(count)]
    statuses = {d: StatusFile(schema_version='1.0', as_of=f'{d}T18:00:00+09:00', runner='sample',
                             rules_version='synthetic', cases=[]) for d in days}
    fresh = {d: FreshnessFile(schema_version='1.0', as_of=f'{d}T18:00:00+09:00', runner='sample',
        rules_version='synthetic', knowledge_version='synthetic', signals=[], proposals=[],
        summary=FreshnessFile.summarize([], [])) for d in days}
    path = tmp_path / 'synthetic.json'
    path.write_text('{}\n', encoding='utf-8', newline='\n')
    monkeypatch.setattr(viewer_data, 'available_files', lambda: [path])
    monkeypatch.setattr(viewer_data, 'load', lambda _: viewer_data.Source('bundle', path, statuses))
    monkeypatch.setattr(freshness_data, 'available_sources', lambda: [path])
    monkeypatch.setattr(freshness_data, 'load_source', lambda _: freshness_data.FreshnessSource(path, fresh, {}))
    def forbidden(*args, **kwargs):
        pytest.fail('file mode called API')
    monkeypatch.setattr(api_client, 'get_runners', forbidden)
    monkeypatch.setattr(api_client, 'get_status', forbidden)
    monkeypatch.setattr(api_client, 'get_freshness', forbidden)
    app = testing.AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'ui' / page))
    app.session_state['data_source'] = '파일'
    app.run()
    assert not app.exception and not app.error
    assert not app.select_slider and not app.segmented_control
    assert button(app, days[-1].isoformat()).proto.type == 'primary'
    button(app, days[0].isoformat()).click().run()
    assert not app.exception and not app.error
    assert button(app, days[0].isoformat()).proto.type == 'primary'
    assert not app.query_params
    if page == 'freshness_page.py':
        assert any('09-01' in s.value and '18:00' in s.value for s in app.subheader)


def test_snapshot_range_is_independent_of_onboarding_dates(monkeypatch, no_external_network):
    testing = pytest.importorskip('streamlit.testing.v1')
    monkeypatch.setattr(api_client, 'get_runners', lambda: [dict(name='pipeline', available=True,
        dates=['2026-11-23'], snapshot_dates=['2026-12-03', '2026-12-05'],
        **{'from': '2026-11-23', 'to': '2026-11-23'})])
    app = testing.AppTest.from_string('''
import streamlit as st
from ui.api_client import choose_request
with st.sidebar:
    runner, day = choose_request(st, freshness=True)
st.write(day.isoformat())
''').run()
    assert not app.exception
    assert app.main.markdown[0].value == '2026-12-05'
    assert button(app, '2026-12-03').label == '3 ·'
    assert not button(app, '2026-12-04').disabled
    assert button(app, '2026-12-02').disabled and button(app, '2026-12-06').disabled
    button(app, '2026-12-04').click().run()
    assert app.main.markdown[0].value == '2026-12-04'


def test_calendar_compact_style_is_scoped_and_outside_month_has_no_buttons(no_external_network):
    app = calendar_app(['2026-10-04'])
    css = next(m.value for m in app.sidebar.markdown if '<style>' in m.value)
    assert '.st-key-calendar-' in css and 'padding:' in css and 'font-size:' in css
    assert 'white-space: nowrap' in css
    # 2차 실화면 확인: button은 stButton의 직계 자식이 아니다.
    assert '[data-testid="stButton"] button' in css
    assert '[data-testid="stButton"] > button' not in css
    # 날짜 그리드만 대상으로 삼아 월 이동 버튼의 기본 폭/여백을 보존한다.
    import re
    selectors = re.findall(r'([^{}]+)\{', css.replace('<style>', '').replace('</style>', ''))
    assert all(re.match(r'\s*\.st-key-calendar-[0-9a-f]{12}-days ', selector) for selector in selectors)
    day_buttons = [b for b in app.sidebar.button if b.help]
    assert len(day_buttons) == 31
    assert all(b.label.strip() for b in day_buttons)
    assert not any(b.help.startswith(('2026-09-', '2026-11-')) for b in day_buttons)


def test_date_buttons_stretch_without_changing_month_buttons(monkeypatch, no_external_network):
    pytest.importorskip('streamlit')
    from streamlit.delta_generator import DeltaGenerator
    original = DeltaGenerator.button
    calls = []
    def record_button(widget, *args, **kwargs):
        calls.append((kwargs.get('key', ''), kwargs.get('width', 'content')))
        return original(widget, *args, **kwargs)
    monkeypatch.setattr(DeltaGenerator, 'button', record_button)
    app = calendar_app(['2026-10-04'])
    assert not app.exception
    dates = [width for key, width in calls if ':date:' in key]
    navigation = [width for key, width in calls if key.endswith((':previous', ':next'))]
    assert len(dates) == 31 and all(width == 'stretch' for width in dates)
    assert navigation == ['content', 'content']
