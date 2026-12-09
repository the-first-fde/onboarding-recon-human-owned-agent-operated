"""E8-28: synthetic inputs only; no SDK process or network."""

import asyncio
import json
import sys
from datetime import date
from types import SimpleNamespace

import pytest

from eval import notion_status_parity as p

IDS = tuple(f'{n:08d}-1111-4111-8111-111111111111' for n in range(1, 6))


@pytest.fixture(autouse=True)
def accepted_mcp_context_exception(monkeypatch):
    """Exercise existing synthetic SDK fixtures under explicit exception only."""
    monkeypatch.setenv("RECON_MCP_CONTEXT_EXCEPTION", "accepted")

def allow():
    return p.ParityAllowlist(employees_source_id=IDS[0], requests_source_id=IDS[1], cases=(
        p.ParityCase(name='가상하나', page_id=IDS[2], mock='primary'),
        p.ParityCase(name='가상둘', page_id=IDS[3], mock='normal'),
    ))


def query(rows):
    return {'results': rows, 'has_more': False}


def fetch(body):
    return {'text': '<content>\n' + body + '\n</content>'}


TOOL_LABELS = (
    '구글 워크스페이스 2단계 인증 설정', '메일 서명 설정', '초대된 구글 챗 스페이스 확인',
    '프로필 사진 등록', '화상회의 배경 설정', '가상 오피스 초대 메일 확인',
)


def page_body(goal='합성 목표'):
    return ('## 7-1. 계정 설정\n' + '\n'.join('- [x] ' + label + (' (합성 부연)' if index == 1 else '')
            for index, label in enumerate(TOOL_LABELS[:3])) + '\n## 7-2. 업무 환경\n'
            + '\n'.join('- [x] ' + label for label in TOOL_LABELS[3:])
            + '\n## 7-3. 기타\n- [x] 사내 규정 읽기: 근태 · 휴가 · 복리후생 (합성)'
            + '\n- [ ] 건강보험 피부양자 등록 여부 확인'
            + '\n## 8. 첫 30 · 60 · 90일\n| 기간 | 목표 | 확인 |\n| --- | --- | --- |'
            + f'\n| 첫 30일 | {goal} | 합성 확인 |\n| 첫 60일 | PRIVATE BODY | |')


def page():
    return fetch(page_body())


@pytest.fixture
def out(tmp_path, monkeypatch):
    from eval import equivalence, kms_security_page
    monkeypatch.setattr(equivalence, '_checkout_roots', lambda: (tmp_path,))
    monkeypatch.setattr(kms_security_page, 'OUT_ROOT', tmp_path / 'out')
    return tmp_path / 'out' / 'run'


def test_allowlist_is_frozen_unique_and_uuid_checked():
    a = allow()
    with pytest.raises(ValueError):
        a.employees_source_id = IDS[4]
    for changes in ({'requests_source_id': IDS[0]}, {'employees_source_id': 'PRIVATE'},
                    {'cases': (a.cases[0], a.cases[0])}):
        with pytest.raises(ValueError):
            p.ParityAllowlist.model_validate(a.model_dump() | changes)


@pytest.mark.parametrize(('field', 'value', 'code'), [
    ('리더', 'PRIVATE', 'person_property_present'),
    ('버디', ['PRIVATE'], 'person_property_present'),
    ('개인 이메일', 'PRIVATE', 'personal_field_present'),
    ('연락처', 'PRIVATE', 'personal_field_present'),
    ('새로운 칸', 'PRIVATE', 'unknown_property'),
])
def test_fail_closed_and_sanitized(field, value, code):
    with pytest.raises(p.ParityReadError) as error:
        p.extract_rows(query([{'이름': '가상하나', field: value}]), 'employees')
    assert str(error.value) == code
    assert error.value.code == code


def test_dropped_values_never_survive_extraction():
    result = p.extract_rows(query([{'이름': '가상하나', '직무': '합성 직무',
                                  '특이 사항': {'PRIVATE': 'SECRET'}, '입사 경로': 'SECRET'}]), 'employees')
    assert result['가상하나']['직무'].value == '합성 직무'
    assert 'SECRET' not in repr(result)
    with pytest.raises(p.ParityReadError, match='personal_field_present'):
        p.extract_rows(query([{'사용자': '가상하나', '신청 계정(ID)': 'SECRET'}]), 'requests')


def test_page_extracts_only_fixed_states_and_presence():
    result = p.extract_page(page())
    assert result['업무 도구'].value is True
    assert result['첫 주 목표'].value is True
    assert result['건강보험 피부양자'].value is False
    assert 'PRIVATE' not in repr(result) and '합성 목표' not in repr(result)
    result = p.extract_page(fetch('## 8. 첫 30 · 60 · 90일\n| 기간 | 목표 |\n| 첫 30일 | |\n- [x] 업무 도구 세팅 변경됨'))
    assert result['업무 도구'].code == 'checkbox_unmatched'
    assert result['첫 주 목표'].value is False
    assert p.extract_page(fetch('- [x] 사내 규정 읽기: 근태 · 휴가 · 복리후생\n- [ ] 사내 규정 읽기: 근태 · 휴가 · 복리후생'))['규정 읽기'].code == 'checkbox_unmatched'


def write_events(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'events.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def event(title, text, ts='2026-11-23T12:00:00+09:00', **kw):
    return dict(channel='notion', title=title, text=text, ts=ts, **kw)


def test_mock_last_values_kst_order_channel_presence_and_no_truth(tmp_path, out):
    rows = [event('입사자DB.직무', None), event('계정·장비요청DB.진행현황', '처리완료'),
            event('계정·장비요청DB.진행현황', '진행 중', '2026-11-22T12:00:00+09:00'),
            event('계정·장비요청DB.진행현황', '미래', '2026-11-23T15:00:00.000001+00:00'),
            event('다른님 온보딩 페이지.규정 읽기', 'PRIVATE'),
            event('가상하나님 온보딩 페이지.첫 주 목표', None)]
    write_events(tmp_path, rows)
    # If opened, these invalid files fail immediately.
    (tmp_path / 'labels.jsonl').write_text('FORBIDDEN', encoding='utf-8')
    values = p.mock_last_values(tmp_path, '가상하나', date(2026, 11, 23))
    assert values['입사자DB.직무'].present and values['입사자DB.직무'].value is None
    assert values['계정·장비요청DB.진행현황'].value == '처리완료'
    assert '다른님 온보딩 페이지.규정 읽기' not in values
    assert values['가상하나님 온보딩 페이지.첫 주 목표'].present


def test_compare_four_outcomes_and_fixed_allowed_differences():
    notion = {'직무': p.NotionValue('합성 직무'), '소속': p.NotionValue('합성 팀'),
              '리더': p.NotionValue(None), '버디': p.NotionValue(None)}
    mock = {'직무': p.MockValue('합성 직무'), '소속': p.MockValue('다른 팀'),
            '리더': p.MockValue(None), '버디': p.MockValue(None, present=False)}
    result = {r.field: r for r in p.compare(notion, mock)}
    assert result['직무'].verdict == 'equal'
    assert result['소속'].verdict == 'different'
    assert result['리더'].verdict == 'allowed_difference' and result['리더'].code
    assert result['버디'].verdict == 'not_comparable'


@pytest.mark.parametrize(('tool', 'args'), [
    ('Bash', {}), (p.FETCH_TOOL, {'id': IDS[4]}),
    (p.QUERY_TOOL, {'data': {'data_source_url': 'collection://' + IDS[4]}}),
    (p.FETCH_TOOL, {'id': IDS[2], 'extra': True}),
])
def test_guard_denies_before_query(tool, args):
    s = p.ParitySession(allow())
    s.tool_exposure_verified = True
    answer = asyncio.run(s.guard_tool({'tool_name': tool, 'tool_input': args}))
    assert answer['hookSpecificOutput']['permissionDecision'] == 'deny'
    assert 'PRIVATE' not in str(s.error)


def test_session_requires_verified_exposure_and_pretool_pairing():
    s = p.ParitySession(allow())
    args = p.query_arguments(IDS[0])
    assert asyncio.run(s.guard_tool({'tool_name': p.QUERY_TOOL, 'tool_input': args}))['hookSpecificOutput']['permissionDecision'] == 'deny'
    s = p.ParitySession(allow())
    asyncio.run(s.capture({'tool_name': p.QUERY_TOOL, 'tool_input': args, 'tool_response': json.dumps(query([]))}))
    assert s.error is not None


def install_sdk(monkeypatch, *, fail=False, exposure=None, person=False, invalid=False):
    state = SimpleNamespace(calls=[], options=[], starts=0, turns=0)
    class Result(SimpleNamespace):
        pass
    class System(SimpleNamespace):
        pass
    class Client:
        def __init__(self, options):
            self.options = options
            self.pending = None
            self.turns = 0
            state.options.append(options)
        async def __aenter__(self):
            state.starts += 1
            if fail:
                raise RuntimeError('SECRET AUTHENTICATION')
            return self
        async def __aexit__(self, *args):
            pass
        async def get_mcp_status(self):
            return {'mcpServers': [{'name': 'notion', 'status': 'connected', 'tools': [
                {'name': t.removeprefix('mcp__notion__')} for t in (p.QUERY_TOOL, p.FETCH_TOOL, 'mcp__notion__notion-search')]}]}
        async def query(self, prompt):
            # Each tool request and its final response consume two turns.
            self.turns += 2
            state.turns = self.turns
            if self.turns > self.options.max_turns:
                raise RuntimeError('synthetic_turn_limit')
            self.pending = prompt
        async def receive_response(self):
            yield System(subtype='init', data={'tools': exposure or [p.QUERY_TOOL, p.FETCH_TOOL]})
            # The fake honors denial before accessing any response.
            for line in self.pending.splitlines():
                _, tool, arguments = line.split(' ', 2)
                args = json.loads(arguments)
                pre = self.options.hooks['PreToolUse'][0].hooks[0]
                request = {'tool_name': tool, 'tool_input': args}
                decision = await pre(request)
                if decision['hookSpecificOutput']['permissionDecision'] != 'allow':
                    continue
                state.calls.append((tool, args))
                if tool == p.QUERY_TOOL:
                    employee = args == p.query_arguments(IDS[0])
                    employee_props = {'직무': '합성 직무', '소속': '합성 팀', '리더': '', '버디': '',
                                      'date:입사일:start': '2026-09-01', '고용 형태': '합성 형태',
                                      '수습 기간': '합성 기간', 'date:수습 종료일:start': '2026-12-01',
                                      '근무 형태': '합성 근무', '경력 구분': '합성 구분', '노트북 지급 여부': True,
                                      '개인 이메일': '', '연락처': '', '특이 사항': 'DROPPED', '입사 경로': 'DROPPED'}
                    request_props = {'date:요청일자:start': '2026-09-01', '담당자': '', '인사근거': '입사',
                                     '신청구분': '신규', '신청 시스템': '["A", "B"]', '신청 장비': '합성 장비',
                                     '진행현황': '처리완료', '신청 계정(ID)': '', '관리부서': 'DROPPED', '신청권한': 'DROPPED'}
                    props = employee_props if employee else request_props
                    if person and employee:
                        props['리더'] = 'PRIVATE'
                    if invalid and employee:
                        props['직무'] = {'PRIVATE': 'INVALID'}
                    raw = query([{'이름' if employee else '사용자': c.name, **props} for c in allow().cases])
                else:
                    raw = page()
                await self.options.hooks['PostToolUse'][0].hooks[0](request | {'tool_response': json.dumps(raw)})
            yield Result(is_error=False)
    sdk = SimpleNamespace(ClaudeAgentOptions=SimpleNamespace, HookMatcher=SimpleNamespace,
                          ResultMessage=Result, SystemMessage=System, ClaudeSDKClient=Client)
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', sdk)
    return state


def test_live_fake_client_exact_four_targets_and_no_raw(monkeypatch):
    state = install_sdk(monkeypatch, person=True)
    observation = asyncio.run(p.probe_live(allow()))
    assert observation.code == 'ok'
    assert len(state.calls) == 4
    assert observation.errors['employees'] == 'person_property_present'
    assert 'requests' in observation.values
    assert 'PRIVATE' not in repr(observation)
    assert all(set(o.allowed_tools) == {p.QUERY_TOOL, p.FETCH_TOOL} for o in state.options)
    assert 'mcp__notion__notion-search' in state.options[-1].disallowed_tools
    assert not hasattr(observation, 'raw')


@pytest.mark.parametrize('fail', [True, False])
def test_live_failure_is_code_only(monkeypatch, fail):
    install_sdk(monkeypatch, fail=fail, exposure=[p.QUERY_TOOL, p.FETCH_TOOL, 'Bash', 'mcp__notion__extra'])
    result = asyncio.run(p.probe_live(allow()))
    assert result.code != 'ok' and not result.values
    assert 'SECRET' not in repr(result)


def test_report_safe_output_and_paths(out, symlink_or_skip):
    a = allow()
    result = p.FieldResult('직무', 'different', 'value_mismatch')
    p.write_report(out, mode='fixture', as_of=date(2026, 11, 23),
                   observed_at='2026-12-03T12:00:00+09:00', results={IDS[2]: [result]}, errors={})
    raw = (out / 'report.json').read_text(encoding='utf-8')
    report = json.loads(raw)
    assert {'base_sha', 'observed_at', 'as_of', 'model_mode', 'allowed_differences'} <= report.keys()
    assert a.cases[0].page_id not in raw and 'https://' not in raw
    assert set(next(iter(report['results'].values()))[0]) == {'field', 'verdict', 'code'}
    assert b'\r' not in (out / 'report.md').read_bytes()
    with pytest.raises(ValueError):
        p.write_report(out.parent.parent / 'outside', mode='fixture', as_of=date.today(), observed_at='', results={}, errors={})
    out.joinpath('report.json').unlink()
    symlink_or_skip(out / 'report.json', out / 'report.md')
    with pytest.raises(ValueError):
        p.write_report(out, mode='fixture', as_of=date.today(), observed_at='', results={}, errors={})


def test_main_query_failure_exit_two_no_mock_success(out, tmp_path, monkeypatch):
    install_sdk(monkeypatch, fail=True)
    config = tmp_path / 'allow.yaml'
    config.write_text(json.dumps(allow().model_dump()), encoding='utf-8')
    assert p.main(['--mode', 'live', '--allowlist', str(config), '--mock', str(tmp_path / 'missing'), '--out', str(out)]) == 2
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert report['status'] == '미검증' and not report['results']


@pytest.mark.parametrize('payload', [{}, {'results': [], 'has_more': True},
                                     {'results': [], 'has_more': False, 'isError': True},
                                     {'results': [], 'has_more': False, 'truncated': True}])
def test_incomplete_query_never_becomes_empty_success(payload):
    with pytest.raises(p.ParityReadError):
        p.extract_rows(payload, 'employees')


@pytest.mark.parametrize('field', ['리더', '버디'])
@pytest.mark.parametrize('empty', [None, '', [], '[]'])
def test_empty_person_properties_are_allowed(field, empty):
    assert p.extract_rows(query([{'이름': '가상하나', field: empty}]), 'employees')['가상하나'][field].value is None


def test_presence_false_and_missing_are_distinct():
    results = p.compare({'첫 주 목표': p.NotionValue(False), '규정 읽기': p.NotionValue(None, 'checkbox_unmatched')},
                        {'첫 주 목표': p.MockValue(None), '규정 읽기': p.MockValue(True)})
    assert [r.verdict for r in results] == ['different', 'not_comparable']


def test_duplicate_call_is_denied_and_unfinished_session_fails():
    s = p.ParitySession(allow())
    s.tool_exposure_verified = True
    request = {'tool_name': p.QUERY_TOOL, 'tool_input': p.query_arguments(IDS[0])}
    assert asyncio.run(s.guard_tool(request))['hookSpecificOutput']['permissionDecision'] == 'allow'
    asyncio.run(s.capture(request | {'tool_response': json.dumps(query([{'이름': c.name} for c in allow().cases]))}))
    assert asyncio.run(s.guard_tool(request))['hookSpecificOutput']['permissionDecision'] == 'deny'
    with pytest.raises(p.NotionReadError):
        s.finish()
    with pytest.raises(p.NotionReadError, match='session_incomplete'):
        p.ParitySession(allow()).finish()


def test_input_links_and_ground_truth_are_rejected(tmp_path, out, symlink_or_skip):
    source = tmp_path / 'source'
    write_events(source, [event('입사자DB.직무', None)])
    linked = tmp_path / 'linked'
    with pytest.raises(p.ParityReadError, match='invalid_mock'):
        p.mock_last_values(tmp_path / 'ground_truth', '가상하나', date.today())
    symlink_or_skip(linked, source, target_is_directory=True)
    with pytest.raises(ValueError):
        p.mock_last_values(linked, '가상하나', date.today())


@pytest.mark.parametrize(('mismatch', 'expected'), [(False, 0), (True, 1)])
def test_main_comparison_exit_codes_and_optional_normal(tmp_path, out, monkeypatch, mismatch, expected):
    a = allow()
    config = tmp_path / 'allow.yaml'
    config.write_text(json.dumps(a.model_dump()), encoding='utf-8')
    dirs = [tmp_path / 'mock', tmp_path / 'normal']
    for folder, case in zip(dirs, a.cases):
        write_events(folder, [event('입사자DB.직무', '합성 직무'),
                              event('계정·장비요청DB.진행현황', '처리완료'),
                              event(f'{case.name}님 온보딩 페이지.첫 주 목표', None)])
    async def synthetic(_):
        return p.LiveObservation('ok', {
            'employees': {c.name: {'직무': p.NotionValue('다른 직무' if mismatch else '합성 직무')} for c in a.cases},
            'requests': {c.name: {'진행현황': p.NotionValue('처리완료')} for c in a.cases},
            **{c.page_id: {'첫 주 목표': p.NotionValue(True)} for c in a.cases},
        }, {}, '2026-12-03T12:00:00+09:00')
    monkeypatch.setattr(p, 'probe_live', synthetic)
    args = ['--mode', 'live', '--allowlist', str(config), '--mock', str(dirs[0]),
            '--mock-normal', str(dirs[1]), '--out', str(out)]
    assert p.main(args) == expected
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert report['as_of'] == '2026-11-23'
    assert report['status'] == '대조 완료'
    assert '합성 직무' not in json.dumps(report, ensure_ascii=False)
    # Missing normal input is explicitly unverified, never treated as parity.
    assert p.main([arg for index, arg in enumerate(args) if index not in (6, 7)]) == 2
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert 'mock_not_run' in report['errors'].values()


def test_flattened_mcp_date_properties_use_only_approved_date_values():
    result = p.extract_rows(query([{'이름': '가상하나', 'date:입사일:start': '2026-09-01',
                                  'date:입사일:end': None, 'date:입사일:is_datetime': False}]), 'employees')
    assert result['가상하나']['입사일'].value == '2026-09-01'
    with pytest.raises(p.ParityReadError, match='unknown_property'):
        p.extract_rows(query([{'이름': '가상하나', 'date:새로운 칸:start': 'PRIVATE'}]), 'employees')


@pytest.mark.parametrize(('props', 'code'), [({'리더': 'PRIVATE'}, 'person_property_present'),
                                            ({'연락처': 'PRIVATE'}, 'personal_field_present'),
                                            ({'새로운 칸': 'PRIVATE'}, 'unknown_property')])
def test_page_properties_fail_closed(props, code):
    raw = {'text': '<properties>' + json.dumps(props) + '</properties><content>- [x] 규정 읽기</content>'}
    with pytest.raises(p.ParityReadError, match=code):
        p.extract_page(raw)


def test_duplicate_page_property_envelopes_are_rejected():
    raw = {'text': '<properties>{}</properties><properties>{"새로운 칸":"PRIVATE"}</properties><content></content>'}
    with pytest.raises(p.ParityReadError, match='invalid_fetch'):
        p.extract_page(raw)


def test_junction_output_is_rejected(out, monkeypatch):
    from eval import kms_security_page
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    monkeypatch.setattr(kms_security_page, '_is_junction', lambda path: path == out)
    with pytest.raises(ValueError):
        p.write_report(out, mode='fixture', as_of=date.today(), observed_at='', results={}, errors={})



def test_rv128_actual_row_structure_and_invalid_value_is_field_local():
    rows = query([{'이름': '가상하나', '수습 기간': '합성 기간',
                   'date:수습 종료일:start': '2026-12-01', '노트북 지급 여부': True,
                   '직무': {'PRIVATE': 'INVALID'}, '소속': '합성 팀'}])
    values = p.extract_rows(rows, 'employees')['가상하나']
    assert values['수습 종료일'].value == '2026-12-01'
    assert '이름' not in values
    assert values['직무'] == p.NotionValue(None, 'invalid_property_value')
    assert values['소속'].value == '합성 팀'
    assert 'PRIVATE' not in repr(values)


@pytest.mark.parametrize('goal', ['', 'OOO'])
def test_rv128_placeholder_goal_is_empty(goal):
    values = p.extract_page(fetch(page_body(goal)))
    assert values['첫 주 목표'] == p.NotionValue(False)


def test_rv128_tool_group_requires_all_six_unique_lines_in_sections():
    body = page_body()
    assert p.extract_page(fetch(body))['업무 도구'] == p.NotionValue(True)
    unchecked = body.replace('- [x] ' + TOOL_LABELS[0], '- [ ] ' + TOOL_LABELS[0])
    assert p.extract_page(fetch(unchecked))['업무 도구'] == p.NotionValue(False)
    missing = body.replace('- [x] ' + TOOL_LABELS[0], '- [x] 다른 문구')
    assert p.extract_page(fetch(missing))['업무 도구'].code == 'checkbox_unmatched'
    duplicate = body.replace('## 7-2.', '- [x] ' + TOOL_LABELS[0] + '\n## 7-2.')
    assert p.extract_page(fetch(duplicate))['업무 도구'].code == 'checkbox_unmatched'
    outside = body.replace('## 7-1.', '## 6-1.')
    assert p.extract_page(fetch(outside))['업무 도구'].code == 'checkbox_unmatched'


def test_rv128_goal_uses_only_section_eight_first_thirty_day_goal_column():
    body = ('## 6. 다른 표\n| 기간 | 목표 |\n| 첫 30일 | PRIVATE |\n' + page_body('OOO')
            + '\n## 9. 다른 내용\n| 기간 | 목표 |\n| 첫 30일 | PRIVATE |')
    assert p.extract_page(fetch(body))['첫 주 목표'] == p.NotionValue(False)
    assert 'PRIVATE' not in repr(p.extract_page(fetch(body)))
    assert p.extract_page(fetch('## 8. 첫 30 · 60 · 90일\n| 첫 30일 | PRIVATE |'))['첫 주 목표'].code == 'goal_unmatched'


@pytest.mark.parametrize('alias', ['수습 기간', '수습 기간 · 종료일'])
def test_rv128_mock_alias_and_row_creation_fields(tmp_path, out, alias):
    write_events(tmp_path, [event('입사자DB.' + alias, None),
                           event('계정·장비요청DB', '사용자=가상하나 · 인사근거=입사 · 신청구분=신규 · 기타=PRIVATE',
                                 ts='2026-11-22T16:00:00+00:00', kind='db_row_created'),
                           event('계정·장비요청DB', '인사근거=미래 · 신청구분=미래',
                                 ts='2026-11-23T15:00:00+00:00', kind='db_row_created')])
    values = p.mock_last_values(tmp_path, '가상하나', date(2026, 11, 23))
    fields = p._mock_fields(values, 'employees', '가상하나')
    assert fields['수습 기간'].present and fields['수습 종료일'].present
    request = p._mock_fields(values, 'requests', '가상하나')
    assert request['요청일자'].value == '2026-11-23'
    assert request['인사근거'].value == '입사' and request['신청구분'].value == '신규'
    assert '신청 시스템' not in request and '신청 장비' not in request
    assert 'PRIVATE' not in repr(values)


@pytest.mark.parametrize(('notion', 'mock', 'verdict', 'code'), [
    ('["B", "A"]', '["A", "B"]', 'equal', 'value_match'),
    ('["A"]', '["B"]', 'different', 'value_mismatch'),
    ('["A"]', '합성 기록', 'equal', 'presence_match'),
    ('[]', '합성 기록', 'different', 'presence_mismatch'),
    ('[]', '[]', 'equal', 'value_match'),
])
def test_rv128_multiselect_set_comparison_or_presence(notion, mock, verdict, code):
    result = p.compare({'신청 시스템': p.NotionValue(notion)}, {'신청 시스템': p.MockValue(mock)})[0]
    assert (result.verdict, result.code) == (verdict, code)


def test_rv128_fixture_status_and_global_error_keys(out):
    p.write_report(out, mode='fixture', as_of=date.today(), observed_at='', results={}, errors={})
    assert json.loads((out / 'report.json').read_text(encoding='utf-8'))['status'] == '합성(실조회 아님)'
    p.write_report(out, mode='live', as_of=date.today(), observed_at='', results={},
                   errors={'query': 'session_failed', 'input': 'invalid_input', IDS[2]: 'mock_not_run'})
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert report['errors']['query'] == 'session_failed' and report['errors']['input'] == 'invalid_input'
    assert IDS[2] not in report['errors'] and p._hash(IDS[2]) in report['errors']


def test_rv128_four_queries_fit_cumulative_turn_budget(monkeypatch):
    state = install_sdk(monkeypatch)
    result = asyncio.run(p.probe_live(allow()))
    assert result.code == 'ok' and len(state.calls) == 4
    assert state.turns == 8 and state.options[-1].max_turns >= state.turns



def test_rv128_invalid_field_does_not_abort_session_or_other_fields(monkeypatch):
    install_sdk(monkeypatch, invalid=True)
    observation = asyncio.run(p.probe_live(allow()))
    assert observation.code == 'ok' and observation.errors == {}
    for values in observation.values['employees'].values():
        compared = {r.field: r for r in p.compare(values, {'직무': p.MockValue(None), '소속': p.MockValue('합성 팀')})}
        assert compared['직무'].verdict == 'not_comparable'
        assert compared['직무'].code == 'invalid_property_value'
        assert compared['소속'].verdict == 'equal'
    assert 'PRIVATE' not in repr(observation) and 'DROPPED' not in repr(observation)
    assert 'requests' in observation.values and IDS[2] in observation.values


def test_rv128_empty_multiselect_retains_empty_set_for_value_comparison():
    values = p.extract_rows(query([{'사용자': '가상하나', '신청 시스템': '[]'}]), 'requests')['가상하나']
    result = p.compare({'신청 시스템': values['신청 시스템']}, {'신청 시스템': p.MockValue('[]')})[0]
    assert (result.verdict, result.code) == ('equal', 'value_match')


def test_rv128_multiselect_fallback_compares_both_presences():
    result = p.compare({'신청 시스템': p.NotionValue('합성 값')}, {'신청 시스템': p.MockValue('[]')})[0]
    assert (result.verdict, result.code) == ('different', 'presence_mismatch')


@pytest.mark.parametrize('checked', [False, True])
def test_rv130_missing_check_event_is_unchecked(tmp_path, out, monkeypatch, checked):
    a = allow()
    config = tmp_path / 'allow.yaml'
    config.write_text(json.dumps(a.model_dump()), encoding='utf-8')
    folders = [tmp_path / 'mock', tmp_path / 'normal']
    for folder, case in zip(folders, a.cases):
        # The only checkbox event is after the cutoff and must not count.
        write_events(folder, [event(f'{case.name}님 온보딩 페이지.규정 읽기', None,
                                    ts='2026-11-24T00:00:00+09:00')])
        values = p.mock_last_values(folder, case.name, date(2026, 11, 23))
        fields = p._mock_fields(values, 'page', case.name)
        for field in p.CHECKBOX_LABELS:
            assert fields[field] == p.MockValue(False)
        assert '첫 주 목표' not in fields

    async def synthetic(_):
        return p.LiveObservation('ok', {
            'employees': {c.name: {} for c in a.cases},
            'requests': {c.name: {} for c in a.cases},
            **{c.page_id: {'규정 읽기': p.NotionValue(checked)} for c in a.cases},
        }, {}, '')

    monkeypatch.setattr(p, 'probe_live', synthetic)
    assert p.main(['--mode', 'live', '--allowlist', str(config),
                   '--mock', str(folders[0]), '--mock-normal', str(folders[1]),
                   '--as-of', '2026-11-23', '--out', str(out)]) == int(checked)
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert {row['verdict'] for rows in report['results'].values() for row in rows} == {
        'different' if checked else 'equal'}


@pytest.mark.parametrize(('mode', 'errors', 'partial', 'status'), [
    ('live', {}, False, '대조 완료'),
    ('live', {}, True, '일부 대조'),
    ('live', {'query': 'session_failed'}, True, '미검증'),
    ('fixture', {}, True, '합성(실조회 아님)'),
])
def test_rv130_report_counts_and_status(out, mode, errors, partial, status):
    rows = [p.FieldResult('직무', 'equal', 'value_match'),
            p.FieldResult('소속', 'different', 'value_mismatch'),
            p.FieldResult('리더', 'allowed_difference', 'demo_field_intentionally_empty')]
    if partial:
        rows.append(p.FieldResult('첫 주 목표', 'not_comparable', 'mock_missing'))
    p.write_report(out, mode=mode, as_of=date(2026, 11, 23), observed_at='',
                   results={IDS[2]: rows, IDS[3]: [rows[0]]}, errors=errors)
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    counts = {'equal': 2, 'different': 1, 'allowed_difference': 1, 'not_comparable': int(partial)}
    assert report['counts'] == counts
    assert report['status'] == status
    markdown = (out / 'report.md').read_text(encoding='utf-8')
    assert 'counts: ' + json.dumps(counts, ensure_ascii=False) in markdown
    assert 'status: ' + status in markdown


def test_rv130_page_whitespace_and_long_nonmatching_lines():
    body = page_body().replace('## 7-1.', '  ## 7-1.').replace(
        '- [x] ' + TOOL_LABELS[0], '\t- [X] ' + TOOL_LABELS[0])
    body = '\n'.join(line + ' \t' for line in body.splitlines())
    assert p.extract_page(fetch(body)) == p.extract_page(page())
    # Long whitespace and malformed markers must not change section matching.
    body += '\n' + ' ' * 10000 + '!\n' + '#' * 10000 + '\n- [y] ' + ' ' * 10000
    assert p.extract_page(fetch(body)) == p.extract_page(page())



def test_rv130_checkbox_label_leading_space_still_does_not_match():
    body = page_body().replace('- [x] ' + TOOL_LABELS[0], '- [x]  ' + TOOL_LABELS[0])
    assert p.extract_page(fetch(body))['업무 도구'].code == 'checkbox_unmatched'
