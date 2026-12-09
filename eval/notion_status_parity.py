"""E8-28: read-only screen/input parity, independent of engine contracts.

Only sanitized states survive tool callbacks. Fixture mode uses synthetic data;
SDK dependencies and connections are confined to probe_live.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime, time
from pathlib import Path
from uuid import UUID

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from eval.kms_security_page import _atomic_text, _output, _select_input, runtime_shas
from recon.access import require_mcp_context_exception
from recon.judge import KST
from recon.notion import FETCH_TOOL, QUERY_TOOL, ReadSession
from recon.notion_normalize import NotionReadError


class ParityReadError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class ParityCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    name: str = Field(min_length=1)
    page_id: str
    mock: str

    @field_validator('page_id')
    @classmethod
    def uuid(cls, value):
        return str(UUID(value))

    @field_validator('mock')
    @classmethod
    def mock_slot(cls, value):
        if value not in {'primary', 'normal'}:
            raise ValueError('invalid_mock_slot')
        return value


class ParityAllowlist(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    employees_source_id: str
    requests_source_id: str
    cases: tuple[ParityCase, ...] = Field(min_length=2, max_length=2)

    @field_validator('employees_source_id', 'requests_source_id')
    @classmethod
    def uuid(cls, value):
        return str(UUID(value))

    @model_validator(mode='after')
    def unique(self):
        ids = (self.employees_source_id, self.requests_source_id, *(c.page_id for c in self.cases))
        if (len(set(ids)) != 4 or len({c.name for c in self.cases}) != 2
                or {c.mock for c in self.cases} != {'primary', 'normal'}):
            raise ValueError('duplicate_entry')
        return self

    @property
    def entries(self):
        # build_options only needs entry count, not document metadata.
        return self.cases


# Values in dropped fields are never accessed, even for validation.
DROPPED = {'employees': frozenset({'특이 사항', '입사 경로'}),
           'requests': frozenset({'관리부서', '신청권한'})}
FORBIDDEN_WITH_VALUE = {'리더': 'person_property_present', '버디': 'person_property_present',
                        '담당자': 'person_property_present', '개인 이메일': 'personal_field_present',
                        '연락처': 'personal_field_present', '신청 계정(ID)': 'personal_field_present'}
ALLOWED_DIFFERENCES = {field: 'demo_field_intentionally_empty' for field in ('리더', '버디', '담당자', '신청 계정(ID)')}
# Notion property -> (mock title suffix, comparison mode). Combined mock field
# carries presence only: it cannot establish a duration or an end date value.
FIELDS = {
    'employees': {
        '직무': ('직무', 'value'), '소속': ('소속', 'value'), '리더': ('리더', 'presence'),
        '버디': ('버디', 'presence'), '입사일': ('입사일', 'value'),
        '고용 형태': ('고용 형태', 'value'), '수습 기간': ('수습 기간', 'presence'),
        '수습 종료일': ('수습 기간', 'presence'), '근무 형태': ('근무 형태', 'value'),
        '경력 구분': ('경력 구분', 'value'), '노트북 지급 여부': ('노트북 지급 여부', 'value'),
    },
    'requests': {field: (field, 'presence' if field in ALLOWED_DIFFERENCES else 'value') for field in
                 ('요청일자', '담당자', '인사근거', '신청구분', '신청 시스템', '신청 장비', '진행현황', '신청 계정(ID)')},
    'page': {field: (field, 'presence' if field == '첫 주 목표' else 'check') for field in
             ('업무 도구', '규정 읽기', '건강보험 피부양자', '첫 주 목표')},
}
# Prefixes are fixed by RV-128-1; every component must appear exactly once.
DATE_FIELDS = {'employees': ('입사일', '수습 종료일'), 'requests': ('요청일자',)}
CHECKBOX_LABELS = {
    '업무 도구': (
        '구글 워크스페이스 2단계 인증 설정', '메일 서명 설정', '초대된 구글 챗 스페이스 확인',
        '프로필 사진 등록', '화상회의 배경 설정', '가상 오피스 초대 메일 확인',
    ),
    '규정 읽기': ('사내 규정 읽기: 근태 · 휴가 · 복리후생',),
    '건강보험 피부양자': ('건강보험 피부양자 등록 여부 확인',),
}
MOCK_ALIASES = {'입사자DB.수습 기간 · 종료일': '입사자DB.수습 기간'}


@dataclass(frozen=True)
class MockValue:
    value: str | bool | None
    present: bool = True


@dataclass(frozen=True)
class NotionValue:
    value: str | bool | None
    code: str = 'ok'


@dataclass(frozen=True)
class FieldResult:
    field: str
    verdict: str
    code: str


@dataclass(frozen=True)
class LiveObservation:
    code: str
    values: dict
    errors: dict[str, str]
    observed_at: str


def _present(value) -> bool:
    return value not in (None, '', [], '[]')


def _payload(raw):
    try:
        payload = json.loads(raw) if isinstance(raw, str) else raw
        if (not isinstance(payload, dict) or payload.get('is_error') or payload.get('isError')
                or payload.get('truncated') or payload.get('unknown_block_count')
                or payload.get('unknown_block_ids')):
            raise ValueError
        return payload
    except (ValueError, TypeError):
        raise ParityReadError('invalid_tool_result') from None


def _properties(row, source):
    if not isinstance(row, dict):
        raise ParityReadError('invalid_tool_result')
    match = '이름' if source == 'employees' else '사용자'
    known = set(FIELDS[source]) | DROPPED[source] | {match, 'url'}
    known |= {f'date:{field}:{part}' for field in DATE_FIELDS[source]
              for part in ('start', 'end', 'is_datetime')}
    # Personal fields are recognized solely to stop on nonempty values.
    known |= {'개인 이메일', '연락처'} if source == 'employees' else set()
    for key in row:
        if key not in known:
            raise ParityReadError('unknown_property')
    for key in known & FORBIDDEN_WITH_VALUE.keys():
        if _present(row.get(key)):
            raise ParityReadError(FORBIDDEN_WITH_VALUE[key])


def extract_rows(raw_query, source) -> dict[str, dict[str, NotionValue]]:
    if source not in {'employees', 'requests'}:
        raise ParityReadError('invalid_source')
    payload = _payload(raw_query)
    if payload.get('has_more') is not False or not isinstance(payload.get('results'), list):
        raise ParityReadError('invalid_tool_result')
    result = {}
    for row in payload['results']:
        _properties(row, source)
        name = row.get('이름' if source == 'employees' else '사용자')
        if not isinstance(name, str) or not name or name in result:
            raise ParityReadError('invalid_rows')
        values = {}
        for field in FIELDS[source]:
            value = row.get(field, row.get(f'date:{field}:start'))
            if not isinstance(value, (str, bool, type(None))):
                if value == [] and field in FORBIDDEN_WITH_VALUE:
                    value = None
                else:
                    values[field] = NotionValue(None, 'invalid_property_value')
                    continue
            # Keep a serialized empty multi_select for set-to-set comparison.
            values[field] = NotionValue(value if field == '신청 시스템' or _present(value) else None)
        result[name] = values
    return result


def extract_page(raw_fetch) -> dict[str, NotionValue]:
    payload = _payload(raw_fetch)
    text = payload.get('text')
    if (not isinstance(text, str) or text.count('<content>') != 1
            or text.count('</content>') != 1):
        raise ParityReadError('invalid_fetch')
    # Page properties are not part of the allowed body extraction. If supplied,
    # recognize no schema beyond a title and URL; fail closed on additions.
    if '<properties>' in text or '</properties>' in text:
        if text.count('<properties>') != 1 or text.count('</properties>') != 1:
            raise ParityReadError('invalid_fetch')
        try:
            props = json.loads(text.split('<properties>', 1)[1].split('</properties>', 1)[0])
            if not isinstance(props, dict):
                raise ValueError
            for key, code in FORBIDDEN_WITH_VALUE.items():
                if _present(props.get(key)):
                    raise ParityReadError(code)
            if props.keys() - {'title', '제목', 'url'}:
                raise ParityReadError('unknown_property')
        except (ValueError, IndexError) as error:
            if isinstance(error, ParityReadError):
                raise
            raise ParityReadError('invalid_fetch') from None
    body = text.split('<content>', 1)[1].split('</content>', 1)[0]
    checks = {label: [] for labels in CHECKBOX_LABELS.values() for label in labels}
    goals = []
    section = None
    goal_column = None
    for line in body.splitlines():
        stripped = line.lstrip()
        # Match only fixed markers; trim free text outside the regex to avoid
        # overlapping whitespace/text repetitions on long malformed lines.
        heading = re.match(r'#{1,6}\s', stripped)
        if heading:
            title = stripped[heading.end():].strip()
            # Nested headings stay within their enclosing numbered section.
            numbered = re.match(r'(7-[12])(?:[.\s]|$)', title)
            if numbered:
                section = numbered[1]
            elif title.startswith('8. 첫 30 · 60 · 90일'):
                section = 'goals'
            elif re.match(r'\d+[.\s-]', title):
                section = None
            goal_column = None
        match = re.match(r'- \[([ xX])\] ', stripped)
        if match:
            label_text = stripped[match.end():].rstrip()
            for field, labels in CHECKBOX_LABELS.items():
                if field == '업무 도구' and section not in {'7-1', '7-2'}:
                    continue
                for label in labels:
                    if label_text.startswith(label):
                        checks[label].append(match[1].lower() == 'x')
        if section == 'goals' and line.strip().startswith('|'):
            cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
            if cells.count('목표') == 1:
                goal_column = cells.index('목표')
            elif cells and cells[0] == '첫 30일' and goal_column is not None and goal_column < len(cells):
                goals.append(cells[goal_column] not in {'', 'OOO'})
    result = {
        field: NotionValue(all(checks[label][0] for label in labels))
        if all(len(checks[label]) == 1 for label in labels)
        else NotionValue(None, 'checkbox_unmatched')
        for field, labels in CHECKBOX_LABELS.items()
    }
    result['첫 주 목표'] = (NotionValue(goals[0]) if len(goals) == 1
                           else NotionValue(None, 'goal_unmatched'))
    return result


def _events(mock_dir):
    # Never enumerate sibling files: in particular labels/checklist/ground_truth.
    if 'ground_truth' in Path(mock_dir).parts or 'labels.jsonl' in Path(mock_dir).parts:
        raise ParityReadError('invalid_mock')
    path = _select_input(Path(mock_dir) / 'events.jsonl')
    try:
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError
                at = datetime.fromisoformat(event['ts'])
                if at.tzinfo is None or at.utcoffset() is None:
                    raise ValueError
                yield event, at
    except (OSError, ValueError, KeyError, TypeError):
        raise ParityReadError('invalid_mock') from None


def mock_last_values(mock_dir, case_name, as_of) -> dict[str, MockValue]:
    cutoff = datetime.combine(as_of, time.max, KST)
    prefixes = ('입사자DB.', '계정·장비요청DB.', f'{case_name}님 온보딩 페이지.')
    last = {}
    for event, at in _events(mock_dir):
        title = event.get('title')
        if (event.get('channel') != 'notion' or not isinstance(title, str) or at > cutoff
                or event.get('case_hint') not in (None, case_name)):
            continue
        derived = {}
        if title == '계정·장비요청DB' and event.get('kind') == 'db_row_created':
            text = event.get('text')
            if not isinstance(text, str):
                raise ParityReadError('invalid_mock')
            # Retain only the two approved keys; do not retain the row narrative.
            for part in text.split(' · '):
                key, separator, value = part.partition('=')
                if separator and key.strip() in {'인사근거', '신청구분'}:
                    derived['계정·장비요청DB.' + key.strip()] = value.strip() or None
            derived['계정·장비요청DB.요청일자'] = at.astimezone(KST).date().isoformat()
        elif title.startswith(prefixes):
            value = event.get('text')
            if value is not None and not isinstance(value, str):
                raise ParityReadError('invalid_mock')
            # No text means evidence of presence, never a fabricated value.
            derived[MOCK_ALIASES.get(title, title)] = value if value else None
        for key, value in derived.items():
            if key not in last or at >= last[key][0]:
                last[key] = (at, MockValue(value))
    return {title: value for title, (_, value) in last.items()}


def _selection_set(value):
    if not isinstance(value, str):
        return None
    try:
        decoded = json.loads(value)
    except ValueError:
        return None
    if isinstance(decoded, list) and all(isinstance(item, str) for item in decoded):
        return frozenset(decoded)
    return None


def compare(notion, mock) -> list[FieldResult]:
    results = []
    for field, value in notion.items():
        other = mock.get(field)
        if value.code != 'ok':
            verdict, code = 'not_comparable', value.code
        elif other is None or not other.present:
            verdict, code = 'not_comparable', 'mock_missing'
        elif field in ALLOWED_DIFFERENCES and not _present(value.value):
            verdict, code = 'allowed_difference', ALLOWED_DIFFERENCES[field]
        elif field == '신청 시스템':
            selected, expected = _selection_set(value.value), _selection_set(other.value)
            if selected is not None and expected is not None:
                verdict = 'equal' if selected == expected else 'different'
                code = 'value_match' if verdict == 'equal' else 'value_mismatch'
            else:
                present = bool(selected) if selected is not None else _present(value.value)
                expected_present = bool(expected) if expected is not None else other.present
                verdict = 'equal' if present == expected_present else 'different'
                code = 'presence_match' if verdict == 'equal' else 'presence_mismatch'
        elif other.value is None:
            present = value.value if isinstance(value.value, bool) else _present(value.value)
            verdict = 'equal' if present else 'different'
            code = 'presence_match' if verdict == 'equal' else 'presence_mismatch'
        elif value.value == other.value:
            verdict, code = 'equal', 'value_match'
        else:
            verdict, code = 'different', 'value_mismatch'
        results.append(FieldResult(field, verdict, code))
    return results


def query_arguments(source_id):
    return {'data': {'mode': 'rows', 'data_source_url': 'collection://' + source_id, 'limit': 100}}


class ParitySession(ReadSession):
    """Exactly two source queries and two allowlisted fetches; no raw cache."""
    def __init__(self, allow):
        super().__init__(allow, require_tool_exposure=True)
        self.values = {}
        self.source_errors = {}
        self.completed = set()
        self.pending = None
        self.calls = {
            'employees': (QUERY_TOOL, query_arguments(allow.employees_source_id)),
            'requests': (QUERY_TOOL, query_arguments(allow.requests_source_id)),
            **{c.page_id: (FETCH_TOOL, {'id': c.page_id}) for c in allow.cases},
        }

    async def guard_tool(self, input, tool_use_id=None, context=None):
        decision = 'deny'
        try:
            if self.error or not self.tool_exposure_verified or self.pending is not None:
                raise ValueError
            pair = (input['tool_name'], input['tool_input'])
            key = next(key for key, call in self.calls.items() if call == pair)
            if key in self.completed:
                raise ValueError
            self.pending = key
            decision = 'allow'
        except Exception:  # noqa: BLE001 - sanitize SDK/hook failures at the boundary
            self.error = self.error or NotionReadError('notion', 'tool_denied')
        return {'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': decision}}

    async def capture(self, input, tool_use_id=None, context=None):
        if self.error:
            return {}
        key = self.pending
        try:
            if key is None or (input['tool_name'], input['tool_input']) != self.calls[key]:
                raise ValueError
            # Structural errors abort the query; policy errors stop only this source.
            if key in {'employees', 'requests'}:
                values = extract_rows(input['tool_response'], key)
                if set(values) != {c.name for c in self.allow.cases}:
                    raise ParityReadError('case_rows_mismatch')
            else:
                values = extract_page(input['tool_response'])
            self.values[key] = values
        except ParityReadError as error:
            if error.code in {'person_property_present', 'personal_field_present', 'unknown_property'}:
                self.source_errors[key] = error.code
            else:
                self.error = NotionReadError('notion', error.code)
        except Exception:  # noqa: BLE001 - sanitize SDK/hook failures at the boundary
            self.error = NotionReadError('notion', 'invalid_tool_result')
        finally:
            self.pending = None
            if key is not None:
                self.completed.add(key)
        return {}

    def finish(self):
        if self.error:
            raise self.error
        if not self.tool_exposure_verified or self.completed != self.calls.keys() or self.pending:
            raise NotionReadError('notion', 'session_incomplete')
        return LiveObservation('ok', dict(self.values), dict(self.source_errors), datetime.now(KST).isoformat())


async def probe_live(allow) -> LiveObservation:
    require_mcp_context_exception()
    from recon.notion import (
        _list_server_tools,
        _private_sdk_logs,
        _receive_read_response,
        _wait_for_mcp_connected,
        build_options,
    )
    try:
        from claude_agent_sdk import ClaudeSDKClient
        with _private_sdk_logs():
            session = ParitySession(allow)
            tools = await _list_server_tools(allow)
            denied = tuple(tool for tool in tools if tool not in {QUERY_TOOL, FETCH_TOOL})
            options = build_options(allow, session, denied)
            # Four requests each need a tool turn and a final response turn.
            options.max_turns = max(options.max_turns, 2 * len(session.calls))
            if set(options.allowed_tools) != {QUERY_TOOL, FETCH_TOOL}:
                raise NotionReadError('notion', 'invalid_tools')
            async with ClaudeSDKClient(options=options) as client:
                await _wait_for_mcp_connected(client)
                for tool, args in session.calls.values():
                    await client.query('1. ' + tool + ' ' + json.dumps(args, ensure_ascii=False))
                    await _receive_read_response(client, session)
            return session.finish()
    except ImportError:
        code = 'live_dependency_missing'
    except NotionReadError as error:
        code = error.code
    except Exception:  # noqa: BLE001 - sanitize SDK/hook failures at the boundary
        code = 'session_failed'
    return LiveObservation(code, {}, {}, datetime.now(KST).isoformat())


def _hash(identifier):
    return hashlib.sha256(identifier.encode('utf-8')).hexdigest()[:8]


def write_report(out, *, mode, as_of, observed_at, results, errors):
    folder = _output(Path(out))
    # Check both destinations before any creation or replacement.
    for name in ('report.json', 'report.md'):
        _output(folder / name)
    folder.mkdir(parents=True, exist_ok=True)
    counts = dict.fromkeys(('equal', 'different', 'allowed_difference', 'not_comparable'), 0)
    for rows in results.values():
        for row in rows:
            counts[row.verdict] += 1
    status = '일부 대조' if counts['not_comparable'] else '대조 완료'
    report = {
        **runtime_shas(), 'observed_at': observed_at, 'as_of': as_of.isoformat(),
        'mode': mode, 'model_mode': 'none' if mode == 'fixture' else 'tool_calls_only',
        'allowed_differences': ALLOWED_DIFFERENCES,
        'status': ('합성(실조회 아님)' if mode == 'fixture' else '미검증' if errors else status),
        'counts': counts,
        'results': {_hash(key): [asdict(row) for row in rows] for key, rows in results.items()},
        'errors': {key if key in {'query', 'input'} else _hash(key): code for key, code in errors.items()},
    }
    lines = ['# E8-28 온보딩 상태 대조', '', *[f'{key}: {report[key]}' for key in
             ('base_sha', 'live_sha', 'observed_at', 'as_of', 'mode', 'model_mode', 'status')],
             '', 'counts: ' + json.dumps(counts, ensure_ascii=False),
             '허용 차이: ' + json.dumps(ALLOWED_DIFFERENCES, ensure_ascii=False), '',
             '| 원본 해시 | 칸 | 판정 | 코드 |', '| --- | --- | --- | --- |']
    for identifier, rows in report['results'].items():
        lines.extend(f'| {identifier} | {row["field"]} | {row["verdict"]} | {row["code"]} |' for row in rows)
    lines.extend(f'| {identifier} | — | not_comparable | {code} |' for identifier, code in report['errors'].items())
    _atomic_text(folder / 'report.json', json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    _atomic_text(folder / 'report.md', '\n'.join(lines) + '\n')


def _mock_fields(values, source, name):
    prefix = {'employees': '입사자DB.', 'requests': '계정·장비요청DB.', 'page': f'{name}님 온보딩 페이지.'}[source]
    result = {}
    for field, (suffix, mode) in FIELDS[source].items():
        other = values.get(prefix + suffix)
        if other is None:
            if mode == 'check':
                result[field] = MockValue(False)
            continue
        if mode == 'presence':
            other = MockValue(None, other.present)
        elif mode == 'check':
            # A checkbox event establishes that the fixed group was checked;
            # its narrative text cannot establish additional individual boxes.
            other = MockValue(True, other.present)
        result[field] = other
    return result


def _fixture(allow):
    values = {'employees': {}, 'requests': {}}
    for case in allow.cases:
        for source in ('employees', 'requests'):
            values[source][case.name] = {field: NotionValue(None) for field in FIELDS[source]}
        values[case.page_id] = {field: NotionValue(None, 'fixture_no_observation') for field in FIELDS['page']}
    return LiveObservation('ok', values, {}, datetime.now(KST).isoformat())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allowlist', type=Path, required=True)
    parser.add_argument('--mock', type=Path, required=True)
    parser.add_argument('--mock-normal', type=Path)
    parser.add_argument('--as-of', type=date.fromisoformat)
    parser.add_argument('--out', type=Path, default=Path('out/e828'))
    parser.add_argument('--mode', choices=('fixture', 'live'), default='fixture')
    args = parser.parse_args(argv)
    day = args.as_of or date(2026, 11, 23)
    at = datetime.now(KST).isoformat()
    errors, results = {}, {}
    try:
        _output(args.out)
        from recon.notion import _AllowlistLoader
        allow = ParityAllowlist.model_validate(yaml.load(
            _select_input(args.allowlist).read_text(encoding='utf-8'), Loader=_AllowlistLoader))
        observation = asyncio.run(probe_live(allow)) if args.mode == 'live' else _fixture(allow)
        at = observation.observed_at
        if observation.code != 'ok':
            errors['query'] = observation.code
        else:
            if args.as_of is None:
                day = max(at.astimezone(KST).date() for _, at in _events(args.mock))
            for case in allow.cases:
                folder = args.mock if case.mock == 'primary' else args.mock_normal
                if folder is None or not folder.exists():
                    errors[case.page_id] = 'mock_not_run'
                    continue
                mock = mock_last_values(folder, case.name, day)
                for source in ('employees', 'requests', 'page'):
                    key = case.page_id if source == 'page' else source
                    identifier = case.page_id if source == 'page' else (
                        allow.employees_source_id if source == 'employees' else allow.requests_source_id) + ':' + case.page_id
                    if key in observation.errors:
                        code = observation.errors[key]
                        errors[identifier] = code
                        results[identifier] = [FieldResult(field, 'not_comparable', code) for field in FIELDS[source]]
                        continue
                    values = observation.values[key]
                    if source != 'page':
                        values = values[case.name]
                    # Compare presence as booleans only when that is the approved mode.
                    values = {field: NotionValue(_present(v.value), v.code)
                              if source != 'page' and FIELDS[source][field][1] == 'presence' and field not in ALLOWED_DIFFERENCES
                              else v for field, v in values.items()}
                    results[identifier] = compare(values, _mock_fields(mock, source, case.name))
    except ParityReadError as error:
        errors['input'] = error.code
    except (ValueError, OSError, TypeError, KeyError, yaml.YAMLError):
        errors['input'] = 'invalid_input'
    try:
        write_report(args.out, mode=args.mode, as_of=day, observed_at=at, results=results, errors=errors)
    except (ValueError, OSError):
        return 2
    if errors:
        return 2
    return 1 if any(row.verdict == 'different' for rows in results.values() for row in rows) else 0


if __name__ == '__main__':
    raise SystemExit(main())
