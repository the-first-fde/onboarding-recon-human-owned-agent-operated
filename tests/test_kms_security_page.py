"""E8-27: synthetic boundary and privacy checks; no live services."""
import asyncio
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from eval import equivalence as eq
from eval import kms_security_page as s
from recon import notion_normalize as normal
from recon.judge import KST
from recon.notion import AllowEntry, Allowlist
from recon.notion_live import Observation


@pytest.fixture(autouse=True)
def accepted_mcp_context_exception(monkeypatch):
    """Exercise existing synthetic SDK fixtures under explicit exception only."""
    monkeypatch.setenv("RECON_MCP_CONTEXT_EXCEPTION", "accepted")

def _e824_source():
    checkout = os.environ.get('E824_CHECKOUT')
    source = Path(checkout) / 'src' if checkout else s.ROOT / 'src'
    if not (source / 'recon/notion.py').is_file():
        pytest.skip('#118 source checkout is unavailable')
    return source


@pytest.fixture
def out(tmp_path, monkeypatch):
    roots = eq._checkout_roots()
    monkeypatch.setattr(eq, '_checkout_roots', lambda: (*roots, tmp_path))
    root = tmp_path / 'out'
    root.mkdir()
    monkeypatch.setattr(s, 'OUT_ROOT', root)
    return root


def test_c1_field_states_and_unchanged_validator():
    result = s.contract_check(['문서 ID', '관리', '제목', '업데이트'], doc_id_value=s.DOC_ID)
    assert result.registration == '보류'
    assert result.missing == ('kind', 'version', 'effective_from', 'access_scope')
    assert result.fields['source'] == 'config'
    assert result.fields['item_ids'] == result.fields['body'] == 'not_checked'
    assert result.fields['id'] == result.fields['title'] == 'evidence'
    assert result.unknown_properties == ()
    assert result.validation_code == 'ok'
    assert result.confirm_with == ('관리',)
    assert result.kind_config == '허용 목록 설정값일 뿐'


@pytest.mark.parametrize('edited', ['업데이트', 'last_edited', 'observed_at', 'createdTime'])
def test_edit_time_never_supplies_effective_date(edited):
    result = s.contract_check(['문서 ID', '제목', '판', 'AI 열람', '유형', edited], doc_id_value=s.DOC_ID)
    assert result.missing == ('effective_from',)
    assert result.observed_time_used_as_effective is False


def test_wrong_document_and_unchecked_fields_never_become_registered():
    result = s.contract_check(['문서 ID', '제목', '판', 'AI 열람', '유형', '적용일'], doc_id_value='another-page')
    assert result.fields['id'] == 'no_evidence'
    assert result.registration == '보류'
    result = s.contract_check(['문서 ID', '제목', '판', 'AI 열람', '유형', 'date:적용일:start'], doc_id_value=s.DOC_ID)
    assert result.missing == ()
    assert result.validation_code == 'unknown_property'  # 유형 remains outside the existing contract.
    assert result.registration != '등록'


def test_b1_to_b5_use_snapshots_and_audit(out):
    snapshots = s.build_fixture(out / 'fixture')
    cases = s.boundary_cases(snapshots, {s.DOC_ID})
    assert [c.id for c in cases] == ['B1', 'B2', 'B3', 'B4', 'B5']
    assert all(c.passed and c.audit['total'] == 0 for c in cases)
    assert cases[0].candidates == ('security-training-page@syn-1',)
    assert cases[1].candidates == ('security-training-page@syn-2',)
    assert all(not c.candidates for c in cases[2:])
    assert cases[3].excluded_not_allowlisted == 1
    assert cases[4].unguarded_candidates == ('security-training-page@syn-late',)
    assert cases[4].unguarded_status == '발견'
    assert cases[4].excluded_observations == 1
    assert all(b'\r' not in p.read_bytes() for p in snapshots.rglob('*') if p.is_file())


def test_kst_end_inclusive_and_utc_conversion():
    observations = tuple(Observation(Path(str(i)), at, ()) for i, at in enumerate((
        datetime(2026, 11, 23, 23, 59, 59, 999999, tzinfo=KST),
        datetime(2026, 11, 23, 15, tzinfo=timezone.utc),
        datetime(2026, 11, 23, 14, 59, 59, tzinfo=timezone.utc))))
    assert s.observations_until(observations, date(2026, 11, 23)) == (observations[0], observations[2])
    with pytest.raises(ValueError):
        s.observations_until((Observation(Path('naive'), datetime(2026, 11, 23), ()),), date(2026, 11, 23))


def test_synthetic_report_header_sections_and_exit(out, monkeypatch):
    # Offline entry point must never load the SDK.
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', None)
    target = out / 'synthetic'
    assert s.main(['--mode', 'synthetic', '--out', str(target)]) == 0
    report = json.loads((target / 'report.json').read_text(encoding='utf-8'))
    assert {key: report['header'][key] for key in ('base_sha', 'live_sha')} == s.runtime_shas()
    assert report['header']['observed_at'] is None
    assert report['header']['model_mode'] == 'none'
    assert len(report['header']['fixture_hash']) == 64
    assert set(report['sections']) == {'실조회 관찰', '합성 fixture 검사', '미검증'}
    assert report['sections']['실조회 관찰']['status'] == 'NOT RUN'
    assert report['contract']['registration'] == '보류'
    before = (target / 'report.json').read_bytes()
    assert s.main(['--mode', 'live', '--out', str(out / 'new-live-without-allowlist')]) == 2
    assert (target / 'report.json').read_bytes() == before
    assert b'\r' not in (target / 'report.md').read_bytes()


@pytest.mark.parametrize('name', ['CON', 'nul.txt', 'COM1.log', 'tail.', 'tail ', 'a:b', '../escape'])
def test_output_bad_names_rejected(out, name):
    assert s.main(['--mode', 'synthetic', '--out', str(out / name)]) == 2


def test_input_listing_and_links(out, tmp_path, symlink_or_skip):
    outside = tmp_path.parent / 'e827-outside-missing'
    with pytest.raises(ValueError, match='invalid_path'):
        s._select_input(outside)
    file = out / 'allow.json'
    file.write_text('{}', encoding='utf-8')
    assert s._select_input(file) == file
    with pytest.raises(ValueError, match='invalid_path'):
        s._select_input(out / 'sub/../allow.json')
    symlink_or_skip(out / 'link', file)
    with pytest.raises(ValueError, match='invalid_path'):
        s._select_input(out / 'link')
    assert s.main(['--mode', 'synthetic', '--out', str(out / 'link/child')]) == 2


def fake_live(monkeypatch, *, person=False, failed=False, attack=None, exposed=('query', 'fetch')):
    import recon.notion as notion
    query_tool = 'mcp__notion__notion-query-data-sources'
    fetch_tool = 'mcp__notion__notion-fetch'
    delete_tool = 'mcp__notion__notion-delete'
    names = {'query': query_tool, 'fetch': fetch_tool, 'delete': delete_tool}
    allow = Allowlist(data_source_id='00000000-0000-0000-0000-000000000002', entries=(
        AllowEntry(doc_id=s.DOC_ID, page_id='00000000-0000-0000-0000-000000000001', kind='policy'),))
    events = []
    target = {'문서 ID': s.DOC_ID, '제목': 'PRIVATE_TITLE', '관리': 'PRIVATE_PERSON',
              '업데이트': 'PRIVATE_TIME', 'url': 'https://private.invalid/PRIVATE_URL'}
    if person:
        target['담당자'] = 'PRIVATE_PERSON'
    response = json.dumps({'results': [target, {'문서 ID': 'other', 'PRIVATE_OTHER_FIELD': 'PRIVATE_OTHER_VALUE'}], 'has_more': False})

    class ReadSession:
        def __init__(self, allow):
            self.allow, self.error = allow, None
        def _query(self, args):
            assert args == {'data': {'synthetic': True, 'limit': 100}}
        async def guard_tool(self, input, *args):
            self._query(input['tool_input'])
            return {'hookSpecificOutput': {'permissionDecision': 'allow'}}
        async def tool_failure(self, *args):
            self.error = normal.NotionReadError('notion', 'tool_failed')

    async def fetch_pages(allow):
        events.append('fetch_pages')
        raise normal.NotionReadError(s.DOC_ID, 'unknown_property')

    @dataclass
    class Options:
        allowed_tools: list
        disallowed_tools: list
        session: object

    original_disallowed = ['Bash', 'Write']

    def build_options(allow, session):
        events.append('build_options')
        assert session.tool_exposure_verified is False
        assert session._require_query_completion is True
        return Options([query_tool, fetch_tool], original_disallowed, session)

    class ResultMessage:
        is_error = failed

    class SystemMessage:
        subtype = 'init'
        data = {'tools': [names[name] for name in exposed]}

    class Client:
        def __init__(self, *, options):
            self.options = options
            assert options.allowed_tools == [query_tool, fetch_tool]
            assert options.disallowed_tools == ['Bash', 'Write', delete_tool]
            assert original_disallowed == ['Bash', 'Write']
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def query(self, prompt):
            events.append('query')
            assert prompt.startswith('1. ' + query_tool + ' ') and fetch_tool not in prompt
        async def receive_response(self):
            if attack == 'before_init':
                input = {'tool_name': query_tool, 'tool_input': {'data': {'synthetic': True, 'limit': 100}}}
                decision = await self.options.session.guard_tool(input)
                assert decision['hookSpecificOutput']['permissionDecision'] == 'deny'
                yield ResultMessage()
                return
            yield SystemMessage()
            if self.options.session.error:
                return
            input = {'tool_name': query_tool, 'tool_input': {'data': {'synthetic': True, 'limit': 100}}, 'tool_response': response}
            assert (await self.options.session.guard_tool(input))['hookSpecificOutput']['permissionDecision'] == 'allow'
            await self.options.session.capture(input)
            if attack:
                bad = input | {'tool_name': fetch_tool if attack == 'fetch' else query_tool}
                decision = await self.options.session.guard_tool(bad)
                assert decision['hookSpecificOutput']['permissionDecision'] == 'deny'
            yield ResultMessage()

    async def connected(client):
        pass

    async def list_tools(allow):
        return (query_tool, fetch_tool, delete_tool)

    async def receive(client, session):
        async for message in client.receive_response():
            if isinstance(message, SystemMessage):
                if set(message.data['tools']) != {query_tool, fetch_tool}:
                    raise normal.NotionReadError('notion', 'tool_exposure')
                session.tool_exposure_verified = True
            if session.error:
                raise session.error
            if isinstance(message, ResultMessage) and message.is_error:
                raise normal.NotionReadError('notion', 'session_failed')

    for key, value in dict(ReadSession=ReadSession, fetch_pages=fetch_pages, build_options=build_options,
                           QUERY_TOOL=query_tool, FETCH_TOOL=fetch_tool, _query_arguments=lambda _: {'data': {'synthetic': True, 'limit': 100}},
                           _wait_for_mcp_connected=connected, _list_server_tools=list_tools,
                           _receive_read_response=receive).items():
        monkeypatch.setattr(notion, key, value, raising=False)
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', SimpleNamespace(ClaudeSDKClient=Client, ResultMessage=ResultMessage, SystemMessage=SystemMessage))
    return allow, events


@pytest.mark.parametrize('person', [False, True])
def test_live_fake_query_only_and_no_raw_values(out, monkeypatch, person):
    allow, events = fake_live(monkeypatch, person=person)
    result = asyncio.run(s.probe_live(allow))
    assert events == ['fetch_pages', 'build_options', 'query']
    assert result.fetch_code == 'unknown_property'
    assert result.status == 'PASS'
    assert result.contract.validation_code == ('person_property_present' if person else 'ok')
    assert result.page_hash == hashlib.sha256(allow.entries[0].page_id.encode('utf-8')).hexdigest()[:8]
    assert 'PRIVATE_OTHER_FIELD' not in result.property_names
    payload = json.dumps(asdict(result), ensure_ascii=False)
    assert 'PRIVATE_' not in payload and allow.entries[0].page_id not in payload
    assert not list(out.iterdir())


def test_live_failure_report_and_no_error_details(out, monkeypatch):
    allow, _ = fake_live(monkeypatch, failed=True)
    path = out / 'allow.json'
    path.write_text(allow.model_dump_json(), encoding='utf-8')
    target = out / 'live'
    assert s.main(['--mode', 'live', '--allowlist', str(path), '--out', str(target)]) == 2
    text = (target / 'report.json').read_text(encoding='utf-8')
    assert 'session_failed' in text
    assert 'PRIVATE_' not in text and allow.entries[0].page_id not in text
    report = json.loads(text)
    assert report['sections']['미검증']


def test_live_success_report_never_contains_row_values(out, monkeypatch):
    allow, _ = fake_live(monkeypatch)
    path = out / 'allow.json'
    path.write_text(allow.model_dump_json(), encoding='utf-8')
    target = out / 'live-success'
    assert s.main(['--mode', 'live', '--allowlist', str(path), '--out', str(target)]) == 0
    for report in (target / 'report.json', target / 'report.md'):
        text = report.read_text(encoding='utf-8')
        assert 'PRIVATE_' not in text and allow.entries[0].page_id not in text
        assert allow.data_source_id not in text
    header = json.loads((target / 'report.json').read_text(encoding='utf-8'))['header']
    assert datetime.fromisoformat(header['observed_at']).utcoffset().total_seconds() == 9 * 3600
    assert header['model_mode'] == 'tool_runner_only'


def test_live_missing_sdk_is_redacted_error(out, monkeypatch):
    allow, _ = fake_live(monkeypatch)
    monkeypatch.setitem(sys.modules, 'claude_agent_sdk', None)
    result = asyncio.run(s.probe_live(allow))
    assert result.status == 'ERROR'
    assert result.query_code == 'live_dependency_missing'
    assert result.property_names == ()


def test_fetch_transport_failure_cannot_be_reported_as_pass(monkeypatch):
    import recon.notion as notion
    allow, _ = fake_live(monkeypatch)
    async def failure(allow):
        raise normal.NotionReadError('notion', 'mcp_unavailable')
    monkeypatch.setattr(notion, 'fetch_pages', failure)
    result = asyncio.run(s.probe_live(allow))
    assert result.fetch_code == 'mcp_unavailable'
    assert result.status == 'ERROR'


def test_live_rejects_wrong_allowlist_before_sdk(out, monkeypatch):
    allow, events = fake_live(monkeypatch)
    bad_entry = allow.entries[0].model_copy(update={'doc_id': 'other-page'})
    result = asyncio.run(s.probe_live(allow.model_copy(update={'entries': (bad_entry,)})))
    assert result.query_code == 'invalid_allowlist'
    assert events == []


def test_boundary_failure_produces_exit_one(out, monkeypatch):
    from dataclasses import replace
    original = s.boundary_cases
    def broken(*args):
        cases = original(*args)
        return [replace(cases[0], passed=False), *cases[1:]]
    monkeypatch.setattr(s, 'boundary_cases', broken)
    target = out / 'boundary-failure'
    assert s.main(['--mode', 'synthetic', '--out', str(target)]) == 1
    report = json.loads((target / 'report.json').read_text(encoding='utf-8'))
    assert report['sections']['합성 fixture 검사']['status'] == 'FAIL'


def test_input_outside_checkout_is_rejected_before_read(out, tmp_path, monkeypatch):
    outside = tmp_path.parent / 'e827-forbidden-input.json'
    original = Path.read_text
    def read(path, *args, **kwargs):
        assert path != outside, 'unselected input was read'
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', read)
    assert s.main(['--mode', 'live', '--allowlist', str(outside), '--out', str(out / 'rejected')]) == 2


def test_junction_rejected_before_input_read(out, monkeypatch):
    file = out / 'junction.json'
    file.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(s, '_is_junction', lambda path: path == file)
    with pytest.raises(ValueError, match='invalid_path'):
        s._select_input(file)


@pytest.mark.parametrize('attack', ['fetch', 'second_query'])
def test_query_only_session_denies_fetch_and_repeat(monkeypatch, attack):
    allow, _ = fake_live(monkeypatch, attack=attack)
    result = asyncio.run(s.probe_live(allow))
    assert result.status == 'ERROR'
    assert result.query_code == 'tool_denied:query_only'
    assert result.property_names == ()


def test_fixture_hash_covers_body_and_metadata(monkeypatch):
    original = s.fixture_hash()
    monkeypatch.setattr(s, 'SYNTHETIC_BODY', s.SYNTHETIC_BODY + 'changed')
    assert s.fixture_hash() != original
    second = s.fixture_hash()
    monkeypatch.setattr(s, 'SYNTHETIC_VERSIONS', (s.SYNTHETIC_VERSIONS[0] | {'access_scope': 'code_only'},))
    assert s.fixture_hash() != second


def test_live_output_independent_of_recon_root(tmp_path, monkeypatch):
    # Leave recon.OUT_ROOT untouched: it points at a different, real checkout.
    assert normal.OUT_ROOT != tmp_path / 'out'
    monkeypatch.setattr(eq, '_checkout_roots', lambda: (tmp_path,))
    monkeypatch.setattr(s, 'OUT_ROOT', tmp_path / 'out', raising=False)
    allow, _ = fake_live(monkeypatch)
    path = tmp_path / 'allow.json'
    path.write_text(allow.model_dump_json(), encoding='utf-8')
    assert s.main(['--mode', 'live', '--allowlist', str(path), '--out', str(tmp_path / 'out/run')]) == 0
    assert (tmp_path / 'out/run/report.json').is_file()


def test_yaml_parse_error_returns_two_without_identifiers(out, capsys):
    path = out / 'invalid.yaml'
    path.write_text('data_source_id: [PRIVATE_PAGE_ID\n', encoding='utf-8')
    assert s.main(['--mode', 'live', '--allowlist', str(path), '--out', str(out / 'invalid-input')]) == 2
    captured = capsys.readouterr()
    assert 'PRIVATE_PAGE_ID' not in captured.err + captured.out


def test_missing_allowlist_rejected_on_new_empty_output(out):
    target = out / 'missing-allowlist'
    assert not target.exists()
    assert s.main(['--mode', 'live', '--out', str(target)]) == 2
    assert not target.exists()


def test_b4_prefilter_audit_and_label(out):
    cases = s.boundary_cases(s.build_fixture(out / 'audit-fixture'), {s.DOC_ID})
    assert cases[3].prefilter_audit is not None
    assert '도구 필터 적용' in cases[3].filter_note
    assert cases[3].audit['not_allowlisted'] == 0


def test_output_uses_selected_ancestor_spelling(out, monkeypatch):
    original = s._select_input
    calls = []
    def selected(path):
        result = original(path)
        calls.append(result)
        return result
    monkeypatch.setattr(s, '_select_input', selected)
    assert s._output(out / 'new/sub') == out / 'new/sub'
    assert out in calls


def test_runtime_sha_from_two_temporary_git_repos(tmp_path, monkeypatch):
    import subprocess
    import recon
    def repository(name):
        root = tmp_path / name
        root.mkdir()
        def git(*args):
            return subprocess.run(['git', '-C', str(root), *args], check=True, capture_output=True, encoding='utf-8').stdout.strip()
        git('init', '-q')
        # Only temporary repositories are written; the project Git state is untouched.
        git('-c', 'user.name=Synthetic', '-c', 'user.email=synthetic@example.com', 'commit', '-q', '--allow-empty', '-m', name)
        return root, git('rev-parse', '--short', 'HEAD')
    local, local_sha = repository('eval-repo')
    live, live_sha = repository('recon-repo')
    monkeypatch.setattr(s, 'ROOT', local, raising=False)
    monkeypatch.setattr(recon, '__file__', str(live / 'src/recon/__init__.py'))
    (live / 'src/recon').mkdir(parents=True)
    assert s.runtime_shas() == {'base_sha': local_sha, 'live_sha': live_sha}
    monkeypatch.setattr(s, 'ROOT', tmp_path / 'missing')
    assert s.runtime_shas()['base_sha'] == 'unknown'


def test_output_rebuilds_from_selected_ancestor(out, monkeypatch):
    canonical = out / 'canonical'
    canonical.mkdir()
    original = s._select_input
    monkeypatch.setattr(s, '_select_input', lambda path: canonical if path == out else original(path))
    assert s._output(out / 'new') == canonical / 'new'


@pytest.mark.parametrize('exposed', [('query', 'fetch', 'delete'), ('query',)])
def test_live_rejects_unexpected_tool_exposure(monkeypatch, exposed):
    allow, _ = fake_live(monkeypatch, exposed=exposed)
    result = asyncio.run(s.probe_live(allow))
    assert result.status == 'ERROR'
    assert result.query_code == 'tool_exposure'


@pytest.mark.parametrize('attack', [None, 'before_init'])
def test_real_e824_read_session_and_exposure_protocol(monkeypatch, attack):
    import importlib.util
    import recon.notion as notion
    source = _e824_source()
    file = source / 'recon/notion.py'
    monkeypatch.syspath_prepend(str(source))
    spec = importlib.util.spec_from_file_location('recon._e827_review_notion', file)
    real = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(real)
    allow, events = fake_live(monkeypatch, attack=attack)
    # Keep the real superclass guard and response protocol; translate only fake
    # tool identifiers/arguments so the test never connects to an MCP server.
    monkeypatch.setattr(real, '_query_arguments', notion._query_arguments)
    monkeypatch.setattr(notion, 'ReadSession', real.ReadSession)
    monkeypatch.setattr(notion, '_receive_read_response', real._receive_read_response)
    result = asyncio.run(s.probe_live(allow))
    if attack is None:
        assert result.status == 'PASS'
        assert result.contract.validation_code == 'ok'
    else:
        assert result.status == 'ERROR'
        assert result.query_code == 'tool_exposure_unverified'
    assert events == ['fetch_pages', 'build_options', 'query']


def test_query_constants_used_by_hash_and_search(out, monkeypatch):
    original = s.fixture_hash()
    monkeypatch.setattr(s, 'QUERY_KEYWORDS', ('보안',))
    monkeypatch.setattr(s, 'QUERY_TOP_K', 1)
    assert s.fixture_hash() != original
    seen = []
    search = s.run_scenario
    def run(kb, scenario):
        seen.append(scenario.query.keywords)
        return search(kb, scenario)
    monkeypatch.setattr(s, 'run_scenario', run)
    s.boundary_cases(s.build_fixture(out / 'constant-fixture'), {s.DOC_ID})
    assert seen and all(keywords == ('보안',) for keywords in seen)


def test_legacy_parent_cannot_allow_query_before_exposure(monkeypatch):
    allow, _ = fake_live(monkeypatch, attack='before_init')
    result = asyncio.run(s.probe_live(allow))
    assert result.status == 'ERROR'
    assert result.query_code == 'tool_exposure_unverified'


def test_cross_worktree_main_with_actual_recon_import(tmp_path):
    import subprocess
    source = _e824_source()
    code = '''
import json
from pathlib import Path
import runpy
import sys
import pytest
import recon
from recon import notion, notion_normalize
from eval import kms_security_page as s, equivalence as eq
assert Path(recon.__file__).is_relative_to(Path(sys.argv[1]))
real_session, real_receive = notion.ReadSession, notion._receive_read_response
helper = runpy.run_path(sys.argv[2])['fake_live']
root = Path(sys.argv[3])
with pytest.MonkeyPatch.context() as patch:
    patch.setattr(s, 'OUT_ROOT', root / 'out')
    patch.setattr(eq, '_checkout_roots', lambda: (root,))
    assert notion_normalize.OUT_ROOT != s.OUT_ROOT
    allow, _ = helper(patch)
    patch.setattr(notion, 'ReadSession', real_session)
    patch.setattr(notion, '_receive_read_response', real_receive)
    path = root / 'allow.json'
    path.write_text(allow.model_dump_json(), encoding='utf-8')
    assert s.main(['--mode', 'live', '--allowlist', str(path), '--out', str(root / 'out/live')]) == 0
    report = json.loads((root / 'out/live/report.json').read_text(encoding='utf-8'))
    assert report['sections']['실조회 관찰']['status'] == 'PASS'
'''
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join((str(source), str(s.ROOT)))
    result = subprocess.run([sys.executable, '-c', code, str(source), str(Path(__file__).resolve()), str(tmp_path)],
                            env=env, capture_output=True, encoding='utf-8')
    assert result.returncode == 0, result.stderr


def test_b4_prefilter_audit_detects_candidate_before_tool_filter(out, monkeypatch):
    from dataclasses import replace
    original = s.run_scenario
    def bypass_doc_query(kb, scenario):
        if scenario.id == 'B4':
            scenario = replace(scenario, query=scenario.query.model_copy(update={'doc_ids': ()}))
        return original(kb, scenario)
    monkeypatch.setattr(s, 'run_scenario', bypass_doc_query)
    case = s.boundary_cases(s.build_fixture(out / 'prefilter-detection'), {s.DOC_ID})[3]
    assert case.prefilter_audit['not_allowlisted'] > 0
    assert case.audit['not_allowlisted'] == 0
    assert case.passed


def test_pr_r4_filtered_only_leak_fails_synthetic_cli(out, monkeypatch):
    from dataclasses import replace
    original = s.run_scenario
    def injected(kb, scenario):
        result = original(kb, scenario)
        if scenario.id == 'B1':
            source = result.documents[0]
            candidate = source.model_copy(update={'doc_id': 'synthetic-extra',
                'ref': f'kms:synthetic-extra@{source.version}'})
            return replace(result, filtered_documents=(*result.filtered_documents, candidate))
        return result
    monkeypatch.setattr(s, 'run_scenario', injected)
    destination = out / 'filtered-only-leak'
    assert s.main(['--mode', 'synthetic', '--out', str(destination)]) == 1
    report = json.loads((destination / 'report.json').read_text(encoding='utf-8'))
    section = report['sections']['합성 fixture 검사']
    assert section['status'] == 'FAIL'
    case = next(case for case in section['cases'] if case['id'] == 'B1')
    assert case['audit']['total'] == 0
    assert case['audit']['filtered_documents_only']['total'] > 0
    assert not case['passed']
