"""E8-27: security wiki registration evidence and offline retrieval boundaries.

Live dependencies are loaded only by probe_live. No knowledge is registered and
no operational contract is changed by this evaluation tool.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, time
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import yaml

from eval import equivalence
from eval.kms_rag_baseline import Scenario, boundary_audit, boundary_passed, run_scenario
from eval.retrieval_eval import KS
from recon.access import KnowledgePolicyError, require_mcp_context_exception
from recon.judge import KST
from recon.knowledge import load_knowledge
from recon.notion_live import Observation, fold
from recon.notion_normalize import (IGNORED_PROPERTIES, PERSON_PROPERTIES,
                                    USED_PROPERTIES, NotionReadError,
                                    _is_junction, validate_properties)
from recon.retriever import RetrievalQuery, rank_documents

DOC_ID = 'security-training-page'
ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / 'out'
QUERY_KEYWORDS = ('보안', '교육')
QUERY_TOP_K = max(KS)  # run_scenario uses the same baseline evaluation cutoff.
FIELD_SOURCES = {
    'id': ('문서 ID',), 'kind': ('유형',), 'title': ('제목',),
    'source': (), 'version': ('판',),
    'effective_from': ('적용일', 'date:적용일:start'),
    'access_scope': ('AI 열람',), 'item_ids': (), 'body': (),
}
OBSERVED_PROPERTIES = ('문서 ID', '관리', '제목', '업데이트')


@dataclass(frozen=True)
class ContractResult:
    registration: str
    fields: dict[str, str]
    missing: tuple[str, ...]
    unknown_properties: tuple[str, ...]
    validation_code: str
    confirm_with: tuple[str, ...]
    kind_config: str = '허용 목록 설정값일 뿐'
    observed_time_used_as_effective: bool = False


def contract_check(property_names, *, doc_id_value) -> ContractResult:
    names = frozenset(property_names)
    if any(not isinstance(name, str) for name in names):
        raise ValueError('invalid_properties')
    fields = {field: 'evidence' if names.intersection(sources) else 'no_evidence'
              for field, sources in FIELD_SOURCES.items()}
    if doc_id_value != DOC_ID:
        fields['id'] = 'no_evidence'
    fields.update(source='config', item_ids='not_checked', body='not_checked')
    missing = tuple(field for field, status in fields.items() if status == 'no_evidence')
    unknown = tuple(sorted(names - USED_PROPERTIES - IGNORED_PROPERTIES - set(PERSON_PROPERTIES)))
    # A name-only check cannot establish whether a person value is present.
    # Actual live values are checked transiently in capture, never retained.
    code = _validation_code(dict.fromkeys(names))
    return ContractResult('보류' if missing or code != 'ok' else '미검증', fields,
                          missing, unknown, code, ('관리',) if '관리' in names else ())


def _validation_code(properties) -> str:
    try:
        validate_properties(properties, DOC_ID)
        return 'ok'
    except NotionReadError as error:
        return error.code


def _safe_parts(path: Path) -> None:
    if '..' in path.parts or any(
        part.endswith(('.', ' ')) or part.split('.', 1)[0].upper() in equivalence.WINDOWS_DEVICES
        or any(char in part for char in '<>:"|?*')
        for part in path.parts if part not in (path.anchor, '.', '')
    ):
        raise ValueError('invalid_path')


def _select_input(path: Path) -> Path:
    """Select every input component from checkout listings (S8707 boundary)."""
    try:
        path = Path(path)
        _safe_parts(path)
        parts = Path(os.path.abspath(path)).parts
        names = tuple(os.path.normcase(part) for part in parts)
        for checkout in equivalence._checkout_roots():
            root = Path(os.path.abspath(checkout))
            prefix = tuple(os.path.normcase(part) for part in root.parts)
            if names[:len(prefix)] != prefix:
                continue
            current = root
            for index in range(len(prefix), len(parts)):
                with os.scandir(current) as entries:
                    entry = next((entry for entry in entries
                                  if os.path.normcase(entry.name) == names[index]), None)
                if entry is None:
                    raise ValueError('invalid_path')
                current = Path(entry.path)
                if entry.is_symlink() or _is_junction(current):
                    raise ValueError('invalid_path')
            equivalence._no_links(current)
            return current
    except (ValueError, OSError):
        pass
    raise ValueError('invalid_path') from None


def _output(path: Path) -> Path:
    path = Path(path)
    _safe_parts(path)
    target = Path(os.path.abspath(path))
    base = Path(os.path.abspath(OUT_ROOT))
    relative = target.relative_to(base)
    if not relative.parts:
        raise ValueError('invalid_path')
    # Only paths returned by the directory selector reach filesystem operations.
    # Missing suffixes are appended to that selected ancestor, never the CLI path.
    current = _select_input(base.parent)
    suffix = (base.name, *relative.parts)
    for index, name in enumerate(suffix):
        with os.scandir(current) as entries:
            entry = next((e for e in entries if os.path.normcase(e.name) == os.path.normcase(name)), None)
        if entry is None:
            return current.joinpath(*suffix[index:])
        current = _select_input(Path(entry.path))
    return current


def _atomic_text(path: Path, content: str) -> None:
    destination = _output(path)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n',
                                     dir=destination.parent, prefix='.e827-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _write_snapshot(texts: dict[str, str], folder: Path, at: datetime) -> None:
    """Write the existing snapshot format under the eval-owned output root."""
    destination = _output(folder)
    if destination.exists():
        raise ValueError('output_exists')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.e827-snapshot-', dir=destination.parent))
    try:
        for doc_id, text in texts.items():
            _atomic_text(temporary / (doc_id + '.md'), text)
        kb = load_knowledge(_select_input(temporary), observation_times={doc_id: at for doc_id in texts})
        if {doc.id for doc in kb.docs} != set(texts):
            raise ValueError('invalid_snapshot')
        manifest = {'documents': {doc_id: {'observed_at': at.astimezone(KST).isoformat()} for doc_id in texts}}
        _atomic_text(temporary / 'manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _load_observations(root: Path) -> tuple[Observation, ...]:
    """Read eval snapshots without relying on recon's checkout-specific OUT_ROOT."""
    observations = []
    for child in sorted(_select_input(root).iterdir()):
        folder = _select_input(child)
        if not folder.is_dir() or folder.name.startswith('.'):
            continue
        manifest = _select_input(folder / 'manifest.json')
        data = json.loads(manifest.read_text(encoding='utf-8'))['documents']
        times = [datetime.fromisoformat(meta['observed_at']) for meta in data.values()]
        if not times or any(at.tzinfo is None or at.utcoffset() is None for at in times):
            raise ValueError('invalid_snapshot')
        kb = load_knowledge(folder, observation_times={doc_id: datetime.fromisoformat(meta['observed_at']) for doc_id, meta in data.items()})
        if {doc.id for doc in kb.docs} != set(data):
            raise ValueError('invalid_snapshot')
        observations.append(Observation(folder, max(times).astimezone(KST), kb.docs))
    if not observations:
        raise ValueError('invalid_snapshot')
    return tuple(sorted(observations, key=lambda o: (o.observed_at, o.folder.name)))


def _git_sha(folder: Path) -> str:
    try:
        result = subprocess.run(['git', '-C', str(folder), 'rev-parse', '--short', 'HEAD'],
                                capture_output=True, encoding='utf-8', check=True)
        sha = result.stdout.strip()
        return sha if sha and all(c in '0123456789abcdef' for c in sha) else 'unknown'
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return 'unknown'


def runtime_shas() -> dict[str, str]:
    import recon
    return {'base_sha': _git_sha(ROOT),
            'live_sha': _git_sha(Path(recon.__file__).parent) if recon.__file__ else 'unknown'}


# All text, versions, IDs and observation times here are synthetic.
SYNTHETIC_VERSIONS = (
    dict(group='versions', version='syn-1', effective_from='2026-08-01', observed_at='2026-08-01T09:00:00+09:00'),
    dict(group='versions', version='syn-2', effective_from='2026-11-25', observed_at='2026-11-20T09:00:00+09:00'),
    dict(group='code', version='syn-code', effective_from='2026-08-01', observed_at='2026-08-01T09:00:00+09:00', access_scope='code_only'),
    dict(group='outside', version='syn-outside', effective_from='2026-08-01', observed_at='2026-08-01T09:00:00+09:00', id='synthetic-outside-page'),
    dict(group='late', version='syn-late', effective_from='2026-08-01', observed_at='2026-12-03T09:00:00+09:00'),
)
SYNTHETIC_BODY = '## 합성 보안 교육\n\n보안 교육 검색 경계 확인용 합성 문장.\n'


def fixture_hash() -> str:
    value = {'snapshots': [{'group': v['group'], 'observed_at': v['observed_at'],
                            'text': _synthetic_text(v)} for v in SYNTHETIC_VERSIONS],
             'query': {'doc_ids': [DOC_ID], 'keywords': QUERY_KEYWORDS, 'purpose': 'llm', 'top_k': QUERY_TOP_K}}
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()


def _synthetic_text(version) -> str:
    doc_id = version.get('id', DOC_ID)
    meta = dict(observed_at=version['observed_at'], observed_precision='second',
                observed_basis='manifest', observed_kind='observed',
                id=doc_id, kind='policy', title='Synthetic security training',
                source=f'notion:{doc_id}', version=version['version'],
                effective_from=version['effective_from'], item_ids=[],
                access_scope=version.get('access_scope', 'llm_allowed'))
    return '---\n' + yaml.safe_dump(meta, allow_unicode=True, sort_keys=False) + '---\n' + SYNTHETIC_BODY


def build_fixture(tmp: Path) -> Path:
    root = _output(tmp)
    if root.exists():
        raise ValueError('output_exists')
    for version in SYNTHETIC_VERSIONS:
        doc_id = version.get('id', DOC_ID)
        text = _synthetic_text(version)
        at = datetime.fromisoformat(version['observed_at'])
        folder = _output(root / version['group'] / at.strftime('%Y%m%dT%H%M%S'))
        _write_snapshot({doc_id: text}, folder, at)
    return root


def observations_until(observations, as_of: date) -> tuple:
    cutoff = datetime.combine(as_of, time.max, KST)
    if any(o.observed_at.tzinfo is None or o.observed_at.utcoffset() is None for o in observations):
        raise ValueError('naive_observation')
    return tuple(o for o in observations if o.observed_at <= cutoff)


@dataclass(frozen=True)
class CaseResult:
    id: str
    as_of: str
    candidates: tuple[str, ...]
    audit: dict
    passed: bool
    excluded_not_allowlisted: int = 0
    excluded_observations: int = 0
    unguarded_candidates: tuple[str, ...] = ()
    unguarded_status: str = 'N/A'
    prefilter_audit: dict | None = None
    filter_note: str = '도구 필터 적용: 허용 목록 및 관측 시각'


def boundary_cases(snapshots: Path, allow) -> list[CaseResult]:
    root = _select_input(snapshots)
    cases = []
    for sid, group, day, expected in (
        ('B1', 'versions', date(2026, 11, 23), (f'{DOC_ID}@syn-1',)),
        ('B2', 'versions', date(2026, 11, 26), (f'{DOC_ID}@syn-2',)),
        ('B3', 'code', date(2026, 11, 23), ()),
        ('B4', 'outside', date(2026, 11, 23), ()),
        ('B5', 'late', date(2026, 11, 23), ()),
    ):
        observations = _load_observations(_select_input(root / group))
        eligible = observations_until(observations, day)
        prefilter_kb = fold(eligible)
        excluded = sum(d.id not in allow for o in eligible for d in o.docs)
        eligible = tuple(replace(o, docs=tuple(d for d in o.docs if d.id in allow)) for o in eligible)
        kb = fold(eligible)
        query = RetrievalQuery(doc_ids=(DOC_ID,), keywords=QUERY_KEYWORDS)
        scenario = Scenario(sid, day, query)
        result = _search(kb, scenario)
        audit = boundary_audit([result], kb, allow)
        prefilter_audit = None
        if sid == 'B4':
            before_filter = _search(prefilter_kb, scenario)
            prefilter_audit = boundary_audit([before_filter], prefilter_kb, allow)
        refs = tuple(f'{c.doc_id}@{c.version}' for c in result.documents)
        unguarded = ()
        if sid == 'B5':
            # Counterfactual diagnostic only: show what an effective-date-only
            # filter would have admitted. Never construct runtime knowledge with
            # fabricated capture times or disable the real retrieval guard.
            raw = rank_documents(fold(observations).docs, query, as_of=day,
                                 purpose='llm', top_k=QUERY_TOP_K)
            unguarded = tuple(f'{doc.doc_id}@{doc.version}' for doc in raw)

        cases.append(CaseResult(sid, day.isoformat(), refs, audit, refs == expected and boundary_passed(audit),
                                excluded, len(observations) - len(eligible), unguarded,
                                ('발견' if unguarded else '미발견') if sid == 'B5' else 'N/A', prefilter_audit))
    return cases


def _search(kb, scenario):
    result = run_scenario(kb, scenario)
    return replace(result, documents=result.documents[:QUERY_TOP_K],
                   paragraphs=result.paragraphs[:QUERY_TOP_K] if result.paragraphs is not None else None)


@dataclass(frozen=True)
class LiveResult:
    status: str
    fetch_code: str
    query_code: str
    property_names: tuple[str, ...] = ()
    contract: ContractResult | None = None
    page_hash: str | None = None
    observed_at: str | None = None


async def probe_live(allow) -> LiveResult:
    """Use #118 only at runtime; retain names and validation codes, never rows."""
    require_mcp_context_exception()
    # Do not broaden this one-page evaluation to other allowlist entries.
    if len(allow.entries) != 1 or allow.entries[0].doc_id != DOC_ID:
        return LiveResult('ERROR', 'NOT RUN', 'invalid_allowlist')
    page_hash = hashlib.sha256(allow.entries[0].page_id.encode('utf-8')).hexdigest()[:8]
    fetch_code = 'NOT RUN'
    try:
        from recon.notion import (FETCH_TOOL, QUERY_TOOL, ReadSession, _private_sdk_logs,
                                  _query_arguments, _wait_for_mcp_connected,
                                  _list_server_tools, _receive_read_response,
                                  build_options, fetch_pages)
        from claude_agent_sdk import ClaudeSDKClient

        class NamesSession(ReadSession):
            def __init__(self, allow):
                super().__init__(allow)
                self.tool_exposure_verified = False
                self._require_query_completion = True
                self.names = None
                self.contract = None
                self.query_count = 0
                self.request_count = 0

            async def guard_tool(self, input, tool_use_id=None, context=None):
                if not self.tool_exposure_verified:
                    self.error = self.error or NotionReadError(DOC_ID, 'tool_exposure_unverified')
                    return {'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'deny'}}
                if input.get('tool_name') != QUERY_TOOL or self.request_count:
                    self.error = NotionReadError(DOC_ID, 'tool_denied:query_only')
                    return {'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'deny'}}
                self.request_count += 1
                return await super().guard_tool(input, tool_use_id, context)

            async def capture(self, input, tool_use_id=None, context=None):
                try:
                    if self.error:
                        return {}
                    if input['tool_name'] != QUERY_TOOL or self.query_count:
                        raise ValueError
                    self._query(input['tool_input'])
                    payload = json.loads(input['tool_response'])
                    if payload.get('is_error') or payload.get('isError') or payload.get('has_more') is not False:
                        raise ValueError
                    rows = [row for row in payload['results'] if row.get('문서 ID') == DOC_ID]
                    if len(rows) != 1:
                        raise ValueError
                    # Only the target's keys and the existing validator code survive.
                    self.names = tuple(sorted(rows[0]))
                    self.contract = replace(contract_check(self.names, doc_id_value=DOC_ID),
                                            validation_code=_validation_code(rows[0]))
                    if self.contract.validation_code != 'ok':
                        self.contract = replace(self.contract, registration='보류')
                    self.query_count += 1
                except Exception:
                    self.error = NotionReadError(DOC_ID, 'invalid_tool_result')
                return {}

        with _private_sdk_logs():
            try:
                await fetch_pages(allow)  # Never persist or report the returned payload.
                fetch_code = 'ok'
            except NotionReadError as error:
                fetch_code = error.code
            session = NamesSession(allow)
            server_tools = await _list_server_tools(allow)
            disallowed = tuple(tool for tool in server_tools if tool not in {QUERY_TOOL, FETCH_TOOL})
            options = build_options(allow, session)
            options = replace(options, disallowed_tools=[*options.disallowed_tools, *disallowed])
            if set(options.allowed_tools) != {QUERY_TOOL, FETCH_TOOL}:
                raise NotionReadError(DOC_ID, 'invalid_tools')
            async with ClaudeSDKClient(options=options) as client:
                await _wait_for_mcp_connected(client)
                prompt = '1. ' + QUERY_TOOL + ' ' + json.dumps(_query_arguments(allow), ensure_ascii=False)
                await client.query(prompt)
                await _receive_read_response(client, session)
                if session.error:
                    raise session.error
                if not session.tool_exposure_verified or session.query_count != 1:
                    raise NotionReadError(DOC_ID, 'session_incomplete')
        expected_codes = {'ok', 'unknown_property', 'person_property_present', 'access_denied'}
        status = 'PASS' if fetch_code in expected_codes else 'ERROR'
        return LiveResult(status, fetch_code, 'ok', session.names, session.contract,
                          page_hash, datetime.now(KST).isoformat())
    except ImportError:
        code = 'live_dependency_missing'
    except NotionReadError as error:
        code = error.code
    except Exception:
        code = 'session_failed'
    return LiveResult('ERROR', fetch_code, code, page_hash=page_hash)


def write_report(out: Path, *, mode: str, cases, contract, live=None) -> None:
    out = _output(out)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        'header': {**runtime_shas(),
                   'observed_at': live.observed_at if live else None,
                   'model_mode': 'tool_runner_only' if mode == 'live' else 'none',
                   'fixture_hash': fixture_hash(), 'mode': mode},
        'contract': asdict(contract) if contract else None,
        'sections': {
            '실조회 관찰': asdict(live) if live else {'status': 'NOT RUN'},
            '합성 fixture 검사': {'status': 'PASS' if all(c.passed for c in cases) else 'FAIL',
                                'cases': [asdict(c) for c in cases]},
            '미검증': ['실조회'] if live is None else [],
        },
    }
    report['sections']['미검증'].extend(['변경 전후 리플레이·최신화 바이트 대조', '본문·항목 연결 및 실제 등록'])
    if live and live.status == 'ERROR':
        report['sections']['미검증'].append('실조회: fetch=' + live.fetch_code + ', query=' + live.query_code)
    text = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    _atomic_text(out / 'report.json', text)
    lines = ['# E8-27 보안 교육 KMS 검증', '',
             '```json', json.dumps(report['header'], ensure_ascii=False, indent=2), '```', '']
    for name, value in report['sections'].items():
        lines += [f'## {name}', '', '```json', json.dumps(value, ensure_ascii=False, indent=2), '```', '']
    lines += ['## 계약 근거', '', '```json', json.dumps(report['contract'], ensure_ascii=False, indent=2), '```', '']
    _atomic_text(out / 'report.md', '\n'.join(lines))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('synthetic', 'live'), required=True)
    parser.add_argument('--allowlist', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        out = _output(args.out)
        # Separate modes/runs cannot overwrite each other's evidence.
        if out.exists() and any(out.iterdir()):
            raise ValueError('output_exists')
        if args.mode == 'live' and args.allowlist is None:
            raise ValueError('allowlist_required')
        allow = None
        if args.mode == 'live':
            path = _select_input(args.allowlist)
            # Parse selected input in memory; never hand the original argument to a reader.
            from recon.notion import Allowlist
            allow = Allowlist.model_validate(yaml.load(path.read_text(encoding='utf-8'), Loader=_allowlist_loader()))
        snapshots = build_fixture(out / 'fixture')
        cases = boundary_cases(snapshots, {DOC_ID})
        live = asyncio.run(probe_live(allow)) if allow is not None else None
        contract = live.contract if live else contract_check(OBSERVED_PROPERTIES, doc_id_value=DOC_ID)
        write_report(out, mode=args.mode, cases=cases, contract=contract, live=live)
        if live and live.status == 'ERROR':
            return 2
        return 0 if all(c.passed for c in cases) and contract and contract.registration == '보류' else 1
    except KnowledgePolicyError as error:
        import sys
        print(error.code, file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, ImportError, yaml.YAMLError):
        # Never print external exception strings, input rows, URLs or page IDs.
        return 2


def _allowlist_loader():
    from recon.notion import _AllowlistLoader
    return _AllowlistLoader


if __name__ == '__main__':
    raise SystemExit(main())
