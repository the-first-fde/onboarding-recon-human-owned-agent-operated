"""E8-10: 허용된 원본 세 개로 시점별 KMS 문서 다섯 개를 생성한다."""
from __future__ import annotations

import argparse
from collections.abc import Iterable
import csv
from dataclasses import dataclass
from datetime import date
import io
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import NoReturn

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = ROOT / 'data'
sys.path.insert(0, str(ROOT / 'src'))
from recon.item_ids import is_item_id
from recon.knowledge import KnowledgeError, KnowledgePolicyError, load_knowledge  # noqa: E402

VERSIONS = ('v3', 'v3.1', 'v3.2')
DOCUMENT_NAMES = frozenset({
    'onboarding-checklist_v3.md', 'onboarding-checklist_v3.1.md',
    'onboarding-checklist_v3.2.md', 'ai-security-guide_2026-11-18.md',
    'ga-procedure_2026-08-27.md',
})
REFERENCE_EVIDENCE_VERSIONS = {'ai-security-guide': 'v3.2', 'ga-procedure': 'v3.1'}
OBSERVATIONS = {
    ('onboarding-checklist', 'v3'): ('2026-07-01T00:00:00+09:00', 'month', '변경기록 1절 v3 시기'),
    ('onboarding-checklist', 'v3.1'): ('2026-09-03T00:00:00+09:00', 'day', '노션 수정기록 예시 · 변경기록 2절'),
    ('onboarding-checklist', 'v3.2'): ('2026-11-19T00:00:00+09:00', 'day', '노션 수정기록 예시 · 흐름표 11-19'),
    ('ai-security-guide', '2026-11-18'): ('2026-11-18T00:00:00+09:00', 'day', '흐름표 11-18 메일 · 가이드 1부'),
    ('ga-procedure', '2026-08-27'): ('2026-09-03T00:00:00+09:00', 'day', '흐름표 09-03 대면 전달 · 변경기록 3절'),
}
TITLES = {
    'onboarding-checklist': '02 온보딩 체크리스트 양식',
    'ai-security-guide': '00/05 AI 사용과 보안 가이드 · 전사 보안 수칙 공지',
    'ga-procedure': '총무 절차 변경 공지',
}
FIELDS = ('항목ID', '기준일', '항목', '담당', '함께', '조건', '완료 기준', '안내 문서', '비고')
SUMMARY = '이 판 내용(변경기록 요약)'
CHANGE_FIELDS = ('날짜', '판', '근거', '항목 ID', '추가/수정', '변경 전', '변경 후')
META_FIELDS = ('id', 'kind', 'title', 'source', 'version', 'effective_from',
               'effective_to', 'item_ids', 'access_scope', 'observed_at',
               'observed_basis', 'observed_precision', 'observed_kind')


class BuildError(ValueError):
    """원문 대신 경로 · 절 · 필드만 전달한다."""


def fail(path: Path, section: str, field: str) -> NoReturn:
    raise BuildError(f'{path}: {section}: {field}')


@dataclass(frozen=True)
class TemplateRow:
    stage: str
    item_id: str
    cells: tuple[str, ...]
    summary: str = ''
    approximate: bool = False


@dataclass(frozen=True)
class Change:
    day: date
    version: str
    evidence: str
    item_id: str
    operation: str
    before: str
    after: str


@dataclass(frozen=True)
class ChecklistVersion:
    version: str
    effective_from: date
    effective_to: date | None
    rows: tuple[TemplateRow, ...]


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding='utf-8-sig')
    except (OSError, UnicodeError):
        fail(path, 'file', 'UTF-8')


def heading(line: str) -> tuple[int, str] | None:
    level = len(line) - len(line.lstrip('#'))
    if not 1 <= level <= 6 or len(line) <= level or not line[level].isspace():
        return None
    remainder = line[level:]
    body = remainder.lstrip()
    if not body:
        return (level, remainder[-1]) if len(remainder) > 1 else None
    # 기존 패턴처럼 먼저 끝 #을, 다음 공백을 제거하되 한 글자는 남긴다.
    end = len(body.rstrip('#').rstrip())
    return level, body[:max(1, end)]


def extract_section(path: Path, heading_prefix: str, stop_at: str | None) -> str:
    lines = read_text(path).splitlines()
    start = next((i for i, line in enumerate(lines)
                  if (h := heading(line)) and h[1].startswith(heading_prefix)), None)
    if start is None:
        fail(path, heading_prefix, 'section')
    level = heading(lines[start])[0]
    end = len(lines)
    for i in range(start + 1, len(lines)):
        h = heading(lines[i])
        if h and (h[0] <= level or (stop_at and h[1].startswith(stop_at))):
            end = i
            break
    body = '\n'.join(lines[start + 1:end]).strip()
    if not body:
        fail(path, heading_prefix, 'body')
    return body


def normalize(value: str) -> str:
    return re.sub(r'[\s`*]', '', value)


def table_rows(text: str, path: Path, section: str) -> tuple[dict[str, str], ...]:
    header = None
    rows = []
    for line in text.splitlines():
        if not line.lstrip().startswith('|'):
            continue
        cells = [cell.strip().replace('\\|', '|') for cell in
                 re.split(r'(?<!\\)\|', line.strip().strip('|'))]
        if all(re.fullmatch(r':?-+:?', cell) for cell in cells):
            continue
        if header is None:
            header = cells
        elif len(cells) != len(header):
            fail(path, section, 'columns')
        else:
            rows.append(dict(zip(header, cells)))
    if not header or not rows:
        fail(path, section, 'table')
    return tuple(rows)


def required(row: dict[str, str], field: str, path: Path, section: str) -> str:
    aliases = {'항목ID': ('항목ID', 'ID'), '항목 ID': ('항목ID', 'ID'),
               '추가/수정': ('추가/수정', '변경', '구분', '유형'), '날짜': ('날짜', '반영일'),
               '적용일': ('적용일', '적용 시점', '적용 시기', '시점', '시기', '날짜')}
    keys = {normalize(key): value for key, value in row.items()}
    for candidate in aliases.get(field, (field,)):
        if normalize(candidate) in keys:
            return keys[normalize(candidate)]
    fail(path, section, field)


def read_template_rows(csv_path: Path) -> tuple[TemplateRow, ...]:
    try:
        reader = csv.DictReader(io.StringIO(read_text(csv_path)), strict=True)
        header = dict.fromkeys(reader.fieldnames or (), '')
        for field in FIELDS:
            required(header, field, csv_path, 'CSV')
        rows = []
        for record in reader:
            if None in record or any(value is None for value in record.values()):
                fail(csv_path, 'CSV', 'columns')
            item_id = required(record, '항목ID', csv_path, 'CSV')
            if not item_id:
                continue
            if not is_item_id(item_id):
                fail(csv_path, 'CSV', '항목ID')
            stage = record.get('단계', record.get('구분', ''))
            cells = tuple(required(record, field, csv_path, 'CSV') for field in FIELDS)
            rows.append(TemplateRow(stage, item_id, cells))
    except csv.Error:
        fail(csv_path, 'CSV', 'columns')
    if not rows or len({row.item_id for row in rows}) != len(rows):
        fail(csv_path, 'CSV', '항목ID')
    return tuple(rows)


def parse_date(value: str, path: Path, section: str, field: str) -> date:
    match = re.fullmatch(r'\s*(\d{4}-\d{2}(?:-\d{2})?)\s*', value)
    if not match:
        fail(path, section, field)
    try:
        return date.fromisoformat(match[1] + ('-01' if len(match[1]) == 7 else ''))
    except ValueError:
        fail(path, section, field)


def read_version_dates(changelog: Path) -> dict[str, date]:
    rows = table_rows(extract_section(changelog, '1.', None), changelog, '1')
    dates = {}
    for row in rows:
        version_cell = required(row, '판', changelog, '1')
        versions = re.findall(r'(?<![\w.])v3(?:\.\d+)?(?![\w.])', version_cell)
        if not versions or (len(versions) == 1 and versions[0] not in VERSIONS):
            continue
        if len(versions) != 1 or versions[0] not in VERSIONS:
            fail(changelog, '1', '판')
        day_cell = required(row, '적용일', changelog, '1')
        candidates = re.findall(r'(?<!\d)\d{4}-\d{2}(?:-\d{2})?(?![\d-])', day_cell)
        if len(candidates) != 1 or versions[0] in dates:
            fail(changelog, '1', '날짜')
        dates[versions[0]] = parse_date(candidates[0], changelog, '1', '날짜')
    if set(dates) != set(VERSIONS) or sorted(dates.values()) != [dates[v] for v in VERSIONS]:
        fail(changelog, '1', '판/날짜')
    return dates


def read_changes(changelog: Path) -> tuple[Change, ...]:
    rows = table_rows(extract_section(changelog, '2.', None), changelog, '2')
    changes = []
    for row in rows:
        day, version, evidence, items, operation, before, after = (
            required(row, field, changelog, '2') for field in CHANGE_FIELDS)
        if version not in VERSIONS or operation not in ('추가', '수정'):
            fail(changelog, '2', '판/추가/수정')
        item_ids = [token for token in re.split(r'[\s·,`*]+', items) if token.startswith('ON-')]
        if not item_ids or any(not is_item_id(item) for item in item_ids):
            fail(changelog, '2', '항목 ID')
        for item_id in item_ids:
            changes.append(Change(parse_date(day, changelog, '2', '날짜'), version,
                                  evidence, item_id, operation, before, after))
    return tuple(changes)


def restore_row(row: TemplateRow, change: Change, future_versions: tuple[str, ...]) -> TemplateRow:
    """필드가 특정되고 미래 판 정보가 남지 않을 때만 셀을 보존한다."""
    before = change.before.strip()
    for index, field in enumerate(FIELDS):
        if before.startswith(field + ':'):
            value = before[len(field) + 1:].strip()
        elif before == field + ' 없음':
            value = ''
        else:
            continue
        if any(other in change.after for other in FIELDS if other != field):
            break
        cells = list(row.cells)
        cells[index] = value
        if any(future in cell for future in future_versions for cell in (*cells, row.summary)):
            break
        return TemplateRow(row.stage, row.item_id, tuple(cells), row.summary, row.approximate)
    # 필드 불명 · 복합 변경은 Q4에 따라 변경 전 요약만 남긴다.
    return TemplateRow(row.stage, row.item_id,
                       (row.item_id,) + ('',) * (len(FIELDS) - 1), change.before, True)


def rebuild_versions(rows: tuple[TemplateRow, ...], changes: tuple[Change, ...],
                     dates: dict[str, date], changelog: Path) -> tuple[ChecklistVersion, ...]:
    current = {row.item_id: row for row in rows}
    result = []
    for index in range(len(VERSIONS) - 1, -1, -1):
        version = VERSIONS[index]
        result.append(ChecklistVersion(version, dates[version],
                      dates[VERSIONS[index + 1]] if index + 1 < len(VERSIONS) else None,
                      tuple(current.values())))
        for change in reversed(changes):
            if change.version != version:
                continue
            if change.item_id not in current:
                fail(changelog, '2', '항목 ID')
            if change.operation == '추가':
                del current[change.item_id]
            else:
                current[change.item_id] = restore_row(
                    current[change.item_id], change, VERSIONS[index:])
    return tuple(reversed(result))


def markdown_cell(value: str) -> str:
    return value.replace('|', '\\|').replace('\r\n', '<br>').replace('\n', '<br>')


def render_table(version: ChecklistVersion) -> str:
    parts = []
    stages = tuple(dict.fromkeys(row.stage for row in version.rows))
    for stage in stages:
        if stage:
            parts.append(f'## {stage}')
        fields = FIELDS + (SUMMARY,)
        parts.extend(['| ' + ' | '.join(fields) + ' |',
                      '| ' + ' | '.join('---' for _ in fields) + ' |'])
        for row in version.rows:
            if row.stage == stage:
                cells = row.cells + (row.summary,)
                parts.append('| ' + ' | '.join(map(markdown_cell, cells)) + ' |')
        parts.append('')
    return '\n'.join(parts).strip()


def render_doc(meta: dict, body: str) -> str:
    try:
        observed, precision, basis = OBSERVATIONS[(meta['id'], meta['version'])]
    except KeyError:
        raise BuildError('observation_metadata_unavailable') from None
    meta = meta | dict(observed_at=observed, observed_precision=precision, observed_basis=basis,
                       observed_kind='replay_assumption')
    ordered = {key: meta[key] for key in META_FIELDS}
    return ('---\n' + yaml.safe_dump(ordered, allow_unicode=True, sort_keys=False)
            + '---\n' + body.rstrip() + '\n')


def metadata(identifier: str, kind: str, source: str, version: str, start: date,
             end: date | None = None, items: Iterable[str] = ()) -> dict[str, object]:
    return dict(id=identifier, kind=kind, title=TITLES.get(identifier, identifier), source=source,
                version=version, effective_from=start.isoformat(),
                effective_to=end.isoformat() if end else None,
                item_ids=list(items), access_scope='llm_allowed')


def find_source(raw: Path, pattern: str) -> Path:
    paths = sorted(raw.glob(pattern))
    if len(paths) != 1 or not paths[0].is_file():
        fail(raw / pattern, 'file', 'path')
    path = paths[0]
    # 정답 경로와 외부 심볼릭 링크를 원본으로 받지 않는다.
    if not path.resolve().is_relative_to(raw.resolve()) or any(
        part in ('ground_truth', 'labels.jsonl') for part in path.resolve().parts):
        fail(path, 'file', 'path')
    return path


def source_name(raw: Path, path: Path) -> str:
    return (Path('data/raw') / path.relative_to(raw)).as_posix()


def provenance(source: str, section: str, body: str) -> str:
    return f'<!-- build_knowledge.py: {source} #{section} -->\n{body}'


def evidence_date(changes, version: str, path: Path) -> date:
    values = set()
    for change in changes:
        if change.version == version:
            for match in re.finditer(r'\((\d{4}-\d{2}-\d{2})(?: 공지)?\)', change.evidence):
                values.add(parse_date(match[1], path, '2', '근거/날짜'))
    if len(values) != 1:
        fail(path, '2', '근거/날짜')
    return values.pop()


def checklist_docs(raw: Path, template: Path, changelog: Path, rows: tuple[TemplateRow, ...],
                   changes: tuple[Change, ...], dates: dict[str, date]) -> dict[str, str]:
    docs = {}
    source = source_name(raw, template)
    for checklist in rebuild_versions(rows, changes, dates, changelog):
        approximate = ', '.join(row.item_id for row in checklist.rows if row.approximate) or '없음'
        body = f'<!-- 재구성 근사 행: {approximate} -->\n' + render_table(checklist)
        index = VERSIONS.index(checklist.version)
        meta = metadata('onboarding-checklist', 'template', source, checklist.version,
                        checklist.effective_from, checklist.effective_to,
                        (row.item_id for row in checklist.rows))
        document = render_doc(
            meta, provenance(source, '항목 표; 복원: ' + source_name(raw, changelog) + ' #1·2', body))
        if any(future in document for future in VERSIONS[index + 1:]):
            fail(changelog, '2', 'future_version')
        docs[f'onboarding-checklist_{checklist.version}.md'] = document
    return docs


def procedure_body(changelog: Path) -> str:
    lines = extract_section(changelog, '3.', None).splitlines()
    start = next((i for i, line in enumerate(lines) if
                  re.sub(r'^[#*\s]+', '', line).startswith('무엇이 바뀌었나')), None)
    if start is None:
        fail(changelog, '3/무엇이 바뀌었나', 'section')
    selected = [] if heading(lines[start]) else [lines[start]]
    in_table = False
    for line in lines[start + 1:]:
        is_table = line.lstrip().startswith('|')
        if (in_table and not is_table) or heading(line):
            break
        selected.append(line)
        in_table = in_table or is_table
    if not in_table:
        fail(changelog, '3/무엇이 바뀌었나', 'table')
    return '\n'.join(selected).strip()


def guide_body(guide: Path) -> str:
    """1부 본문 검증을 유지하고 1부 제목부터 문서 끝까지 보존한다."""
    extract_section(guide, '1부', '2부')
    lines = read_text(guide).splitlines()
    start = next(i for i, line in enumerate(lines)
                 if (h := heading(line)) and h[1].startswith('1부'))
    return '\n'.join(lines[start:]).strip()


def reference_docs(raw, guide, changelog, changes) -> dict[str, str]:
    docs = {}
    procedure = procedure_body(changelog)
    for identifier, kind, path, section, body in (
        ('ai-security-guide', 'policy', guide, '1부~2부', guide_body(guide)),
        ('ga-procedure', 'procedure', changelog, '3/무엇이 바뀌었나', procedure),
    ):
        if re.search(r'ON-\d+', body):
            fail(path, section, 'item_ids')
        start = evidence_date(changes, REFERENCE_EVIDENCE_VERSIONS[identifier], changelog)
        source = source_name(raw, path)
        meta = metadata(identifier, kind, source, start.isoformat(), start)
        docs[f'{identifier}_{start.isoformat()}.md'] = render_doc(meta, provenance(source, section, body))
    return docs


def build_all(raw: Path) -> dict[str, str]:
    template = find_source(raw, '02_*/02_*.csv')
    changelog = find_source(raw, '02_*/04_*.md')
    guide = find_source(raw, '00_*/05_*.md')
    rows = read_template_rows(template)
    dates = read_version_dates(changelog)
    changes = read_changes(changelog)
    for change in changes:
        if change.item_id not in {row.item_id for row in rows}:
            fail(changelog, '2', '항목 ID')
        if change.day != dates[change.version]:
            fail(changelog, '2', '날짜/판')
    docs = checklist_docs(raw, template, changelog, rows, changes, dates)
    docs.update(reference_docs(raw, guide, changelog, changes))
    with TemporaryDirectory(prefix='build-knowledge-') as directory:
        root = Path(directory)
        for name, content in docs.items():
            (root / name).write_text(content, encoding='utf-8', newline='\n')
        try:
            load_knowledge(root, allow_replay=True)
        except KnowledgeError:
            fail(raw, 'validation', 'front_matter')
    return docs


def checked_output(out: Path) -> Path:
    """출력 경로를 정규화하고 허용 기준 밖의 경로를 쓰기 전에 거부한다."""
    try:
        resolved = out.resolve()
        if (any(part.is_symlink() or getattr(part, 'is_junction', lambda: False)()
                for part in (out.absolute(), *out.absolute().parents)
                if part == out.absolute() or part.is_relative_to(ROOT.absolute()))
                or not any(resolved.is_relative_to(base.resolve())
                           for base in (OUT_BASE, ROOT / 'out'))):
            fail(out, 'output', 'path')
    except (OSError, RuntimeError):
        fail(out, 'output', 'path')
    return resolved


def write_all(out: Path, docs: dict[str, str]) -> None:
    """같은 출력 폴더에 전부 준비하고 교체 실패 시 기존 파일을 복구한다."""
    out = checked_output(out)
    if any(name not in DOCUMENT_NAMES or '/' in name or '\\' in name or '..' in name for name in docs):
        fail(out, 'output', 'path')
    existed = out.exists()
    out.mkdir(parents=True, exist_ok=True)
    temporary: list[Path] = []
    staged: dict[str, Path] = {}
    backups: dict[str, Path] = {}
    replaced: list[str] = []

    def reserve() -> Path:
        with NamedTemporaryFile(dir=out, prefix='.build-knowledge-', suffix='.tmp',
                                delete=False) as stream:
            path = Path(stream.name)
            temporary.append(path)
        return path

    try:
        for name, content in docs.items():
            staged[name] = reserve()
            staged[name].write_text(content, encoding='utf-8', newline='\n')
            target = out / name
            if target.exists():
                backups[name] = reserve()
                backups[name].write_bytes(target.read_bytes())
        for name, path in staged.items():
            os.replace(path, out / name)
            replaced.append(name)
    except OSError:
        for name in reversed(replaced):
            if name in backups:
                os.replace(backups[name], out / name)
            else:
                (out / name).unlink()
        raise
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)
        if not existed and not any(out.iterdir()):
            out.rmdir()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=ROOT / 'data/raw')
    parser.add_argument('--out', type=Path, default=ROOT / 'data/knowledge')
    args = parser.parse_args(argv)
    try:
        out = checked_output(args.out)
        docs = build_all(args.raw)
        write_all(out, docs)
    except KnowledgePolicyError as error:
        print(error.code, file=sys.stderr)
        return 1
    except BuildError as error:
        print(str(error), file=sys.stderr)
        return 1
    except OSError:
        print(f'{args.out}: output: path', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    raise SystemExit(main())
