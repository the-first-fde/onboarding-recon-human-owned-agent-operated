"""E8-10: 합성 원본으로 지식 생성과 실패 시 출력 격리를 검증한다."""
import csv
from datetime import date
from pathlib import Path
import subprocess
import sys

import pytest

from recon.knowledge import load_knowledge
from scripts import build_knowledge as build

COLUMNS = ['단계', '항목ID', '기준일', '항목', '담당', '함께', '조건',
           '완료 기준', '안내 문서', '비고', '완료', '완료일']
CHANGELOG = '''# Synthetic history
## 1. 판 요약
| 판 | 적용일 |
|---|---|
| v3 | 2026-07 |
| v3.1 | 2026-09-03 |
| v3.2 | 2026-11-19 |
## 2. 변경 목록
| 날짜 | 판 | 근거 | 항목 ID | 변경 | 변경 전 | 변경 후 |
|---|---|---|---|---|---|---|
| 2026-09-03 | v3.1 | 총무 (2026-08-27) | ON-03 | 추가 | - | SYNTHETIC_GA_NEW |
| 2026-09-03 | v3.1 | 총무 (2026-08-27) | ON-01 | 수정 | SYNTHETIC_OLDEST | SYNTHETIC_MIDDLE |
| 2026-11-19 | v3.2 | 보안 (2026-11-18 공지) | ON-01 | 수정 | SYNTHETIC_MIDDLE | SYNTHETIC_LATEST |
| 2026-11-19 | v3.2 | 보안 (2026-11-18 공지) | ON-04 | 추가 | - | SYNTHETIC_NEW_A |
| 2026-11-19 | v3.2 | 보안 (2026-11-18 공지) | ON-05 | 추가 | - | SYNTHETIC_NEW_B |
## 3. 합성 절차
### 무엇이 바뀌었나
SYNTHETIC_PROCEDURE
| 구분 | 절차 |
|---|---|
| 가짜 유형 | 합성 절차 내용 |
### 이후 설명
SYNTHETIC_PROCEDURE_EXCLUDED
## 4. 기타
SYNTHETIC_OTHER_EXCLUDED
'''
GUIDE = '''# Synthetic guide
## 1부. 전사 보안 수칙
SYNTHETIC_POLICY
### 합성 세부 절
합성 가이드 세부 내용
## 2부. 담당자 메모
SYNTHETIC_MEMO
'''


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / 'raw'
    template = root / '02_온보딩' / '02_온보딩_체크리스트_양식.csv'
    template.parent.mkdir(parents=True)
    with template.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        for number in range(1, 57):
            row = dict.fromkeys(COLUMNS, '')
            row.update({'단계': '가짜 단계', '항목ID': f'ON-{number:02d}',
                        '기준일': 'D+0', '항목': f'SYNTHETIC_TASK_{number}',
                        '담당': '가짜 역할', '완료 기준': '합성 완료 기준',
                        '완료': 'PRIVATE_CHECK', '완료일': 'PRIVATE_DATE'})
            if number in (1, 4, 5):
                row['비고'] = 'v3.2 합성 주석'
            if number == 3:
                row['비고'] = 'v3.1 합성 주석'
            if number == 1:
                row['완료 기준'] = 'SYNTHETIC_LATEST'
            writer.writerow(row)
    (template.parent / '04_온보딩_체크리스트_변경기록.md').write_text(CHANGELOG, encoding='utf-8')
    (template.parent / '02_온보딩_체크리스트_양식.md').write_text(
        '# 합성 설명\nSYNTHETIC_TEMPLATE_DESCRIPTION_EXCLUDED\n', encoding='utf-8')
    guide = root / '00_공통' / '05_AI_사용_보안_가이드.md'
    guide.parent.mkdir()
    guide.write_text(GUIDE, encoding='utf-8')
    # 선택 대상이 아닌 파일은 읽으면 디코딩부터 실패한다.
    for path in [template.parent / '03_예시.md', root / 'labels.jsonl',
                 root / 'ground_truth' / 'answer.md']:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b'\xff')
    return root


def run(raw, out):
    return build.main(['--raw', str(raw), '--out', str(out)])


def test_five_documents_metadata_and_active_items(raw, tmp_path):
    out = tmp_path / 'knowledge'
    assert run(raw, out) == 0
    base = load_knowledge(out, allow_replay=True)
    assert len(base.docs) == 5
    versions = base.get('onboarding-checklist')
    assert [doc.version for doc in versions] == ['v3', 'v3.1', 'v3.2']
    assert [doc.effective_from for doc in versions] == [
        date(2026, 7, 1), date(2026, 9, 3), date(2026, 11, 19)]
    assert [doc.effective_to for doc in versions] == [
        date(2026, 9, 3), date(2026, 11, 19), None]
    assert [len(doc.item_ids) for doc in versions] == [53, 54, 56]
    assert set(versions[0].item_ids) == set(versions[2].item_ids) - {'ON-03', 'ON-04', 'ON-05'}
    assert set(versions[1].item_ids) == set(versions[2].item_ids) - {'ON-04', 'ON-05'}
    for doc in base.docs:
        assert doc.access_scope == 'llm_allowed'
        assert doc.body.splitlines()[0].startswith('<!-- build_knowledge.py: data/raw/')
        assert doc.source in doc.body.splitlines()[0]
    for identifier, kind, day in [('ai-security-guide', 'policy', date(2026, 11, 18)),
                                   ('ga-procedure', 'procedure', date(2026, 8, 27))]:
        doc, = base.get(identifier)
        assert (doc.kind, doc.version, doc.effective_from, doc.effective_to) == (
            kind, day.isoformat(), day, None)
        assert doc.item_ids == ()
        assert 'ON-' not in doc.body
    assert all(doc.kind == 'template' for doc in versions)


def test_reverse_history_and_section_boundaries(raw, tmp_path):
    out = tmp_path / 'knowledge'
    assert run(raw, out) == 0
    base = load_knowledge(out, allow_replay=True)
    oldest, middle, latest = base.get('onboarding-checklist')
    assert 'SYNTHETIC_OLDEST' in oldest.body
    assert 'SYNTHETIC_MIDDLE' in middle.body
    assert 'SYNTHETIC_LATEST' in latest.body
    for doc, expected_summary in ((oldest, 'SYNTHETIC_OLDEST'), (middle, 'SYNTHETIC_MIDDLE')):
        assert 'SYNTHETIC_LATEST' not in doc.body
        assert 'v3.2' not in doc.body
        assert 'ON-04' not in doc.body and 'ON-05' not in doc.body
        restored_row = next(line for line in doc.body.splitlines() if line.startswith('| ON-01 |'))
        assert restored_row.split('|')[-2].strip() == expected_summary
    assert 'v3.1' not in oldest.body and 'ON-03' not in oldest.body
    assert 'SYNTHETIC_MIDDLE' not in oldest.body
    for doc in (oldest, middle, latest):
        assert 'PRIVATE_CHECK' not in doc.body and 'PRIVATE_DATE' not in doc.body
        assert 'SYNTHETIC_TEMPLATE_DESCRIPTION_EXCLUDED' not in doc.body
        assert doc.source == 'data/raw/02_온보딩/02_온보딩_체크리스트_양식.csv'
    policy, = base.get('ai-security-guide')
    procedure, = base.get('ga-procedure')
    assert 'SYNTHETIC_POLICY' in policy.body
    assert '합성 가이드 세부 내용' in policy.body
    assert 'SYNTHETIC_MEMO' in policy.body
    assert 'SYNTHETIC_PROCEDURE' in procedure.body
    assert 'SYNTHETIC_PROCEDURE_EXCLUDED' not in procedure.body
    assert 'SYNTHETIC_OTHER_EXCLUDED' not in procedure.body


@pytest.mark.parametrize('mutation', [
    'missing_file', 'missing_section', 'missing_columns', 'unknown_item',
    'invalid_date', 'missing_version', 'invalid_change_date', 'missing_change_column',
    'missing_policy_date', 'policy_item_leak', 'future_label', 'duplicate_item',
    'missing_procedure_section', 'empty_policy', 'missing_version_column',
    'missing_procedure_table', 'missing_guide_section', 'future_label_adjacent',
])
def test_invalid_inputs_write_nothing_and_do_not_echo_content(raw, tmp_path, capsys, mutation):
    template, = raw.glob('02_*/*.csv')
    changelog, = raw.glob('02_*/04_*.md')
    guide, = raw.glob('00_*/05_*.md')
    if mutation == 'missing_file':
        template.unlink()
    elif mutation == 'missing_columns':
        template.write_text('항목ID,SYNTHETIC_SECRET\nON-01,secret\n', encoding='utf-8')
    elif mutation == 'duplicate_item':
        template.write_text(template.read_text(encoding='utf-8-sig').replace('ON-56', 'ON-55'), encoding='utf-8')
    elif mutation == 'missing_guide_section':
        guide.write_text(GUIDE.replace('## 1부.', '## 9부.'), encoding='utf-8')
    elif mutation in ('policy_item_leak', 'empty_policy'):
        guide.write_text(GUIDE.replace('SYNTHETIC_POLICY', 'ON-01 SYNTHETIC_SECRET')
                         if mutation == 'policy_item_leak' else '## 1부.\n## 2부.\n', encoding='utf-8')
    else:
        replacements = {
            'missing_section': ('## 2. 변경 목록', '## 9. SYNTHETIC_SECRET'),
            'unknown_item': ('ON-01', 'ON-99 SYNTHETIC_SECRET'),
            'invalid_date': ('2026-07', '2026-99 SYNTHETIC_SECRET'),
            'missing_version': ('| v3 | 2026-07 |', ''),
            'invalid_change_date': ('2026-09-03 | v3.1', '2026-99-03 | v3.1'),
            'missing_change_column': ('| 변경 |', '| SYNTHETIC_SECRET |'),
            'missing_policy_date': ('2026-11-18 공지', 'SYNTHETIC_SECRET'),
            'future_label': ('SYNTHETIC_MIDDLE | SYNTHETIC_LATEST', 'v3.2 SYNTHETIC_SECRET | SYNTHETIC_LATEST'),
            'future_label_adjacent': ('SYNTHETIC_MIDDLE | SYNTHETIC_LATEST', 'v3.2에서 SYNTHETIC_SECRET | SYNTHETIC_LATEST'),
            'missing_procedure_section': ('### 무엇이 바뀌었나', '### SYNTHETIC_SECRET'),
            'missing_version_column': ('| 판 | 적용일 |', '| SYNTHETIC_SECRET | 적용일 |'),
            'missing_procedure_table': ('| 구분 | 절차 |\n|---|---|\n| 가짜 유형 | 합성 절차 내용 |', ''),
        }
        before, after = replacements[mutation]
        changelog.write_text(CHANGELOG.replace(before, after), encoding='utf-8')
    out = tmp_path / 'knowledge'
    out.mkdir()
    existing = out / 'unrelated.txt'
    existing.write_text('keep', encoding='utf-8')
    assert run(raw, out) == 1
    assert list(out.iterdir()) == [existing]
    error = capsys.readouterr().err
    assert error and 'SYNTHETIC_SECRET' not in error
    assert 'SYNTHETIC_LATEST' not in error
    assert str(raw) in error or 'data/raw/' in error


def test_plain_procedure_marker_stops_after_table(raw, tmp_path):
    changelog, = raw.glob('02_*/04_*.md')
    changelog.write_text(CHANGELOG.replace('### 무엇이 바뀌었나', '**무엇이 바뀌었나**')
                         .replace('### 이후 설명', '합성 뒷부분 설명'), encoding='utf-8')
    out = tmp_path / 'knowledge'
    assert run(raw, out) == 0
    doc, = load_knowledge(out, allow_replay=True).get('ga-procedure')
    assert '합성 절차 내용' in doc.body
    assert '합성 뒷부분 설명' not in doc.body
    assert 'SYNTHETIC_PROCEDURE_EXCLUDED' not in doc.body


def test_loader_validation_failure_preserves_existing_output(raw, tmp_path, monkeypatch, capsys):
    out = tmp_path / 'knowledge'
    assert run(raw, out) == 0
    before = {path.name: path.read_bytes() for path in out.iterdir()}

    def reject(_root, *, allow_replay=False):
        raise build.KnowledgeError('SYNTHETIC_SECRET')

    monkeypatch.setattr(build, 'load_knowledge', reject)
    assert run(raw, out) == 1
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before
    assert 'SYNTHETIC_SECRET' not in capsys.readouterr().err


def test_deterministic_and_preserves_unrelated_files(raw, tmp_path):
    out = tmp_path / 'knowledge'
    out.mkdir()
    other = out / 'handwritten.md'
    other.write_text('untouched', encoding='utf-8')
    assert run(raw, out) == 0
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    assert run(raw, out) == 0
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first
    assert other.read_text(encoding='utf-8') == 'untouched'
    assert set(first) == {'handwritten.md', 'onboarding-checklist_v3.md',
                          'onboarding-checklist_v3.1.md', 'onboarding-checklist_v3.2.md',
                          'ai-security-guide_2026-11-18.md', 'ga-procedure_2026-08-27.md'}


def test_cli_entrypoint(raw, tmp_path):
    help_result = subprocess.run([sys.executable, 'scripts/build_knowledge.py', '--help'],
                                 capture_output=True, text=True, encoding='utf-8')
    assert help_result.returncode == 0, help_result.stderr
    assert '--raw' in help_result.stdout and '--out' in help_result.stdout
    # 별도 프로세스에서도 허용 기준만 합성 테스트 폴더로 바꾼다.
    bootstrap = ('from pathlib import Path; import sys; '
                 'from scripts import build_knowledge as build; '
                 'build.OUT_BASE = Path(sys.argv[1]); '
                 'raise SystemExit(build.main(sys.argv[2:]))')
    result = subprocess.run([sys.executable, '-c', bootstrap, str(tmp_path), '--raw', str(raw),
                             '--out', str(tmp_path / 'cli')], capture_output=True, text=True, encoding='utf-8')
    assert result.returncode == 0, result.stderr
    assert len(load_knowledge(tmp_path / 'cli', allow_replay=True).docs) == 5


SUMMARY_WITH_HISTORY = '''## 1. 판별 요약
| 판 | 시기 | 무엇이 바뀌었나 | 관리한 곳 |
|---|---|---|---|
| v1 | 2023년 | SYNTHETIC_V1 | 합성 위치 |
| v2 | 2024년 | SYNTHETIC_V2 | 합성 위치 |
| v3 | 2026-07 | SYNTHETIC_V3 | 합성 위치 |
| v3.1 | 2026-09-03 | SYNTHETIC_V31 | 합성 위치 |
| v3.2 | 2026-11-19 | SYNTHETIC_V32 | 합성 위치 |
'''


def test_revision1_summary_skips_out_of_scope_year_only_rows(raw):
    changelog, = raw.glob('02_*/04_*.md')
    changelog.write_text(SUMMARY_WITH_HISTORY + '## 2. 합성 다음 절\n', encoding='utf-8')
    assert build.read_version_dates(changelog) == {
        'v3': date(2026, 7, 1), 'v3.1': date(2026, 9, 3), 'v3.2': date(2026, 11, 19)}


@pytest.mark.parametrize('missing', ['v3', 'v3.1', 'v3.2', 'all'])
def test_revision1_summary_still_requires_every_supported_version(raw, tmp_path, capsys, missing):
    changelog, = raw.glob('02_*/04_*.md')
    summary = '\n'.join(line for line in SUMMARY_WITH_HISTORY.splitlines()
                        if not any(line.startswith(f'| {version} |') for version in
                                   (build.VERSIONS if missing == 'all' else (missing,))))
    changelog.write_text(summary + '\n## 2.' + CHANGELOG.split('## 2.', 1)[1], encoding='utf-8')
    out = tmp_path / 'knowledge'
    assert run(raw, out) == 1
    assert not out.exists()
    assert 'SYNTHETIC_' not in capsys.readouterr().err


@pytest.mark.parametrize('version, expected', [('v3.1', date(2026, 8, 27)),
                                               ('v3.2', date(2026, 11, 18))])
def test_revision1_evidence_skips_undated_rows_and_accepts_both_date_forms(raw, version, expected):
    changelog, = raw.glob('02_*/04_*.md')
    text = CHANGELOG.replace('총무 (2026-08-27)', '합성 절차 (2026-08-27 공지)')
    text = text.replace('보안 (2026-11-18 공지)', '합성 보안 공지 (2026-11-18)')
    text = text.replace('| 합성 절차 (2026-08-27 공지) | ON-01',
                        '| 합성 누락 (합성 문서) | ON-01')
    text = text.replace('| 합성 보안 공지 (2026-11-18) | ON-05',
                        '| 합성 누락 (합성 문서) | ON-05')
    changelog.write_text(text, encoding='utf-8')
    assert build.evidence_date(build.read_changes(changelog), version, changelog) == expected


@pytest.mark.parametrize('version, before, after', [
    ('v3.1', '총무 (2026-08-27) | ON-01', '합성 절차 (2026-08-28 공지) | ON-01'),
    ('v3.2', '보안 (2026-11-18 공지) | ON-05', '합성 보안 (2026-11-17) | ON-05'),
])
def test_revision1_conflicting_evidence_dates_write_nothing(raw, tmp_path, capsys, version, before, after):
    changelog, = raw.glob('02_*/04_*.md')
    changelog.write_text(CHANGELOG.replace(before, after), encoding='utf-8')
    out = tmp_path / 'knowledge'
    assert run(raw, out) == 1
    assert not out.exists()
    assert capsys.readouterr().err.strip() == f'{changelog}: 2: 근거/날짜'


def test_revision1_bold_procedure_paragraph_preserves_inline_body_only(raw, tmp_path):
    changelog, = raw.glob('02_*/04_*.md')
    text = CHANGELOG.replace('## 3. 합성 절차', '## 3. 사례 1: 합성 사례')
    text = text.replace('### 무엇이 바뀌었나\nSYNTHETIC_PROCEDURE',
                        '**무엇이 바뀌었나.** SYNTHETIC_INLINE_PROCEDURE\n\nSYNTHETIC_PROCEDURE')
    text = text.replace('### 이후 설명', '**인사 담당자가 알게 된 경로.** SYNTHETIC_NEXT_PARAGRAPH')
    changelog.write_text(text, encoding='utf-8')
    out = tmp_path / 'knowledge'
    assert run(raw, out) == 0
    doc, = load_knowledge(out, allow_replay=True).get('ga-procedure')
    assert 'SYNTHETIC_INLINE_PROCEDURE' in doc.body
    assert 'SYNTHETIC_PROCEDURE' in doc.body
    assert '합성 절차 내용' in doc.body
    assert 'SYNTHETIC_NEXT_PARAGRAPH' not in doc.body
    assert 'SYNTHETIC_PROCEDURE_EXCLUDED' not in doc.body


def test_revision1_dated_guide_heading_preserves_both_parts(raw, tmp_path):
    guide, = raw.glob('00_*/05_*.md')
    guide.write_text(GUIDE.replace('## 1부. 전사 보안 수칙',
                                  '## 1부. 전사 보안 수칙 (2026-11-18 공지 요지)'), encoding='utf-8')
    out = tmp_path / 'knowledge'
    assert run(raw, out) == 0
    doc, = load_knowledge(out, allow_replay=True).get('ai-security-guide')
    assert 'SYNTHETIC_POLICY' in doc.body
    assert '합성 가이드 세부 내용' in doc.body
    assert 'SYNTHETIC_MEMO' in doc.body


def test_revision1_combined_described_formats_build_five_documents(raw, tmp_path):
    changelog, = raw.glob('02_*/04_*.md')
    text = SUMMARY_WITH_HISTORY + '## 2.' + CHANGELOG.split('## 2.', 1)[1]
    text = text.replace('총무 (2026-08-27)', '합성 절차 (2026-08-27 공지)')
    text = text.replace('보안 (2026-11-18 공지)', '합성 보안 공지 (2026-11-18)')
    text = text.replace('합성 절차 (2026-08-27 공지) | ON-01', '합성 누락 (합성 문서) | ON-01')
    text = text.replace('합성 보안 공지 (2026-11-18) | ON-05', '합성 누락 (합성 문서) | ON-05')
    text = text.replace('## 3. 합성 절차', '## 3. 사례 1: 합성 사례')
    text = text.replace('### 무엇이 바뀌었나', '**무엇이 바뀌었나.** SYNTHETIC_INLINE')
    text = text.replace('### 이후 설명', '**인사 담당자가 알게 된 경로.** SYNTHETIC_EXCLUDED')
    changelog.write_text(text, encoding='utf-8')
    guide, = raw.glob('00_*/05_*.md')
    guide.write_text(GUIDE.replace('## 1부. 전사 보안 수칙',
                                  '## 1부. 전사 보안 수칙 (2026-11-18 공지 요지)'), encoding='utf-8')
    out = tmp_path / 'knowledge'
    assert run(raw, out) == 0
    base = load_knowledge(out, allow_replay=True)
    assert len(base.docs) == 5
    assert [len(doc.item_ids) for doc in base.get('onboarding-checklist')] == [53, 54, 56]
    assert base.get('ga-procedure')[0].effective_from == date(2026, 8, 27)
    assert base.get('ai-security-guide')[0].effective_from == date(2026, 11, 18)
    assert 'SYNTHETIC_INLINE' in base.get('ga-procedure')[0].body
    assert 'SYNTHETIC_EXCLUDED' not in base.get('ga-procedure')[0].body


@pytest.mark.parametrize('column', ['변경', '추가/수정', '구분', '유형'])
def test_revision2_change_column_and_existing_aliases(raw, tmp_path, column):
    changelog, = raw.glob('02_*/04_*.md')
    changelog.write_text(CHANGELOG.replace('| 변경 |', f'| {column} |'), encoding='utf-8')
    changes = build.read_changes(changelog)
    assert [(change.item_id, change.operation) for change in changes] == [
        ('ON-03', '추가'), ('ON-01', '수정'), ('ON-01', '수정'),
        ('ON-04', '추가'), ('ON-05', '추가')]
    out = tmp_path / 'knowledge'
    assert run(raw, out) == 0
    base = load_knowledge(out, allow_replay=True)
    assert len(base.docs) == 5
    assert [len(doc.item_ids) for doc in base.get('onboarding-checklist')] == [53, 54, 56]


@pytest.mark.parametrize('older, newer, expected_changed', [
    ('v3', 'v3.1', {'ON-01', 'ON-03'}),
    ('v3.1', 'v3.2', {'ON-01', 'ON-04', 'ON-05'}),
])
def test_revision3_only_changelog_items_have_different_row_bytes(
        raw, tmp_path, older, newer, expected_changed):
    out = tmp_path / 'knowledge'
    assert run(raw, out) == 0
    docs = {doc.version: doc for doc in load_knowledge(out, allow_replay=True).get('onboarding-checklist')}

    def rows_by_id(doc):
        return {line.split(b'|')[1].strip().decode('ascii'): line
                for line in doc.path.read_bytes().splitlines(keepends=True)
                if line.startswith(b'| ON-')}

    old_rows, new_rows = rows_by_id(docs[older]), rows_by_id(docs[newer])
    changed = {item for item in old_rows.keys() | new_rows.keys()
               if old_rows.get(item) != new_rows.get(item)}
    changelog, = raw.glob('02_*/04_*.md')
    declared = {change.item_id for change in build.read_changes(changelog)
                if change.version == newer}
    assert declared == expected_changed
    assert changed == declared


def test_revision3_all_versions_have_summary_column_and_empty_unrestored_cells(raw, tmp_path):
    out = tmp_path / 'knowledge'
    assert run(raw, out) == 0
    docs = load_knowledge(out, allow_replay=True).get('onboarding-checklist')
    expected_header = '| ' + ' | '.join(build.FIELDS + (build.SUMMARY,)) + ' |'
    for doc in docs:
        lines = doc.body.splitlines()
        assert [line for line in lines if line.startswith('| 항목ID |')] == [expected_header]
        for line in lines:
            if not line.startswith('| ON-'):
                continue
            cells = [cell.strip() for cell in line.split('|')[1:-1]]
            assert len(cells) == 10
            if doc.version == 'v3.2' or cells[0] != 'ON-01':
                assert cells[-1] == ''
            else:
                assert cells[-1] == ('SYNTHETIC_OLDEST' if doc.version == 'v3'
                                     else 'SYNTHETIC_MIDDLE')


@pytest.mark.parametrize('failure', ['write', 'replace'])
@pytest.mark.parametrize('position', [1, 3, 5])
@pytest.mark.parametrize('existing', [False, True])
def test_review1_output_failure_restores_directory(raw, tmp_path, monkeypatch, capsys,
                                                 failure, position, existing):
    import os

    out = tmp_path / 'knowledge'
    out.mkdir()
    docs = build.build_all(raw)
    if existing:
        for name in docs:
            (out / name).write_bytes(f'OLD:{name}'.encode())
    (out / 'unrelated.md').write_bytes(b'untouched')
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    calls = 0
    original_write = Path.write_text
    original_replace = os.replace

    def write(path, *args, **kwargs):
        nonlocal calls
        if failure == 'write' and path.parent == out:
            calls += 1
            if calls == position:
                # 일부만 쓴 임시 파일도 남기지 않아야 한다.
                path.write_bytes(b'PARTIAL')
                raise OSError('SYNTHETIC_SECRET')
        return original_write(path, *args, **kwargs)

    def replace(source, target):
        nonlocal calls
        if failure == 'replace':
            calls += 1
            if calls == position:
                raise OSError('SYNTHETIC_SECRET')
        return original_replace(source, target)

    monkeypatch.setattr(Path, 'write_text', write)
    monkeypatch.setattr(os, 'replace', replace)
    assert run(raw, out) == 1
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before
    assert 'SYNTHETIC_SECRET' not in capsys.readouterr().err


@pytest.mark.parametrize('source', ['template', 'changelog'])
def test_review1_future_label_in_source_filename_fails_before_output(raw, tmp_path, source):
    pattern = '02_*/02_*.csv' if source == 'template' else '02_*/04_*.md'
    path, = raw.glob(pattern)
    path.rename(path.with_name(path.stem + '_v3.2' + path.suffix))
    out = tmp_path / 'knowledge'
    assert run(raw, out) == 1
    assert not out.exists()


def test_review1_all_five_files_are_staged_before_replacement(raw, tmp_path, monkeypatch):
    import os

    out = tmp_path / 'knowledge'
    docs = build.build_all(raw)
    original_replace = os.replace
    replaced = []

    def replace(source, target):
        assert Path(source).parent == out
        assert Path(target).parent == out
        if not replaced:
            staged = [path.read_bytes() for path in out.iterdir()]
            assert sorted(staged) == sorted(content.encode('utf-8') for content in docs.values())
        replaced.append(Path(target).name)
        return original_replace(source, target)

    monkeypatch.setattr(os, 'replace', replace)
    assert run(raw, out) == 0
    assert set(replaced) == set(docs)
    assert {path.name: path.read_text(encoding='utf-8') for path in out.iterdir()} == docs


def test_review1_failed_write_removes_new_output_directory(raw, tmp_path, monkeypatch):
    out = tmp_path / 'knowledge'
    original_write = Path.write_text

    def write(path, *args, **kwargs):
        if path.parent == out:
            raise OSError('SYNTHETIC_SECRET')
        return original_write(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'write_text', write)
    assert run(raw, out) == 1
    assert not out.exists()


@pytest.fixture(autouse=True)
def isolated_output_base(tmp_path, monkeypatch):
    monkeypatch.setattr(build, 'OUT_BASE', tmp_path)


def symlink_or_skip(link, target, *, target_is_directory=False):
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError:
        pytest.skip("symlink 를 만들 권한이 없음")


@pytest.mark.parametrize('entry', ['main', 'write_all'])
@pytest.mark.parametrize('escape', ['outside', 'parent', 'symlink'])
def test_s1_rejects_output_escape_before_any_work(raw, tmp_path, monkeypatch, capsys, entry, escape):
    base = tmp_path / 'allowed'
    base.mkdir()
    monkeypatch.setattr(build, 'OUT_BASE', base)
    outside = tmp_path / 'outside'
    if escape == 'outside':
        out = outside
    elif escape == 'parent':
        out = base / '..' / 'outside'
    else:
        symlink_or_skip(base / 'linked', outside, target_is_directory=True)
        out = base / 'linked' / 'knowledge'
    (base / 'unrelated.txt').write_bytes(b'keep')
    before = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob('*'))

    def forbidden_build(_raw):
        pytest.fail('rejected output must not build or read sources')

    monkeypatch.setattr(build, 'build_all', forbidden_build)
    if entry == 'main':
        assert run(raw, out) == 1
        assert 'path' in capsys.readouterr().err
    else:
        with pytest.raises(build.BuildError, match='path'):
            build.write_all(out, {'onboarding-checklist_v3.md': 'synthetic'})
    assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob('*')) == before
    assert not outside.exists()
    assert (base / 'unrelated.txt').read_bytes() == b'keep'


@pytest.mark.parametrize('name', ['../escape.md', 'nested/escape.md', r'nested\escape.md',
                                 'name..md', 'unknown.md', 'absolute'])
def test_s1_rejects_unfixed_document_names_before_writing(tmp_path, name):
    out = tmp_path / 'knowledge'
    if name == 'absolute':
        name = str(tmp_path / 'absolute.md')
    with pytest.raises(build.BuildError, match='path'):
        build.write_all(out, {'onboarding-checklist_v3.md': 'synthetic', name: 'invalid'})
    assert not out.exists()


@pytest.mark.parametrize('line, expected', [
    ('# Title', (1, 'Title')), ('###### Title ###', (6, 'Title')),
    ('##\tSynthetic  ###', (2, 'Synthetic')), ('### A#B##', (3, 'A#B')),
    ('# Title   ', (1, 'Title')), ('## Title ###   ', (2, 'Title ###')),
    ('# ###', (1, '#')), ('#  ', (1, ' ')),
    ('# ', None), ('#', None), ('####### Title', None),
    (' ## Title', None), ('##Title', None), ('plain text', None), ('', None),
])
def test_s1_heading_preserves_existing_parsing(line, expected):
    assert build.heading(line) == expected


def test_s1_heading_long_input():
    text = 'SYNTHETIC' + ' ' * 100_000 + '#' * 100_000
    assert build.heading('###### ' + text) == (6, 'SYNTHETIC')


def r64_history(rows, changes):
    dates = dict(zip(build.VERSIONS, (date(2026, 7, 1), date(2026, 9, 3), date(2026, 11, 19))))
    return build.rebuild_versions(tuple(rows), tuple(changes), dates, Path('synthetic.md'))


def r64_row(item_id, note='SYNTHETIC_NOTE'):
    cells = tuple(item_id if field == '항목ID' else note if field == '비고'
                  else f'SYNTHETIC_{index}' for index, field in enumerate(build.FIELDS))
    return build.TemplateRow('합성 단계', item_id, cells, 'SYNTHETIC_SUMMARY')


def r64_change(item_id, version, before, after):
    day = date(2026, 11, 19) if version == 'v3.2' else date(2026, 9, 3)
    return build.Change(day, version, 'SYNTHETIC', item_id, '수정', before, after)


def test_r64_precise_cells_across_versions():
    rows = [r64_row('ON-24', 'v3.2 SYNTHETIC'), r64_row('ON-47', 'v3.2 SYNTHETIC')]
    changes = [r64_change('ON-24', 'v3.1', '비고 없음', '비고: v3.1 SYNTHETIC'),
               r64_change('ON-24', 'v3.2', '비고: v3.1 SYNTHETIC', '비고: v3.2 SYNTHETIC'),
               r64_change('ON-47', 'v3.2', '비고 없음', '비고: v3.2 SYNTHETIC')]
    oldest, middle, latest = r64_history(rows, changes)
    for version, notes in ((oldest, ('', '')), (middle, ('v3.1 SYNTHETIC', ''))):
        for restored, original, note in zip(version.rows, rows, notes):
            assert restored.cells == original.cells[:-1] + (note,)
            assert restored.summary == original.summary
    assert latest.rows == tuple(rows)


@pytest.mark.parametrize('before, after, note, summary', [
    ('완료 기준: SYNTHETIC_OLD', '완료 기준: SYNTHETIC_NEW; 비고 추가', 'SYNTHETIC', ''),
    ('SYNTHETIC_UNKNOWN: old', 'SYNTHETIC_NEW', 'SYNTHETIC', ''),
    ('비고: SYNTHETIC_OLD', '비고: SYNTHETIC_NEW', 'SYNTHETIC', 'v3.2 SYNTHETIC'),
    ('완료 기준: SYNTHETIC_OLD', '완료 기준: SYNTHETIC_NEW', 'v3.2 SYNTHETIC', ''),
])
def test_r64_approximate_fallback(before, after, note, summary):
    original = r64_row('ON-03', note)
    original = build.TemplateRow(original.stage, original.item_id, original.cells, summary)
    oldest, middle, _ = r64_history([original], [r64_change('ON-03', 'v3.2', before, after)])
    for version in (oldest, middle):
        restored, = version.rows
        assert restored.cells == ('ON-03',) + ('',) * (len(build.FIELDS) - 1)
        assert restored.summary == before


def test_r64_precise_field_replacement_preserves_summary():
    original = r64_row('ON-03')
    before = '완료 기준: SYNTHETIC_OLD'
    oldest, middle, _ = r64_history([original], [
        r64_change('ON-03', 'v3.2', before, '완료 기준: SYNTHETIC_NEW')])
    for version in (oldest, middle):
        restored, = version.rows
        expected = list(original.cells)
        expected[build.FIELDS.index('완료 기준')] = 'SYNTHETIC_OLD'
        assert restored.cells == tuple(expected)
        assert restored.summary == original.summary


def test_r64_approximation_provenance_is_per_version(raw):
    docs = build.build_all(raw)
    for version, expected in (('v3', 'ON-01'), ('v3.1', 'ON-01'), ('v3.2', '없음')):
        document = docs[f'onboarding-checklist_{version}.md']
        meta, body = document.split('---\n')[1:]
        assert '재구성 근사 행' not in meta
        assert body.splitlines()[1] == f'<!-- 재구성 근사 행: {expected} -->'


@pytest.mark.parametrize('identifier, title', [
    ('onboarding-checklist', '02 온보딩 체크리스트 양식'),
    ('ai-security-guide', '00/05 AI 사용과 보안 가이드 · 전사 보안 수칙 공지'),
    ('ga-procedure', '총무 절차 변경 공지'),
    ('synthetic-unknown', 'synthetic-unknown'),
])
def test_r64_human_readable_titles(identifier, title):
    assert build.metadata(identifier, 'template', 'synthetic', 'v3', date(2026, 7, 1))['title'] == title


@pytest.mark.parametrize('entry', ['main', 'write_all'])
@pytest.mark.parametrize('resolve_behavior', ['raises', 'returns_symlink'])
def test_r64_rejects_circular_symlink(tmp_path, monkeypatch, capsys, entry, resolve_behavior):
    out = tmp_path / 'loop'
    symlink_or_skip(out, out.name)
    if resolve_behavior == 'returns_symlink':
        # Python 3.13 strict=False returns an unresolved loop instead of raising.
        original_resolve = Path.resolve

        def resolve(path, *args, **kwargs):
            return out if path == out else original_resolve(path, *args, **kwargs)

        monkeypatch.setattr(Path, 'resolve', resolve)
    if entry == 'main':
        monkeypatch.setattr(build, 'build_all', lambda _: pytest.fail('must reject before reading'))
        assert run(tmp_path / 'unread', out) == 1
        assert 'output: path' in capsys.readouterr().err
    else:
        with pytest.raises(build.BuildError, match='output: path'):
            build.write_all(out, {'onboarding-checklist_v3.md': 'synthetic'})
    assert out.is_symlink()
    assert list(tmp_path.iterdir()) == [out]


def test_r64_mixed_precision_and_approximation_per_version(raw):
    template, = raw.glob('02_*/*.csv')
    changelog, = raw.glob('02_*/04_*.md')
    with template.open(encoding='utf-8-sig', newline='') as stream:
        records = list(csv.DictReader(stream))
    for record in records:
        if record['항목ID'] in ('ON-24', 'ON-47'):
            record['비고'] = 'v3.2 SYNTHETIC_NOTE'
    with template.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(records)
    extra = '''| 2026-09-03 | v3.1 | SYNTHETIC | ON-24 | 수정 | 비고 없음 | 비고: v3.1 SYNTHETIC_NOTE |
| 2026-09-03 | v3.1 | SYNTHETIC | ON-31 | 수정 | SYNTHETIC_OLD_31 | SYNTHETIC_NEW_31 |
| 2026-11-19 | v3.2 | SYNTHETIC | ON-24 | 수정 | 비고: v3.1 SYNTHETIC_NOTE | 비고: v3.2 SYNTHETIC_NOTE |
| 2026-11-19 | v3.2 | SYNTHETIC | ON-46 | 수정 | SYNTHETIC_OLD_46 | SYNTHETIC_NEW_46 |
| 2026-11-19 | v3.2 | SYNTHETIC | ON-47 | 수정 | 비고 없음 | 비고: v3.2 SYNTHETIC_NOTE |
'''
    changelog.write_text(CHANGELOG.replace('## 3. 합성 절차', extra + '## 3. 합성 절차'), encoding='utf-8')
    docs = build.build_all(raw)
    versions = r64_history(build.read_template_rows(template), build.read_changes(changelog))
    for version, expected in zip(versions, ('ON-01, ON-31, ON-46', 'ON-01, ON-46', '없음')):
        document = docs[f'onboarding-checklist_{version.version}.md']
        assert f'<!-- 재구성 근사 행: {expected} -->' in document
        for future in build.VERSIONS[build.VERSIONS.index(version.version) + 1:]:
            assert future not in document
        by_id = {row.item_id: row for row in version.rows}
        for item_id in ('ON-31', 'ON-46'):
            if item_id in expected:
                assert by_id[item_id].cells == (item_id,) + ('',) * (len(build.FIELDS) - 1)
                assert by_id[item_id].summary == f'SYNTHETIC_OLD_{item_id[-2:]}'
        if version.version != 'v3.2':
            assert by_id['ON-24'].cells[-1] == ('' if version.version == 'v3' else 'v3.1 SYNTHETIC_NOTE')
            assert by_id['ON-47'].cells[-1] == ''
            assert by_id['ON-24'].cells[1] == 'D+0'
            assert by_id['ON-47'].cells[1] == 'D+0'


@pytest.mark.parametrize('part_one_heading', [
    '## 1부. 전사 보안 수칙',
    '## 1부. 전사 보안 수칙 (2026-11-18 공지 요지)',
])
def test_r64_3_guide_preserves_heading_through_end(raw, part_one_heading):
    guide, = raw.glob('00_*/05_*.md')
    original = GUIDE.replace('## 1부. 전사 보안 수칙', part_one_heading)
    original += '\n# 합성 마지막 절\nSYNTHETIC_END\n'
    guide.write_text(original, encoding='utf-8')
    docs = build.build_all(raw)
    policy = docs['ai-security-guide_2026-11-18.md']
    body = policy.split('---\n', 2)[2]
    provenance, content = body.strip().split('\n', 1)
    assert '#1부~2부' in provenance
    assert content.strip() == original[original.index(part_one_heading):].strip()
    assert '# Synthetic guide' not in body
    assert 'ON-' not in body


@pytest.mark.parametrize('leak', ['ON-01', 'ON-56'])
def test_r64_3_part_two_item_leak_writes_nothing(raw, tmp_path, capsys, leak):
    guide, = raw.glob('00_*/05_*.md')
    guide.write_text(GUIDE + f'\n{leak} SYNTHETIC_SECRET\n', encoding='utf-8')
    out = tmp_path / 'knowledge'
    assert run(raw, out) == 1
    assert not out.exists()
    error = capsys.readouterr().err
    assert '1부~2부: item_ids' in error
    assert leak not in error
    assert 'SYNTHETIC_SECRET' not in error


@pytest.mark.parametrize('check', ['arguments', 'bytes'])
def test_w64_utf8_lf_writes_in_validation_and_staging(raw, tmp_path, monkeypatch, check):
    out = tmp_path / 'knowledge'
    original_write = Path.write_text
    calls = []

    def write(path, content, *args, **kwargs):
        calls.append((path, kwargs.copy()))
        if check == 'arguments':
            assert kwargs.get('encoding') == 'utf-8'
            assert kwargs.get('newline') == '\n'
        # Windows 기본 텍스트 개행을 모사하여 다른 OS에서도 결함을 재현한다.
        if kwargs.get('newline') is None:
            content = content.replace('\n', '\r\n')
        return original_write(path, content, *args, **kwargs)

    monkeypatch.setattr(Path, 'write_text', write)
    assert run(raw, out) == 0
    assert len(calls) == 10
    assert sum(path.parent == out for path, _ in calls) == 5
    for path in out.iterdir():
        content = path.read_bytes()
        assert b'\r' not in content
        assert '\n' in content.decode('utf-8')
