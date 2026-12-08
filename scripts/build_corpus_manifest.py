"""E15-02 로컬 말뭉치 목록. 원문·개인정보를 표준 출력에 쓰지 않는다."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path
from functools import wraps

import yaml
from pydantic import ValidationError

COPY_COMPARE_MAX_BYTES = 65536
ROOT = Path(__file__).resolve().parents[1]


def input_errors(function):
    """구조·조회 실패에 원문이나 입력 경로를 포함하지 않는다."""
    @wraps(function)
    def checked(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (StopIteration, AttributeError, IndexError, KeyError, TypeError,
                yaml.YAMLError, ValidationError):
            raise ValueError('invalid_e1502_input') from None
    return checked


def require_mapping(value):
    if not isinstance(value, dict):
        raise ValueError('expected_mapping')
    return value


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def safe_path(path: Path, root: Path) -> Path:
    """허용 경계와 모든 기존 조상의 링크·junction을 검사한다."""
    path, root = Path(path).absolute(), Path(root).absolute()
    for parent in (path, *path.parents, root, *root.parents):
        if parent.is_symlink() or getattr(parent, 'is_junction', lambda: False)():
            raise ValueError('linked_path')
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('path_outside_root')
    return path


def _inside(path: Path, *roots: Path) -> Path:
    """동일 모듈의 IO 직전에 checkout 경계를 검사한다 (S8707)."""
    resolved = path.resolve()
    if not any(resolved.is_relative_to(root.resolve()) for root in roots):
        raise ValueError('path_outside_checkout')
    root = next(root for root in roots if resolved.is_relative_to(root.resolve()))
    safe_path(path, root)
    return resolved


def write_json(path: Path, value: object) -> None:
    if 'raw' in path.parts or path.name == 'synth_cases.yaml':
        raise ValueError('read_only_input')
    path = _inside(path, ROOT/'out', ROOT/'data'/'ground_truth'/'e1502', ROOT/'data'/'mock_synth')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str)+'\n',
                    encoding='utf-8', newline='\n')


def validate_output(path: Path) -> None:
    """호출자 인자로 경계를 넓히지 않고 checkout 생성물 폴더만 허용한다."""
    if 'raw' in path.parts or path.name == 'synth_cases.yaml':
        raise ValueError('read_only_input')
    _inside(path, ROOT/'out', ROOT/'data'/'ground_truth'/'e1502', ROOT/'data'/'mock_synth')


@input_errors
def read_spec(path: Path) -> dict:
    path = _inside(path, ROOT/'data', ROOT/'out')
    # 날짜를 JSON 문자열로 바꾸되 YAML 불리언은 보존한다.
    try:
        result = yaml.safe_load(path.read_text(encoding='utf-8'))
    except yaml.YAMLError:
        raise ValueError('invalid_spec_yaml') from None
    return json.loads(json.dumps(require_mapping(result), default=str))


def walk_files(root: Path):
    """링크 디렉토리의 자식을 열기 전에 거부한다 (Windows junction 포함)."""
    safe_path(root, root)
    pending = [root]
    while pending:
        folder = pending.pop()
        for child in sorted(folder.iterdir()):
            safe_path(child, root)
            if child.is_dir():
                pending.append(child)
            elif child.is_file():
                yield child


@input_errors
def build_corpus_manifest(raw_dir: Path, kb_dir: Path) -> dict:
    raw_dir = _inside(raw_dir, ROOT/'data', ROOT/'out')
    kb_dir = _inside(kb_dir, ROOT/'data', ROOT/'out')
    documents, seen, copies = [], {}, {}
    skipped = 0
    for source, root in [('original', raw_dir), ('kms', kb_dir)]:
        safe_path(root, root)
        paths = sorted(walk_files(root), key=lambda p: (bool(re.search(r' \(\d+\)$', p.stem)), p))
        for path in paths:
            safe_path(path, root)
            if not path.is_file() or path.suffix.lower() not in {'.md', '.csv'}:
                continue
            digest = file_sha256(path)
            relative = path.relative_to(root).as_posix()
            metadata = {}
            if source == 'kms':
                text = path.read_text(encoding='utf-8')
                parts = text.split('---', 2)
                if len(parts) != 3 or parts[0].strip():
                    raise ValueError('missing_front_matter')
                try:
                    metadata = yaml.safe_load(parts[1])
                except yaml.YAMLError:
                    raise ValueError('invalid_knowledge_metadata') from None
                require_mapping(metadata)
            doc_id = metadata.get('id', 'raw:'+hashlib.sha256(relative.encode('utf-8')).hexdigest()[:16])
            version = str(metadata.get('version', 'unknown'))
            key = f'{source}:{relative}'
            canonical = path.with_stem(re.sub(r' \(\d+\)$', '', path.stem)).relative_to(root).as_posix()
            previous = copies.get((source, canonical))
            duplicate = seen.get(digest)
            duplicate_kind = 'exact' if duplicate else None
            similarity = None
            if not duplicate and previous and canonical != relative:
                if max(previous[1].stat().st_size, path.stat().st_size) > COPY_COMPARE_MAX_BYTES:
                    skipped += 1
                else:
                    similarity = SequenceMatcher(None, previous[1].read_bytes(), path.read_bytes()).ratio()
                # 파일명 사본 표지를 확인하되 내용이 다른 것은 exact 중복과 구분한다.
                if similarity is not None and similarity >= 0.95:
                    duplicate, duplicate_kind = previous[0], 'copy_variant'
            documents.append(dict(entry_id=key, doc_id=doc_id, source=source,
                source_path=path.absolute().as_posix(), relative_path=relative,
                kind=metadata.get('kind', 'csv' if path.suffix == '.csv' else 'markdown'),
                version=version, effective_from=metadata.get('effective_from'),
                effective_to=metadata.get('effective_to'), observed_at=None,
                observation_basis='not_recorded', item_ids=metadata.get('item_ids', []),
                sha256=digest, duplicate_of=duplicate, duplicate_kind=duplicate_kind,
                copy_similarity=similarity,
                retrieval_scope='body' if source == 'kms' else 'metadata_only'))
            seen.setdefault(digest, key)
            copies.setdefault((source, canonical), (key, path))
    return dict(documents=json.loads(json.dumps(documents, default=str)),
                roots={'original': raw_dir.absolute().as_posix(), 'kms': kb_dir.absolute().as_posix()},
                counts={s: sum(d['source'] == s for d in documents) for s in ('original', 'kms')},
                duplicates=sum(d['duplicate_of'] is not None for d in documents),
                copy_comparison_skipped_files=skipped, copy_comparison_limit_bytes=COPY_COMPARE_MAX_BYTES)


@input_errors
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', required=True, type=Path)
    parser.add_argument('--kb-dir', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    validate_output(args.out)
    result = build_corpus_manifest(args.raw_dir, args.kb_dir)
    write_json(args.out, result)
    print(json.dumps({'counts': result['counts'], 'duplicates': result['duplicates']}))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError):
        print('e1502: input or path error; no source content logged', file=sys.stderr)
        raise SystemExit(1) from None
