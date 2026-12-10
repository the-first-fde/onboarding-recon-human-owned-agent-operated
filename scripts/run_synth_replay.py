"""E15-02 합성 입력을 기존 replay API와 저장 응답만으로 실행한다."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import yaml

from eval import replay as rp
from recon.access import FailClosedError
from recon.collectors import MockCollector
from recon.drafter import CachedClient, Drafter
from recon.knowledge import KnowledgePolicyError, load_knowledge
from scripts.build_corpus_manifest import (
    require_mapping, safe_path, validate_output, walk_files, write_json, file_sha256,
)

ROOT = Path(__file__).resolve().parents[1]


def _inside(path: Path, *roots: Path) -> Path:
    resolved = path.resolve()
    if not any(resolved.is_relative_to(root.resolve()) for root in roots):
        raise ValueError('path_outside_checkout')
    root = next(root for root in roots if resolved.is_relative_to(root.resolve()))
    safe_path(path, root)
    return resolved


def _registered_path(relative):
    """manifest 경로는 이름 비교에만 쓰고 링크 검사는 실제 목록 항목에 한다."""
    requested = Path(relative)
    if requested.is_absolute() or '..' in requested.parts or not requested.parts or requested.parts[0] not in {'data', 'out'}:
        raise ValueError('invalid_holdout_manifest_path')
    current = ROOT
    for name in requested.parts:
        if not current.is_dir():
            return ROOT / requested
        selected = next((p for p in current.iterdir() if p.name == name), None)
        if selected is None:
            return ROOT / requested
        current = safe_path(selected, ROOT)
    return current


def _fixed_protected_paths():
    manifest = _inside(ROOT/'data'/'ground_truth'/'e1502'/'holdout_manifest.json', ROOT/'data')
    paths = [manifest]
    if manifest.exists():
        value = require_mapping(json.loads(manifest.read_text(encoding='utf-8')))
        paths.extend(_registered_path(value[key]) for key in ('inputs_path', 'truth_path'))
    return paths


def _physically_contains(parent, child):
    """기존 상위의 파일 ID와 미생성 경로의 나머지 부분으로 포함 관계를 검사한다."""
    anchor = parent
    while not anchor.exists():
        anchor = anchor.parent
    remaining = parent.relative_to(anchor).parts
    for candidate in (child, *child.parents):
        if candidate.exists() and os.path.samefile(anchor, candidate):
            suffix = child.relative_to(candidate).parts
            return suffix[:len(remaining)] == remaining
    return False


def _protect_outputs(outputs, protected):
    sources = [_inside(p, ROOT/'data', ROOT/'out') for p in protected]
    sources.extend(_fixed_protected_paths())
    for output in outputs:
        target = _inside(output, ROOT/'data', ROOT/'out')
        if any(_physically_contains(p, target) or _physically_contains(target, p)
               or target == p or target in p.parents or p in target.parents for p in sources):
            raise ValueError('replay_path_overlap')


def _folders(mock_root, split, allow_holdout, case_ids):
    if split not in {'dev', 'holdout'}:
        raise ValueError('invalid_split')
    markers = {part.casefold() for part in mock_root.parts} & {'dev', 'holdout'}
    if not allow_holdout and (split == 'holdout' or 'holdout' in markers):
        raise ValueError('holdout_requires_allow')
    if markers - {split}:
        raise ValueError('split_mock_mismatch')
    mock_root = _inside(mock_root, ROOT/'data', ROOT/'out')
    if mock_root.name.casefold() == split:
        root = mock_root
    else:
        matches = [child for child in mock_root.iterdir() if child.name.casefold() == split]
        if len(matches) != 1:
            raise ValueError('split_mock_mismatch')
        root = safe_path(matches[0], mock_root)
    folders = []
    for folder in sorted(root.iterdir()):
        safe_path(folder, root)
        if not folder.is_dir():
            continue
        if folder.name.casefold() in {'dev', 'holdout'}:
            raise ValueError('split_mock_mismatch')
        folders.append(folder)
    if case_ids is not None:
        if len(case_ids) != len(set(case_ids)) or not set(case_ids) <= {p.name for p in folders}:
            raise ValueError('invalid_case_selection')
        folders = [p for p in folders if p.name in case_ids]
    return folders


def _read_runs(path):
    path = _inside(path, ROOT/'out')
    if not path.exists():
        return {}
    try:
        runs = require_mapping(json.loads(path.read_text(encoding='utf-8')))
    except ValueError:
        raise ValueError('invalid_runs_mapping') from None
    if not all(isinstance(key, str) and isinstance(value, str) for key, value in runs.items()):
        raise ValueError('invalid_runs_mapping')
    return runs


def _input_snapshot(folder, split):
    names = {'cases.json', 'events.jsonl', 'checklist.jsonl', 'distractors.jsonl', 'decisions.jsonl'}
    files = [dict(path=p.relative_to(folder.parent).as_posix(), sha256=file_sha256(p))
             for p in sorted(walk_files(folder)) if p.parent == folder and p.name in names]
    return dict(schema_version='1.0', split=split, case_id=folder.name,
                input_root=folder.parent.relative_to(ROOT).as_posix(), files=files)


def _replay_case(folder, target, rules, kb, cache):
    # Collector 및 지식 로더가 링크를 따라가기 전에 입력 트리를 검사한다.
    for _ in walk_files(folder):
        pass
    mapper = rp._make_mapper('cached', kb, 0, rules=rules, cache_dir=cache)
    drafter = Drafter(CachedClient(None, cache))
    rp.replay(
        MockCollector(folder), rules, rp.DEFAULT_FROM, rp.DEFAULT_TO,
        runner=rp.RUNNERS['pipeline'], runner_name='pipeline', run_dir=target,
        mapper=mapper, knowledge=kb, kb=kb, drafter=drafter, drafter_mode='cached',
        decisions_path=folder / 'decisions.jsonl',
    )
    metadata = safe_path(target / 'run.json', target)
    run = require_mapping(json.loads(metadata.read_text(encoding='utf-8')))
    if run.get('freshness_failed'):
        raise ValueError('freshness_failed')


def _remove_result(folder, *, protected):
    _protect_outputs((folder,), protected)
    _inside(folder, ROOT/'out')
    if folder.exists():
        shutil.rmtree(folder)


def _output_snapshot(folder):
    return [{'path': p.relative_to(folder).as_posix(), 'sha256': file_sha256(p)}
            for p in sorted(walk_files(folder)) if p != folder / 'replay_inputs.json']


def _publish_case(folder, target, rules, kb, cache, split, *, protected):
    """실행별 임시 폴더의 결과·해시를 함께 게시하고 실패한 이전 결과도 제거한다."""
    protected = (*protected, folder, cache)
    _protect_outputs((target,), protected)
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix='.replay-', dir=target.parent))
    try:
        snapshot = _input_snapshot(folder, split)
        _replay_case(folder, staged, rules, kb, cache)
        if snapshot != _input_snapshot(folder, split):
            raise ValueError('replay_inputs_changed')
        snapshot['output_files'] = _output_snapshot(staged)
        write_json(staged / 'replay_inputs.json', snapshot)
        _remove_result(target, protected=protected)
        staged.replace(target)
    except Exception:
        _remove_result(target, protected=protected)
        raise
    finally:
        _remove_result(staged, protected=protected)


def run_synth_replay(*, data_root: Path, knowledge: Path, mock_root: Path, out: Path,
                     mapper='cached', drafter='cached', split='dev',
                     allow_holdout=False, case_ids=None):
    """split별 성공 목록을 병합하고 이번 실패는 목록에서 제외한다."""
    if mapper != 'cached' or drafter != 'cached':
        raise ValueError('cached_only')
    folders = _folders(mock_root, split, allow_holdout, case_ids)
    data_root = _inside(data_root, ROOT/'data', ROOT/'out')
    knowledge = _inside(knowledge, ROOT/'data', ROOT/'out')
    cache = safe_path(data_root / 'mock' / 'llm_cache', data_root)
    protected = (mock_root, data_root, knowledge, cache, *folders)
    runs_path = out.parent / f'runs_{split}.json'
    report_path = out.parent / f'{split}_replay_attempts.json'
    targets = [out / split / folder.name for folder in folders]
    _protect_outputs((out, runs_path, report_path, *targets), protected)
    validate_output(out)
    validate_output(runs_path)
    runs = _read_runs(runs_path)
    for root in (knowledge, cache):
        safe_path(root, root)
        if root.exists():
            for _ in walk_files(root):
                pass
    kb = load_knowledge(knowledge)
    safe_path(rp.RULES_PATH, rp.RULES_PATH.parent)
    rules = require_mapping(yaml.safe_load(rp.RULES_PATH.read_text(encoding='utf-8')))
    attempts = []
    for folder in folders:
        target = safe_path(out / split / folder.name, out)
        runs.pop(folder.name, None)
        try:
            write_json(runs_path, runs)
            _publish_case(folder, target, rules, kb, cache, split, protected=protected)
        except FailClosedError:
            raise
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError,
                IndexError, StopIteration, yaml.YAMLError) as error:
            _remove_result(target, protected=protected)
            reason = 'mapper_cache_miss' if isinstance(error, rp.MapperCacheMiss) else 'replay_failed'
            attempts.append(dict(case_id=folder.name, status='NOT RUN', reason=reason))
            continue
        runs[folder.name] = target.as_posix()
        attempts.append(dict(case_id=folder.name, status='PASS'))
    report = dict(split=split, mapper='cached', drafter='cached',
                  attempted=len(attempts), completed=sum(a['status'] == 'PASS' for a in attempts),
                  recorded=len(runs), attempts=attempts)
    write_json(runs_path, runs)
    write_json(report_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data-root', 'knowledge', 'mock-root', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('mapper', 'drafter'):
        parser.add_argument('--' + name, choices=['cached'], default='cached')
    parser.add_argument('--split', choices=['dev', 'holdout'], default='dev')
    parser.add_argument('--allow-holdout', action='store_true')
    parser.add_argument('--case-ids', nargs='+')
    args = parser.parse_args(argv)
    try:
        report = run_synth_replay(**vars(args))
    except KnowledgePolicyError as error:
        parser.exit(2, error.code + "\n")
    except FailClosedError as error:
        parser.exit(2, str(error) + "\n")
    except (OSError, ValueError, RuntimeError, yaml.YAMLError):
        parser.exit(2, 'invalid_replay_input\n')
    print(f"{report['split']} completed={report['completed']}; attempted={report['attempted']}")
    return int(report['completed'] != report['attempted'])


if __name__ == '__main__':
    raise SystemExit(main())
