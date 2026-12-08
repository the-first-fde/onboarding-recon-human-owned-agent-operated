"""E15-02 저장된 freshness 채점. source·split·signal 분모를 합치지 않는다."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timezone, timedelta
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from recon.output import read_freshness, RunSummary, Manifest
from recon.clock import kst_date
from eval.freshness_score import _pair_changes, FULL_FROM, FULL_TO
from scripts.build_corpus_manifest import (safe_path, write_json, validate_output,
                                          input_errors, require_mapping, file_sha256, walk_files)

UNSURE = '확인 필요'
ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_AUDIT_PATH = Path(__file__).resolve().parents[1]/'out'/'eval'/'e1502'/'holdout_access.jsonl'
LIMITATIONS = ['합성 위치 지표 N/A는 의도된 설계다. 원본 위치 분모를 케이스별로 반복하지 않는다.',
               '원본·합성·split·신호를 합산하지 않는다. 합성 결과는 현업 성능이 아니다.',
               '실행 누락은 NOT RUN이며, VM-05는 판 관측 전 반영 전 N/A다.']


def fraction(numerator, denominator):
    return dict(numerator=numerator, denominator=denominator)


def _inside(path: Path, *roots: Path) -> Path:
    resolved = path.resolve()
    if not any(resolved.is_relative_to(root.resolve()) for root in roots):
        raise ValueError('path_outside_checkout')
    root = next(root for root in roots if resolved.is_relative_to(root.resolve()))
    safe_path(path, root)
    return resolved


def _audit(path, action, day, **fields):
    path = _inside(path, ROOT/'out')
    records = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    number = sum(r['action'] == 'score_attempt' for r in records) + (action == 'score_attempt')
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(timestamp=datetime.now(timezone.utc).isoformat(), access_number=number,
                  action=action, split='holdout', day=str(day), truth_sha256=None, case_ids=[])
    record.update(fields)
    with path.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(record, ensure_ascii=False)+'\n')


def _manifest_path():
    return _inside(ROOT/'data'/'ground_truth'/'e1502'/'holdout_manifest.json', ROOT/'data')


def _holdout_snapshot(truth, inputs):
    truth = _inside(truth, ROOT/'data', ROOT/'out')
    inputs = _inside(inputs, ROOT/'data'/'mock_synth', ROOT/'out')
    if inputs.name.casefold() != 'holdout':
        raise ValueError('holdout_input_directory_required')
    files = [dict(path=p.relative_to(inputs).as_posix(), sha256=file_sha256(p))
             for p in sorted(walk_files(inputs))]
    if not files:
        raise ValueError('empty_holdout_inputs')
    tree = hashlib.sha256(json.dumps(files, sort_keys=True).encode('utf-8')).hexdigest()
    return dict(schema_version='1.0', truth_path=truth.relative_to(ROOT).as_posix(),
                truth_sha256=file_sha256(truth), inputs_path=inputs.relative_to(ROOT).as_posix(),
                input_files=files, input_tree_sha256=tree)


def freeze_holdout(truth, inputs):
    """라벨을 파싱하지 않고 최초 해시만 고정한다. 재고정·덮어쓰기는 금지한다."""
    target = _manifest_path()
    _protect_output(target, truth, None, protect_manifest=False)
    audit = ROOT/'out'/'eval'/'e1502'/'holdout_access.jsonl'
    _audit(audit, 'manifest_freeze_attempt', None)
    snapshot = _holdout_snapshot(truth, inputs)
    if target.exists():
        existing = require_mapping(json.loads(target.read_text(encoding='utf-8')))
        if existing != snapshot:
            raise ValueError('holdout_manifest_already_frozen')
        _audit(audit, 'manifest_freeze_checked', None, truth_sha256=snapshot['truth_sha256'])
        return existing
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(snapshot, ensure_ascii=False, indent=2)+'\n')
    _audit(audit, 'manifest_frozen', None, truth_sha256=snapshot['truth_sha256'],
           input_tree_sha256=snapshot['input_tree_sha256'])
    return snapshot


def _listed_holdout_input(relative):
    """manifest의 경로는 이름 비교에만 쓰고 checkout 목록에서 고른다."""
    requested = Path(relative)
    if requested.is_absolute() or '..' in requested.parts or not requested.parts:
        raise ValueError('invalid_manifest_input')
    if requested.parts[0] not in {'data', 'out'}:
        raise ValueError('invalid_manifest_input')
    if requested.parts[0] == 'data' and not requested.is_relative_to(Path('data')/'mock_synth'):
        raise ValueError('invalid_manifest_input')
    if requested.name.casefold() != 'holdout':
        raise ValueError('invalid_manifest_input')
    current = safe_path(ROOT, ROOT)
    for name in requested.parts:
        selected = next((entry for entry in current.iterdir()
                         if os.path.normcase(entry.name) == os.path.normcase(name)), None)
        if selected is None:
            raise ValueError('holdout_manifest_mismatch')
        if selected.is_symlink() or getattr(selected, 'is_junction', lambda: False)():
            raise ValueError('linked_path')
        current = selected
    return current


def _verify_holdout(truth, audit_path, day, run_dirs):
    try:
        manifest = require_mapping(json.loads(_manifest_path().read_text(encoding='utf-8')))
    except (OSError, ValueError):
        _audit(audit_path, 'manifest_rejected', day, reason='holdout_manifest_mismatch')
        raise ValueError('holdout_manifest_mismatch') from None
    _verify_replay_inputs(run_dirs, manifest, audit_path, day)
    try:
        if not isinstance(truth, Path):
            raise ValueError('holdout_truth_file_required')
        inputs = _listed_holdout_input(manifest['inputs_path'])
        if _holdout_snapshot(truth, inputs) != manifest:
            raise ValueError('holdout_manifest_mismatch')
    except (OSError, ValueError, KeyError, TypeError):
        _audit(audit_path, 'manifest_rejected', day, reason='holdout_manifest_mismatch')
        raise ValueError('holdout_manifest_mismatch') from None
    _audit(audit_path, 'manifest_verified', day)
    return manifest


def _registered_holdout_paths():
    """고정 manifest의 경로는 IO하지 않고 보호 대상 이름으로만 쓴다."""
    target = _manifest_path()
    if not target.exists():
        return []
    manifest = require_mapping(json.loads(target.read_text(encoding='utf-8')))
    paths = []
    for key in ('truth_path', 'inputs_path'):
        relative = Path(manifest[key])
        if relative.is_absolute() or '..' in relative.parts or not relative.parts or relative.parts[0] not in {'data', 'out'}:
            raise ValueError('invalid_manifest_path')
        paths.append(ROOT / relative)
    return paths


def _protect_output(output, truth, audit, *, protect_manifest=True):
    output = output.resolve()
    protected = [Path(truth).resolve(), HOLDOUT_AUDIT_PATH.resolve()]
    if audit is not None:
        protected.append(Path(audit).resolve())
    if protect_manifest:
        protected.extend([_manifest_path(), *_registered_holdout_paths()])
    if any(output == p or output in p.parents or p in output.parents for p in protected):
        raise ValueError('protected_output_path')


def _authorize(split, allow_holdout, audit_path, day):
    if split not in {'original', 'dev', 'holdout'}:
        raise ValueError('invalid_split')
    if split != 'holdout':
        return
    if not allow_holdout:
        raise PermissionError('holdout_requires_explicit_option')
    if audit_path is None:
        raise ValueError('holdout_requires_audit_path')
    if Path(audit_path).absolute() != HOLDOUT_AUDIT_PATH.absolute():
        raise ValueError('invalid_holdout_audit_path')
    _audit(audit_path, 'score_attempt', day)


def _truth_payload(truth):
    if isinstance(truth, Path):
        truth = _inside(truth, ROOT/'data', ROOT/'out')
        return truth.read_bytes()
    return json.dumps(require_mapping(truth), sort_keys=True, default=str).encode('utf-8')


def _audit_ids(value):
    rows = (value or {}).get('synthetic', {}).get('holdout', [])
    ids = [r['id'] for r in rows]
    if any(not isinstance(c, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', c) for c in ids):
        raise ValueError('invalid_case_id')
    return sorted(ids)


def _load_truth(truth, split, audit_path, day):
    payload, value = _truth_payload(truth), None
    try:
        value = require_mapping(json.loads(payload.decode('utf-8')))
    finally:
        if split == 'holdout':
            try:
                ids = _audit_ids(value)
            except (AttributeError, KeyError, TypeError, ValueError):
                ids = []
            _audit(audit_path, 'truth_access', day, truth_sha256=hashlib.sha256(payload).hexdigest(),
                   case_ids=ids)
    if split == 'holdout':
        _audit_ids(value)
    if split != 'original' and set(value['synthetic']) != {split}:
        raise ValueError('truth_split_mismatch')
    if split != 'original' and any(c['split'] != split for c in value['synthetic'][split]):
        raise ValueError('truth_split_mismatch')
    return value


def _select_run_path(path, *children):
    """runs의 문자열은 이름 비교에만 쓰고 IO 경로는 out 목록에서 고른다."""
    if path is None:
        return None
    requested = Path(path)
    if '..' in requested.parts:
        return None
    if not requested.is_absolute():
        requested = Path.cwd()/requested
    root = safe_path(ROOT/'out', ROOT/'out')
    if not requested.is_relative_to(root):
        return None
    parts = (*requested.relative_to(root).parts, *children)
    current = root
    for name in parts:
        try:
            selected = next((entry for entry in current.iterdir()
                             if os.path.normcase(entry.name) == os.path.normcase(name)), None)
        except (FileNotFoundError, NotADirectoryError):
            return None
        if selected is None:
            return None
        if selected.is_symlink() or getattr(selected, 'is_junction', lambda: False)():
            raise ValueError('linked_path')
        current = selected
    return current


def _replay_inputs(path):
    target = _select_run_path(path, 'replay_inputs.json')
    return require_mapping(json.loads(target.read_text(encoding='utf-8'))) if target else None


def _verify_run_inventory(run_dirs, manifest, audit, day):
    expected = {Path(row['path']).parts[0] for row in manifest['input_files']
                if len(Path(row['path']).parts) > 1}
    if not expected or set(run_dirs) != expected:
        _audit(audit, 'replay_inputs_rejected', day, reason='holdout_run_inventory_mismatch')
        raise ValueError('holdout_run_inventory_mismatch')


def _verify_replay_outputs(path, sidecar):
    folder = _select_run_path(path)
    if folder is None:
        raise ValueError('holdout_replay_outputs_mismatch')
    files = [{'path': p.relative_to(folder).as_posix(), 'sha256': file_sha256(p)}
             for p in sorted(walk_files(folder)) if p != folder / 'replay_inputs.json']
    if not files or sidecar.get('output_files') != files:
        raise ValueError('holdout_replay_outputs_mismatch')


def _verify_replay_inputs(run_dirs, manifest, audit, day):
    """고정 케이스·입력·출력 해시를 정답 bytes 접근보다 먼저 검증한다."""
    _verify_run_inventory(run_dirs, manifest, audit, day)
    reason = 'holdout_replay_inputs_mismatch'
    try:
        for case, path in run_dirs.items():
            sidecar = _replay_inputs(path)
            expected = [row for row in manifest['input_files'] if Path(row['path']).parts[0] == case]
            fields = {'schema_version': '1.0', 'split': 'holdout', 'case_id': case, 'input_root': manifest['inputs_path'], 'files': expected}
            if not sidecar or any(sidecar.get(key) != value for key, value in fields.items()):
                raise ValueError(reason)
            reason = 'holdout_replay_outputs_mismatch'
            _verify_replay_outputs(path, sidecar)
            reason = 'holdout_replay_inputs_mismatch'
    except (OSError, ValueError, KeyError, TypeError):
        _audit(audit, 'replay_inputs_rejected', day, reason=reason)
        raise ValueError(reason) from None
    _audit(audit, 'replay_inputs_verified', day, case_ids=sorted(run_dirs))


def _load_run(path, day):
    target = _select_run_path(path, day.isoformat(), 'freshness.json')
    if target is None:
        return None
    result = read_freshness(target)
    if kst_date(result.as_of) != day:
        raise ValueError('run_day_mismatch')
    return result


def _run_metadata(path, run):
    if run is None:
        return None
    result = {key: getattr(run, key, None) for key in ('runner', 'rules_version', 'knowledge_version')}
    result['run_path'] = Path(path).as_posix()
    try:
        result['replay_inputs'] = _replay_inputs(path)
    except (OSError, ValueError):
        result['replay_inputs'] = None
        result['replay_inputs_status'] = 'invalid'
    summary = _select_run_path(path, 'run.json')
    conditions, reasons = None, []
    try:
        if summary is not None:
            conditions = RunSummary.model_validate_json(summary.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        reasons.append('invalid_run_summary')
    if conditions is not None:
        result.update({key: getattr(conditions, key) for key in
                       ('mapper_mode', 'drafter_mode', 'api_calls', 'full_range', 'limits')})
    else:
        result['conditions'] = 'unknown: run.json missing; functional verification only'
    details = _official_details(path, run, conditions)
    result.update(details)
    result['official_reasons'].extend(reasons)
    result['model'] = 'not_recorded_in_run_contract'
    return result


def _official_details(path, run, summary):
    """E15-02의 전체 기간 실행·날짜 스냅샷 조건을 계약 모델에 적용한다."""
    reasons, cases = [], []
    target = _select_run_path(path, 'manifest.json')
    manifest = None
    try:
        if target is not None:
            manifest = Manifest.model_validate_json(target.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        reasons.append('invalid_manifest')
    if manifest is None:
        reasons.append('manifest_missing')
    else:
        reasons.extend(_manifest_reasons(manifest, run))
        cases = [c.case_id for c in manifest.cases]
    if summary is None:
        reasons.append('run_summary_missing')
    else:
        reasons.extend('limit:'+limit for limit in summary.limits)
        if not summary.full_range or (summary.from_, summary.to) != (FULL_FROM, FULL_TO):
            reasons.append('partial_run_summary')
        if summary.freshness_failed:
            reasons.append('freshness_failed')
        if summary.drafter_mode == 'none':
            reasons.append('draft_disabled')
        if manifest and ((summary.from_, summary.to, summary.runner) !=
                         (manifest.from_, manifest.to, manifest.runner)):
            reasons.append('run_manifest_mismatch')
    last_day = manifest.to if manifest else summary.to if summary else None
    return dict(official_reasons=sorted(set(reasons)), manifest_case_ids=cases,
                run_last_day=str(last_day) if last_day else None,
                scored_day=str(kst_date(run.as_of)) if getattr(run, 'as_of', None) else None)


def _manifest_reasons(manifest, run):
    reasons = []
    if (manifest.from_, manifest.to) != (FULL_FROM, FULL_TO):
        reasons.append('partial_manifest_range')
    day = kst_date(run.as_of) if getattr(run, 'as_of', None) else None
    if day not in manifest.dates:
        reasons.append('day_not_in_manifest')
    if day is None or not FULL_FROM <= day <= FULL_TO:
        reasons.append('scored_day_outside_full_range')
    else:
        complete = [FULL_FROM+timedelta(days=n) for n in range((day-FULL_FROM).days+1)]
        observed = sorted(d for d in manifest.dates if FULL_FROM <= d <= day)
        if observed != complete:
            reasons.append('incomplete_manifest_dates')
    if run.runner != manifest.runner:
        reasons.append('runner_mismatch')
    return reasons


def _base_metrics(location_count, retro, reflection_count, available):
    metrics = {key: fraction(0 if available else None, den) for key, den in (
        ('VM-02a', location_count), ('VM-02b', location_count),
        ('VM-04a', sum(r['expected'] == 'target' for r in retro)),
        ('VM-04b', sum(r['expected'] == 'target' for r in retro)),
        ('VM-04c', 0), ('VM-05', reflection_count))}
    for key in ('VM-03a', 'VM-03b'):
        metrics[key] = dict(count=0 if available else None, signal_count=1)
    metrics['VM-04d'] = dict(count=0 if available else None, signal_count=1)
    counts = dict(unsure_truth=sum(r['expected'] == 'unsure' for r in retro),
        not_target_truth=sum(r['expected'] == 'not_target' for r in retro),
        unsure_matches=0, not_target_proposals=0, retro_false_confirmed=0,
        due_missing=0, due_unverifiable=0, duplicate_proposals=0)
    return metrics, counts


def _location_pairs(locations, proposals):
    numbered = [(i, r) for i, r in enumerate(locations) if r.get('item_id')]
    pairs, _ = _pair_changes([p for p in proposals if p.target.doc_id == 'onboarding-checklist'],
                             [r for _, r in numbered])
    matched = {numbered[i][0]: p for i, p in pairs.items()}
    used = {p.proposal_id for p in matched.values()}
    for i, row in enumerate(locations):
        if row.get('item_id'):
            continue
        p = next((p for p in proposals if p.target.doc_id == row['doc_id']
                  and p.source.effective_from.isoformat() == row['basis_date']
                  and p.proposal_id not in used), None)
        if p:
            matched[i] = p
            used.add(p.proposal_id)
    return matched


def _location_metrics(locations, proposals, pairs, metrics):
    for i, p in pairs.items():
        metrics['VM-02a']['numerator'] += 1
        if p.judgement != UNSURE:
            key = 'VM-03a' if locations[i].get('reflection') == UNSURE else 'VM-02b'
            metrics[key]['count' if key == 'VM-03a' else 'numerator'] += 1
    used = {p.proposal_id for p in pairs.values()}
    for p in proposals:
        if p.proposal_id not in used:
            metrics['VM-03b' if p.judgement == UNSURE else 'VM-03a']['count'] += 1


def _independent_items(proposals, locations):
    result = {}
    locations = [row for row in locations if row.get('item_id')]
    for p in proposals:
        pairs, _ = _pair_changes([p], locations)
        result[id(p)] = next((locations[i]['item_id'] for i in pairs), None)
    return result


def _retro_predictions(proposals, items, counts):
    found = {}
    for p in proposals:
        for r in p.retro:
            key = (p.source.effective_from.isoformat(), r.case_id, r.item_id or items.get(id(p)))
            counts['duplicate_proposals'] += key in found
            found.setdefault(key, []).append((p, r))
    return found


def _confirmed(got):
    return bool(got and got[0].judgement != UNSURE and got[1].status != UNSURE)


def _retro_row(row, got, metrics, counts):
    got = got or []
    if row['expected'] != 'target':
        counts['not_target_proposals' if row['expected'] == 'not_target' else 'unsure_matches'] += (
            bool(got) if row['expected'] == 'not_target' else any(r.status == UNSURE for _, r in got))
        counts['retro_false_confirmed'] += any(_confirmed(pair) for pair in got)
        return
    if not got:
        counts['due_missing'] += 1
        return
    metrics['VM-04a']['numerator'] += 1
    metrics['VM-04b']['numerator'] += any(_confirmed(pair) for pair in got)
    for _, r in got:
        if r.due is None:
            counts['due_missing'] += 1
        elif row.get('due') in (None, 'unsure'):
            counts['due_unverifiable'] += 1
        else:
            metrics['VM-04c']['numerator'] += r.due.isoformat() == row['due']


def _retro_metrics(rows, found, metrics, counts):
    metrics['VM-04c']['denominator'] = sum(r.due is not None for pairs in found.values() for _, r in pairs)
    expected = set()
    for row in rows:
        key = (row['basis_date'], row['case_id'], row['item_id'])
        expected.add(key)
        _retro_row(row, found.get(key), metrics, counts)
    counts['retro_false_confirmed'] += sum(any(_confirmed(pair) for pair in got)
                                         for key, got in found.items() if key not in expected)
    metrics['VM-04d']['count'] = counts['retro_false_confirmed']


def _template_observed(truth, signal):
    versions = [s['template_on'] for s in truth['signals'].values() if s['signal_on'] == signal]
    if len(versions) != 1:
        raise ValueError('signal_observation_required')
    return versions[0]


def _original_metrics(locations, retro, props, available, before_observation):
    metrics, counts = _base_metrics(len(locations), retro, len(locations), available)
    if available:
        pairs = _location_pairs(locations, props)
        _location_metrics(locations, props, pairs, metrics)
        items = _independent_items(props, locations)
        found = _retro_predictions(props, items, counts)
        _retro_metrics(retro, found, metrics, counts)
        if not before_observation:
            metrics['VM-05']['numerator'] = sum(p.reflection.status == locations[i]['reflection']
                                                for i, p in pairs.items())
    if before_observation:
        metrics['VM-05'] = dict(numerator=None, denominator=0, status='N/A', reason='반영 전')
    return metrics, counts


def _original_retro(truth, signal):
    result = []
    for row in truth['original']['retro']:
        if row['basis_date'] != signal:
            continue
        if not row.get('case_id'):
            raise ValueError('original_case_id_required')
        due = row.get('due')
        if due is None and row.get('version') in truth['signals']:
            due = truth['signals'][row['version']].get('retro_due')
        result.append(dict(row, expected='target', due=due))
    return result


def _original_groups(run_dirs, truth, day, metadata):
    original = truth['original']
    if original is None:
        raise ValueError('original_truth_missing')
    run = _load_run(run_dirs.get('original'), day)
    metadata['original'] = _run_metadata(run_dirs.get('original'), run)
    signals = sorted({r['basis_date'] for r in original['changes'] if r['in_scope']
                      and r['basis_date'] <= str(day)})
    groups = []
    for signal in signals:
        locations = [r for r in [*original['changes'], *original['targets']]
                     if r.get('in_scope', True) and r['basis_date'] == signal]
        retro = _original_retro(truth, signal)
        props = [p for p in run.proposals if p.source.effective_from.isoformat() == signal] if run else []
        metrics, counts = _original_metrics(locations, retro, props, run is not None,
                                           str(day) < _template_observed(truth, signal))
        groups.append(dict(source='original', split='original', signal_on=signal,
            status='SCORED' if run else 'NOT RUN', metrics=metrics, counts=counts,
            missing_runs=[] if run else ['original']))
    return groups


def _latest_labels(case, truth, day):
    latest = {}
    for label in case['labels']:
        signal = truth['signals'][label['signal']]['signal_on']
        selector = label.get('as_of')
        at = truth['as_of'].get(selector, selector) if selector else signal
        if signal > str(day) or at > str(day):
            continue
        key = (label['signal'], label['item_id'])
        if key not in latest or at > latest[key][0]:
            latest[key] = (at, dict(label, case_id=case['id'], basis_date=signal))
    return [label for _, label in latest.values()]


def _reflection_labels(case, truth, day):
    rows = []
    for label in case.get('reflection_labels', []):
        if 'signal' not in label:
            raise ValueError('reflection_signal_required')
        signal = truth['signals'][label['signal']]['signal_on']
        reflected = case.get('retro_reflected', {}).get(label['item_id'])
        expected = label['expected'] if not reflected or reflected <= str(day) else '남음'
        if signal <= str(day):
            rows.append(dict(label, case_id=case['id'], basis_date=signal, reflection=expected))
    return rows


def _collect_synthetic(run_dirs, truth, split, day, metadata):
    groups = defaultdict(lambda: dict(retro=[], reflections=[], proposals=[], missing=[]))
    for case in truth['synthetic'][split]:
        run = _load_run(run_dirs.get(case['id']), day)
        metadata[case['id']] = _run_metadata(run_dirs.get(case['id']), run)
        for label in _latest_labels(case, truth, day):
            group = groups[label['basis_date']]
            group['retro'].append(label)
            if run is None:
                group['missing'].append(case['id'])
        for row in _reflection_labels(case, truth, day):
            groups[row['basis_date']]['reflections'].append(row)
            if run is None:
                groups[row['basis_date']]['missing'].append(case['id'])
        if run:
            for p in run.proposals:
                groups[p.source.effective_from.isoformat()]['proposals'].append(p)
    return groups


def _synthetic_metrics(rows, pairing):
    available = not rows['missing']
    metrics, counts = _base_metrics(0, rows['retro'], len(rows['reflections']), available)
    if available:
        items = _independent_items(rows['proposals'], pairing)
        found = _retro_predictions(rows['proposals'], items, counts)
        _retro_metrics(rows['retro'], found, metrics, counts)
        for row in rows['reflections']:
            got = found.get((row['basis_date'], row['case_id'], row['item_id']))
            metrics['VM-05']['numerator'] += any(r.status == row['reflection'] for _, r in (got or []))
    for key in ('VM-02a', 'VM-02b'):
        metrics[key] = dict(numerator=None, denominator=0, status='N/A: original locations only')
    for key in ('VM-03a', 'VM-03b'):
        metrics[key] = dict(count=None, signal_count=0, status='N/A: original locations only')
    return metrics, counts


def _draft_status(metadata, case_count):
    conditions = [m for m in metadata.values() if m]
    if len(conditions) != case_count or not conditions:
        return 'NOT MEASURED: missing run or conditions'
    if all(m.get('drafter_mode') == 'cached' and not
           {'draft_cache_miss', 'draft_failed'} & set(m.get('limits', [])) for m in conditions):
        return 'cached: no draft cache miss observed'
    return 'NOT MEASURED: draft mode or cache conditions'


def _synthetic_groups(run_dirs, truth, split, day, metadata):
    groups = []
    collected = _collect_synthetic(run_dirs, truth, split, day, metadata)
    draft = _draft_status(metadata, len(truth['synthetic'][split]))
    for signal, rows in sorted(collected.items()):
        pairing = [r for r in truth.get('location_pairing', [])
                   if r.get('in_scope') and r['basis_date'] == signal]
        metrics, counts = _synthetic_metrics(rows, pairing)
        groups.append(dict(source='synthetic', split=split, signal_on=signal,
            status='NOT RUN' if rows['missing'] else 'SCORED', metrics=metrics, counts=counts,
            missing_runs=sorted(set(rows['missing'])), draft=draft))
    return groups


def _check_conditions(metadata):
    for field in ('runner', 'rules_version', 'knowledge_version', 'mapper_mode', 'drafter_mode'):
        known = {m[field] for m in metadata.values() if m and m.get(field) is not None}
        if len(known) > 1:
            raise ValueError('mixed_run_conditions: score different modes separately')


def _official_eligibility(metadata, truth, split):
    reasons = []
    expected = ({'original': {r['case_id'] for r in truth['original']['retro']}}
                if split == 'original' else {c['id']: {c['id']} for c in truth['synthetic'][split]})
    for case, ids in expected.items():
        entry = metadata.get(case)
        if entry is None:
            reasons.append(case+':missing_run')
            continue
        reasons.extend(case+':'+reason for reason in entry.get('official_reasons', ['conditions_unknown']))
        if not ids <= set(entry.get('manifest_case_ids', [])):
            reasons.append(case+':missing_manifest_cases')
    if not expected:
        reasons.append('no_cases')
    return sorted(set(reasons))


def _run_last_day(metadata):
    days = {entry.get('run_last_day') if entry else None for entry in metadata.values()}
    return next(iter(days)) if len(days) == 1 else None


@input_errors
def score_expanded(run_dirs, truth, split, day, *, allow_holdout=False, audit_path=None):
    _authorize(split, allow_holdout, audit_path, day)
    if split == 'holdout':
        _verify_holdout(truth, audit_path, day, run_dirs)
    truth = _load_truth(truth, split, audit_path, day)
    metadata = {}
    groups = (_original_groups(run_dirs, truth, day, metadata) if split == 'original' else
              _synthetic_groups(run_dirs, truth, split, day, metadata))
    _check_conditions(metadata)
    missing = sorted(case for case, value in metadata.items() if value is None)
    official_reasons = _official_eligibility(metadata, truth, split)
    return dict(day=str(day), scored_day=str(day), run_last_day=_run_last_day(metadata),
                groups=groups, run_metadata=metadata, limitations=LIMITATIONS,
                missing_runs=missing, status='NOT RUN' if missing else 'SCORED',
                official_eligible=not official_reasons, official_ineligibility_reasons=official_reasons,
                usage='functional verification only; not MVP acceptance' if official_reasons else 'official eligible',
                note='separate source/split/signal denominators; no combined score')


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--truth', type=Path, required=True)
    parser.add_argument('--runs', type=Path)
    parser.add_argument('--split', choices=('original', 'dev', 'holdout'), default='dev')
    parser.add_argument('--day', type=date.fromisoformat)
    parser.add_argument('--allow-holdout', action='store_true')
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--freeze-holdout', action='store_true')
    parser.add_argument('--holdout-input', type=Path)
    args = parser.parse_args(argv)
    if args.freeze_holdout:
        if args.holdout_input is None:
            parser.error('--freeze-holdout requires --holdout-input')
    elif args.runs is None or args.day is None or args.out is None:
        parser.error('scoring requires --runs --day --out')
    if args.split == 'holdout' and not args.allow_holdout:
        if not args.freeze_holdout:
            parser.error('holdout requires --allow-holdout and fixed --audit')
    return args


@input_errors
def main(argv=None) -> None:
    args = _arguments(argv)
    if args.freeze_holdout:
        freeze_holdout(args.truth, args.holdout_input)
        print('holdout manifest frozen; no scoring performed')
        return
    _protect_output(args.out, args.truth, args.audit)
    validate_output(args.out)
    runs_path = _inside(args.runs, ROOT/'data', ROOT/'out')
    truth_path = _inside(args.truth, ROOT/'data', ROOT/'out')
    runs = require_mapping(json.loads(runs_path.read_text(encoding='utf-8')))
    result = score_expanded(runs, truth_path, args.split, args.day,
                            allow_holdout=args.allow_holdout, audit_path=args.audit)
    write_json(args.out, result)
    print('groups='+str(len(result['groups'])))


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError):
        print('e1502: input or path error; no source content logged', file=sys.stderr)
        raise SystemExit(1) from None
