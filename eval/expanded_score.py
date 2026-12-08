"""E15-02 저장된 freshness 채점. source·split·signal 분모를 합치지 않는다."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timezone
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from recon.output import read_freshness, RunSummary
from recon.clock import kst_date
from eval.freshness_score import _pair_changes
from scripts.build_corpus_manifest import (safe_path, write_json, validate_output,
                                          input_errors, require_mapping)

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
    summary = _select_run_path(path, 'run.json')
    if summary is not None:
        conditions = RunSummary.model_validate_json(summary.read_text(encoding='utf-8'))
        result.update({key: getattr(conditions, key) for key in
                       ('mapper_mode', 'drafter_mode', 'api_calls', 'full_range', 'limits')})
    else:
        result['conditions'] = 'unknown: run.json missing; functional verification only'
    result['model'] = 'not_recorded_in_run_contract'
    return result


def _base_metrics(location_count, retro, reflection_count, available):
    metrics = {key: fraction(0 if available else None, den) for key, den in (
        ('VM-02a', location_count), ('VM-02b', location_count),
        ('VM-04a', sum(r['expected'] == 'target' for r in retro)),
        ('VM-04b', sum(r['expected'] == 'target' for r in retro)),
        ('VM-04c', 0), ('VM-05', reflection_count))}
    for key in ('VM-03a', 'VM-03b'):
        metrics[key] = dict(count=0 if available else None, signal_count=1)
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
            found[key] = (p, r)
    return found


def _confirmed(got):
    return bool(got and got[0].judgement != UNSURE and got[1].status != UNSURE)


def _retro_row(row, got, metrics, counts):
    if row['expected'] != 'target':
        counts['not_target_proposals' if row['expected'] == 'not_target' else 'unsure_matches'] += (
            bool(got) if row['expected'] == 'not_target' else bool(got and got[1].status == UNSURE))
        counts['retro_false_confirmed'] += _confirmed(got)
        return
    if not got:
        counts['due_missing'] += 1
        return
    p, r = got
    metrics['VM-04a']['numerator'] += 1
    metrics['VM-04b']['numerator'] += _confirmed(got)
    if r.due is None:
        counts['due_missing'] += 1
    elif row.get('due') in (None, 'unsure'):
        counts['due_unverifiable'] += 1
    else:
        metrics['VM-04c']['numerator'] += r.due.isoformat() == row['due']


def _retro_metrics(rows, found, metrics, counts):
    metrics['VM-04c']['denominator'] = sum(r.due is not None for _, r in found.values())
    expected = set()
    for row in rows:
        key = (row['basis_date'], row['case_id'], row['item_id'])
        expected.add(key)
        _retro_row(row, found.get(key), metrics, counts)
    counts['retro_false_confirmed'] += sum(_confirmed(got) for key, got in found.items() if key not in expected)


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
        items = {id(p): locations[i].get('item_id') for i, p in pairs.items()}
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
            metrics['VM-05']['numerator'] += bool(got and got[1].status == row['reflection'])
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
    conditions = {(m.get('runner'), m.get('rules_version'), m.get('knowledge_version'),
                   m.get('mapper_mode'), m.get('drafter_mode')) for m in metadata.values() if m}
    if len(conditions) > 1:
        raise ValueError('mixed_run_conditions: score different modes separately')


@input_errors
def score_expanded(run_dirs, truth, split, day, *, allow_holdout=False, audit_path=None):
    _authorize(split, allow_holdout, audit_path, day)
    truth = _load_truth(truth, split, audit_path, day)
    metadata = {}
    groups = (_original_groups(run_dirs, truth, day, metadata) if split == 'original' else
              _synthetic_groups(run_dirs, truth, split, day, metadata))
    _check_conditions(metadata)
    missing = sorted(case for case, value in metadata.items() if value is None)
    return dict(day=str(day), groups=groups, run_metadata=metadata, limitations=LIMITATIONS,
                missing_runs=missing, status='NOT RUN' if missing else 'SCORED',
                note='separate source/split/signal denominators; no combined score')


@input_errors
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--truth', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--split', choices=('original', 'dev', 'holdout'), default='dev')
    parser.add_argument('--day', type=date.fromisoformat, required=True)
    parser.add_argument('--allow-holdout', action='store_true')
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.split == 'holdout' and not args.allow_holdout:
        parser.error('holdout requires --allow-holdout and fixed --audit')
    validate_output(args.out)
    runs_path = _inside(args.runs, ROOT/'data', ROOT/'out')
    truth_path = _inside(args.truth, ROOT/'data', ROOT/'out')
    runs = require_mapping(json.loads(runs_path.read_text(encoding='utf-8')))
    result = score_expanded(runs, truth_path, args.split, args.day,
                            allow_holdout=args.allow_holdout, audit_path=args.audit)
    write_json(args.out, result)
    print('groups='+str(len(result['groups'])))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError):
        print('e1502: input or path error; no source content logged', file=sys.stderr)
        raise SystemExit(1) from None
