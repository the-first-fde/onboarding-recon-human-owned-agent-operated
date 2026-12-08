"""E15-02 승인 명세 → 케이스별 MockCollector 입력. 정답 라벨은 출력하지 않는다."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys
from datetime import datetime, timezone

from scripts.build_corpus_manifest import read_spec, safe_path, write_json, validate_output, input_errors
from scripts.build_expanded_truth import validate_spec


LIMIT_FIELDS = ('resigned_on', 'withdrawn_on', 'reinstated_on', 'probation_end', 'laptop_given_on')
ROOT = Path(__file__).resolve().parents[1]


def _inside(path: Path, *roots: Path) -> Path:
    resolved = path.resolve()
    if not any(resolved.is_relative_to(root.resolve()) for root in roots):
        raise ValueError('path_outside_checkout')
    root = next(root for root in roots if resolved.is_relative_to(root.resolve()))
    safe_path(path, root)
    return resolved


@input_errors
def selected_signals(original_events: Path | None, signal_refs) -> list[dict]:
    """명시적으로 승인된 ref만 선택하며, 원본 이벤트를 재작성하지 않는다."""
    refs = list(signal_refs)
    if bool(original_events) != bool(refs) or len(refs) != len(set(refs)):
        raise ValueError('signal_source_and_unique_refs_required')
    if original_events is None:
        return []
    original_events = _inside(original_events, ROOT/'data', ROOT/'out')
    found = {}
    with original_events.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('ref') not in refs:
                continue
            if row['ref'] in found or row.get('case_hint') is not None or row.get('kind') == 'dm':
                raise ValueError('duplicate_or_personal_signal')
            found[row['ref']] = row
    if set(found) != set(refs):
        raise ValueError('signal_ref_missing')
    return [found[ref] for ref in refs]


def _event_order(event):
    timestamp = datetime.fromisoformat(event['ts'])
    if timestamp.tzinfo is None:
        raise ValueError('event_timezone_required')
    return timestamp.astimezone(timezone.utc), event['ref']


@input_errors
def build_synth_cases(spec: dict, out_dir: Path, *, original_events: Path | None = None,
                      signal_refs=(), split: str | None = None) -> dict:
    validate_spec(spec)
    out_dir = _inside(out_dir, ROOT/'out', ROOT/'data'/'mock_synth')
    signals = selected_signals(original_events, signal_refs)
    if split not in (None, 'dev', 'holdout'):
        raise ValueError('invalid_split')
    limitations = []
    for case in spec['cases']:
        if split and case['split'] != split:
            continue
        folder = safe_path(out_dir/case['split']/case['id'], out_dir)
        created = case.get('checklist_created_on')
        template_start = created or case['start_on']
        initial = 'v3'
        for version, signal in sorted(spec['signals'].items(), key=lambda pair: pair[1]['template_on']):
            if signal['template_on'] <= template_start:
                initial = version
        history = [{'from': created, 'version': initial}] if created else []
        payload = dict(case_id=case['id'], name=case['name'], department=case.get('department'),
            confirmed_on=case['confirmed_on'], start_on=case['start_on'],
            career=case['career'], laptop=case['laptop'], first_office_day=case['start_on'],
            leader='합성리더', buddy=None, template_version=initial, template_history=history, aliases=[])
        write_json(folder/'cases.json', [payload])
        events = list(signals)
        if created:
            events.append(dict(ts=created+'T09:00:00+09:00', channel='notion', kind='page_created',
                actor=case['name'], title='합성 체크리스트 생성', ref=f"synth:{case['id']}:created",
                source='synthetic E15-02'))
        for item, day in case.get('retro_reflected', {}).items():
            events.append(dict(ts=day+'T09:00:00+09:00', channel='notion', kind='page_edited',
                actor=case['name'], title='합성 체크리스트 항목 추가', text=item,
                ref=f"synth:{case['id']}:{item}:reflected", source='synthetic E15-02'))
        events.sort(key=_event_order)
        for name, rows in [('events.jsonl', events), ('distractors.jsonl', []), ('checklist.jsonl', [])]:
            path = safe_path(folder/name, out_dir)
            path.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows),
                            encoding='utf-8', newline='\n')
        unsupported = [field for field in LIMIT_FIELDS if field in case]
        if not created:
            unsupported.append('checklist_absent')
        limitations.append(dict(case_id=case['id'], split=case['split'], unsupported=unsupported,
            initial_version_basis='creation_date' if created else 'planned_start_placeholder',
            notes=['first_office_day uses start_on; not an independently specified schedule',
                   'template history contains only creation; item-level reflection is a page_edited event',
                   'MockCollector does not represent employment lifecycle or checklist absence']))
    result = dict(case_count=len(limitations), cases=limitations, split=split,
                  attached_signal_refs=[event['ref'] for event in signals],
                  signals='explicit original refs only; no synthetic change signals',
                  drafts='not evaluated by generator; inspect replay run.json limits')
    write_json(out_dir/'generation_report.json', result)
    return result


@input_errors
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--original-events', type=Path)
    parser.add_argument('--signal-refs', nargs='+', default=[])
    parser.add_argument('--split', choices=('dev', 'holdout'))
    args = parser.parse_args(argv)
    validate_output(args.out_dir)
    result = build_synth_cases(read_spec(args.spec), args.out_dir, original_events=args.original_events,
                               signal_refs=args.signal_refs, split=args.split)
    print('synthetic_cases='+str(result['case_count']))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError):
        print('e1502: input or path error; no source content logged', file=sys.stderr)
        raise SystemExit(1) from None
