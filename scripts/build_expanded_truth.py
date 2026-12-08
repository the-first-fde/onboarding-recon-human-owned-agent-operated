"""E15-02 원본 위치·합성 정답. 승인 명세와 원본 파서만 사용한다."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import re
import sys

from scripts.build_corpus_manifest import (read_spec, safe_path, write_json, validate_output,
                                          input_errors, require_mapping)
import json
from scripts.build_freshness_truth import parse, RULE_PAGE, PAGE_TEMPLATE

ROOT = Path(__file__).resolve().parents[1]


def _inside(path: Path, *roots: Path) -> Path:
    resolved = path.resolve()
    if not any(resolved.is_relative_to(root.resolve()) for root in roots):
        raise ValueError('path_outside_checkout')
    root = next(root for root in roots if resolved.is_relative_to(root.resolve()))
    safe_path(path, root)
    return resolved


@input_errors
def build_location_truth(changelog: Path, supplement: Path) -> dict:
    changelog = _inside(changelog, ROOT/'data', ROOT/'out')
    supplement = _inside(supplement, ROOT/'data', ROOT/'out')
    text = changelog.read_text(encoding='utf-8')
    extra = supplement.read_text(encoding='utf-8')
    heading = re.search(r'^(#{2,4})\s+2[-.]2\b[^\n]*', extra, re.MULTILINE)
    if heading is None:
        raise ValueError('supplement_section_2_2_missing')
    following = extra[heading.end():]
    section = re.split(r'^#{1,'+str(len(heading[1]))+r'}\s', following,
                       maxsplit=1, flags=re.MULTILINE)[0]
    if '온보딩 페이지' not in section or '양식' not in section:
        raise ValueError('supplement_page_template_basis_missing')
    original = parse(text)
    for c in original['changes']:
        c['evidence_location'] = {'file': changelog.as_posix(), 'section': '2',
            'anchor': f"{c['version']}:{c['item_id']}:{c['op']}",
            'line': next(n for n, line in enumerate(text.splitlines(), 1)
                         if line.startswith('|') and c['version'] in line and c['item_id'] in line)}
    for target in original['targets']:
        target['evidence_location'] = {'file': changelog.as_posix(), 'section': '4', 'anchor': 'remaining'}
    v32 = next(c for c in original['changes'] if c['version'] == 'v3.2' and c['in_scope'])
    original['targets'].append(dict(version='v3.2', basis_date=v32['basis_date'],
        doc_id=PAGE_TEMPLATE, reflection='확인 필요', source='supplement 13 section 2-2',
        evidence_location={'file': supplement.as_posix(), 'section': '2-2', 'anchor': 'page-template',
                           'line': extra[:heading.start()].count('\n')+1}))
    queries = []
    for signal in sorted({c['version'] for c in original['changes'] if c['in_scope']}):
        changes = [c for c in original['changes'] if c['in_scope'] and c['version'] == signal]
        locations = [dict(doc_id=c['doc_id'], anchor=c['item_id'], op=c['op'],
                          evidence_location=c['evidence_location']) for c in changes]
        locations += [dict(doc_id=t['doc_id'], anchor='document',
                           evidence_location=t['evidence_location'])
                      for t in original['targets'] if t['version'] == signal]
        queries.append(dict(signal=signal, signal_on=changes[0]['basis_date'],
                            source_doc_id={'v3.1': 'ga-procedure', 'v3.2': 'ai-security-guide'}[signal],
                            locations=locations))
    return dict(source='original', split='original', queries=queries, original=original)


@input_errors
def validate_spec(spec: dict) -> None:
    require_mapping(spec)
    ids = set()
    for case in spec['cases']:
        ident = case['id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', ident) or ident in ids:
            raise ValueError('invalid_or_duplicate_case_id')
        ids.add(ident)
        if case['split'] not in {'dev', 'holdout'}:
            raise ValueError('invalid_split')
        for label in case['labels']:
            if label['expected'] not in {'target', 'not_target', 'unsure'}:
                raise ValueError('invalid_label')
            if label['signal'] not in spec['signals'] or not label.get('basis'):
                raise ValueError('missing_label_basis')
            if any(b not in spec['rules'] for b in label['basis']):
                raise ValueError('unknown_rule_basis')
            if label['expected'] == 'unsure' and not label.get('reason'):
                raise ValueError('missing_unsure_reason')


def _original_identities(original, cases):
    result = deepcopy(require_mapping(original))
    for row in result.get('retro', []):
        if row.get('case_id'):
            continue
        matches = [c['case_id'] for c in cases if c.get('name') == row.get('name')]
        if len(matches) != 1:
            raise ValueError('original_case_id_required')
        row['case_id'] = matches[0]
    return result


@input_errors
def build_expanded_truth(spec: dict, original: dict, *, split='dev', original_cases=()) -> dict:
    validate_spec(spec)
    if split not in ('dev', 'holdout'):
        raise ValueError('invalid_split')
    original = _original_identities(original, original_cases)
    return dict(original=original, truth_scope=split,
        synthetic={split: [deepcopy(c) for c in spec['cases'] if c['split'] == split]},
        signals=deepcopy(spec['signals']), as_of=deepcopy(spec['as_of']), rules=deepcopy(spec['rules']),
        location_pairing=deepcopy(original.get('changes', [])))


@input_errors
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('spec', 'changelog', 'supplement', 'out-dir'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--original-cases', type=Path)
    args = parser.parse_args(argv)
    validate_output(args.out_dir)
    spec = read_spec(args.spec)
    locations = build_location_truth(args.changelog, args.supplement)
    cases = ()
    if args.original_cases:
        original_cases = _inside(args.original_cases, ROOT/'data', ROOT/'out')
        cases = json.loads(original_cases.read_text(encoding='utf-8'))
    locations['original'] = _original_identities(locations['original'], cases)
    write_json(args.out_dir/'location_truth.json', locations)
    expanded = build_expanded_truth(spec, locations['original'], original_cases=cases)
    write_json(args.out_dir/'expanded_truth.json', expanded)
    for split in ('dev', 'holdout'):
        scoped = build_expanded_truth(spec, locations['original'], split=split, original_cases=cases)
        write_json(args.out_dir/(split+'_truth.json'), {**scoped, 'original': None})
    print('location_truth='+str(sum(len(q['locations']) for q in locations['queries']))+
          '; synthetic_cases='+str(len(spec['cases'])))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError):
        print('e1502: input or path error; no source content logged', file=sys.stderr)
        raise SystemExit(1) from None
