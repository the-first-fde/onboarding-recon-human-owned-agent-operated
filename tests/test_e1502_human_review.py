"""PR #52 사람 리뷰 회귀. 합성 fixture만 사용한다."""
from datetime import date, datetime, timedelta
import json
from types import SimpleNamespace as N

import pytest

from test_e1502_expanded import checkout_tmp_path, spec, proposal, frozen_test_runs, output_hashes
from scripts.build_expanded_truth import build_expanded_truth
from scripts.build_corpus_manifest import write_json
from eval import expanded_score as es, location_retrieval_eval as le

DAY = date(2026, 11, 23)


@pytest.mark.parametrize('expected', ['not_target', 'unsure', 'target'])
def test_duplicate_retro_is_order_independent(tmp_path, monkeypatch, expected):
    source = spec(); source['cases'][0]['labels'][0].update(expected=expected, due='2026-11-25')
    truth = build_expanded_truth(source, {})
    a = proposal(due='2026-11-25'); a.proposal_id = 'confirmed'
    b = proposal(judgement='확인 필요', status='확인 필요', due='2026-11-26'); b.proposal_id = 'unsure'
    reports = []
    for rows in ([a, b], [b, a]):
        monkeypatch.setattr(es, '_load_run', lambda *args: N(proposals=rows))
        reports.append(es.score_expanded({'T01': tmp_path/'run'}, truth, 'dev', DAY)['groups'][0])
    assert reports[0] == reports[1]
    metrics, counts = reports[0]['metrics'], reports[0]['counts']
    assert counts['duplicate_proposals'] == 1
    assert metrics['VM-04d']['count'] == (0 if expected == 'target' else 1)
    assert metrics['VM-04a']['numerator'] == (1 if expected == 'target' else 0)
    assert metrics['VM-04b']['numerator'] == (1 if expected == 'target' else 0)
    assert metrics['VM-04c'] == dict(numerator=1 if expected == 'target' else 0, denominator=2)


def write_run(folder, *, summary=True, limits=(), partial=False, cases=('T01',)):
    instant = datetime.fromisoformat('2026-11-23T18:00:00+09:00')
    from recon.output import FreshnessFile, RunSummary, Manifest, ManifestCase
    start, end = date(2026, 8, 10), DAY
    payload = FreshnessFile(schema_version='1.0', as_of=instant, runner='pipeline',
        rules_version='synthetic', knowledge_version='synthetic', signals=[], proposals=[],
        summary=FreshnessFile.summarize([], []))
    write_json(folder/'2026-11-23'/'freshness.json', payload.model_dump(mode='json'))
    manifest = Manifest(schema_version='1.0', generated_at=instant, from_=start, to=end,
        at='18:00', cases=[ManifestCase(case_id=c, name='합성') for c in cases],
        dates=[start+timedelta(days=n) for n in range((end-start).days+1)],
        runner='pipeline', mapper='cached', rules_version='synthetic')
    write_json(folder/'manifest.json', manifest.model_dump(mode='json', by_alias=True))
    if summary:
        run = RunSummary(schema_version='1.0', generated_at=instant, from_=start, to=end,
            at='18:00', runner='pipeline', full_range=not partial, mapper_mode='cached',
            drafter_mode='cached', api_calls=0, blocked_events=0, cache_hits=0, cache_writes=0,
            freshness_failed=[], limits=list(limits))
        write_json(folder/'run.json', run.model_dump(mode='json', by_alias=True))


@pytest.mark.parametrize('options', [dict(summary=False), dict(partial=True),
                                   dict(limits=['draft_cache_miss']), dict(cases=())])
def test_functional_score_is_not_official_when_conditions_fail(tmp_path, options):
    folder = tmp_path/'run'; write_run(folder, **options)
    report = es.score_expanded({'T01': folder}, build_expanded_truth(spec(), {}), 'dev', DAY)
    assert report['status'] == 'SCORED'
    assert report['official_eligible'] is False
    assert report['official_ineligibility_reasons']
    assert report['groups'][0]['metrics']['VM-04a'] == dict(numerator=0, denominator=1)


def test_complete_run_is_official(tmp_path):
    folder = tmp_path/'run'; write_run(folder)
    report = es.score_expanded({'T01': folder}, build_expanded_truth(spec(), {}), 'dev', DAY)
    assert report['official_eligible'] is True and report['official_ineligibility_reasons'] == []


def day0_run(folder):
    from recon.output import read_freshness
    write_run(folder)
    payload = read_freshness(folder/'2026-11-23'/'freshness.json').model_copy(
        update={'as_of': datetime.fromisoformat('2026-11-18T18:00:00+09:00')})
    write_json(folder/'2026-11-18'/'freshness.json', payload.model_dump(mode='json'))
    return payload


def test_full_run_day0_snapshot_is_official_and_records_both_dates(tmp_path):
    folder = tmp_path/'run'; payload = day0_run(folder)
    row = es.score_expanded({'T01': folder}, build_expanded_truth(spec(), {}), 'dev', date(2026, 11, 18))
    assert row['official_eligible'] is True and row['official_ineligibility_reasons'] == []
    assert row['scored_day'] == '2026-11-18' and row['run_last_day'] == '2026-11-23'
    assert row['run_metadata']['T01']['run_last_day'] == '2026-11-23'
    from eval.freshness_score import run_conditions
    assert any('마지막 날' in r for r in run_conditions(folder, date(2026, 11, 18), payload))


@pytest.mark.parametrize('missing', ['2026-08-10', '2026-09-15', '2026-11-18'])
def test_day0_snapshot_missing_required_date_is_ineligible(tmp_path, missing):
    folder = tmp_path/'run'; day0_run(folder)
    target = folder/'manifest.json'; data = json.loads(target.read_text(encoding='utf-8'))
    data['dates'].remove(missing); write_json(target, data)
    row = es.score_expanded({'T01': folder}, build_expanded_truth(spec(), {}), 'dev', date(2026, 11, 18))
    assert row['status'] == 'SCORED' and not row['official_eligible']
    assert 'T01:incomplete_manifest_dates' in row['official_ineligibility_reasons']
    assert not any('not_last_replay_day' in r for r in row['official_ineligibility_reasons'])


def test_future_date_gap_does_not_invalidate_day0_snapshot(tmp_path):
    folder = tmp_path/'run'; day0_run(folder)
    target = folder/'manifest.json'; data = json.loads(target.read_text(encoding='utf-8'))
    data['dates'].remove('2026-11-22'); write_json(target, data)
    truth = build_expanded_truth(spec(), {})
    early = es.score_expanded({'T01': folder}, truth, 'dev', date(2026, 11, 18))
    final = es.score_expanded({'T01': folder}, truth, 'dev', DAY)
    assert early['official_eligible'] is True
    assert final['official_eligible'] is False
    assert final['scored_day'] == final['run_last_day'] == '2026-11-23'


def test_missing_summary_in_one_case_does_not_abort_other_functional_scores(tmp_path):
    source = spec(); source['cases'][1]['split'] = 'dev'
    first, second = tmp_path/'T01', tmp_path/'T02'
    write_run(first)
    write_run(second, summary=False, cases=('T02',))
    row = es.score_expanded({'T01': first, 'T02': second}, build_expanded_truth(source, {}), 'dev', DAY)
    assert row['status'] == 'SCORED' and not row['official_eligible']
    assert 'T02:run_summary_missing' in row['official_ineligibility_reasons']


def test_duplicate_missing_due_and_multiple_bad_confirmations(tmp_path, monkeypatch):
    source = spec(); source['cases'][0]['labels'][0].update(expected='target', due='2026-11-25')
    a, b = proposal(due=None), proposal(due='2026-11-25')
    for rows in ([a, b], [b, a]):
        monkeypatch.setattr(es, '_load_run', lambda *args: N(proposals=rows))
        row = es.score_expanded({'T01': tmp_path/'run'}, build_expanded_truth(source, {}), 'dev', DAY)['groups'][0]
        assert row['metrics']['VM-04c'] == dict(numerator=1, denominator=1)
        assert row['counts']['due_missing'] == 1
    source['cases'][0]['labels'][0]['expected'] = 'not_target'
    row = es.score_expanded({'T01': tmp_path/'run'}, build_expanded_truth(source, {}), 'dev', DAY)['groups'][0]
    assert row['metrics']['VM-04d']['count'] == row['counts']['retro_false_confirmed'] == 1


def test_original_duplicate_null_items_are_all_paired(tmp_path, monkeypatch):
    from test_e1502_review import original
    source = original()
    source['targets'] = [dict(doc_id='other', basis_date='2026-11-18', reflection='확인 필요')]
    a = proposal(); b = proposal(judgement='확인 필요', status='확인 필요')
    a.retro[0].item_id = b.retro[0].item_id = None
    for rows in ([a, b], [b, a]):
        monkeypatch.setattr(es, '_load_run', lambda *args: N(proposals=rows))
        row = es.score_expanded({'original': tmp_path/'run'},
                               build_expanded_truth(spec(), source), 'original', DAY)['groups'][0]
        assert row['metrics']['VM-04a']['numerator'] == row['metrics']['VM-04b']['numerator'] == 1
        assert row['metrics']['VM-04c'] == dict(numerator=2, denominator=2)
        assert row['counts']['duplicate_proposals'] == 1


@pytest.mark.parametrize('change', ['manifest_missing', 'incomplete_dates', 'partial_range', 'invalid_summary'])
def test_more_official_condition_failures_keep_functional_scores(tmp_path, change):
    folder = tmp_path/'run'; write_run(folder)
    manifest = folder/'manifest.json'
    data = json.loads(manifest.read_text(encoding='utf-8'))
    if change == 'manifest_missing':
        manifest.unlink()
    elif change == 'incomplete_dates':
        data['dates'].pop(0); write_json(manifest, data)
    elif change == 'partial_range':
        data['from'] = '2026-11-01'; write_json(manifest, data)
    else:
        (folder/'run.json').write_text('{}', encoding='utf-8', newline='\n')
    row = es.score_expanded({'T01': folder}, build_expanded_truth(spec(), {}), 'dev', DAY)
    assert row['status'] == 'SCORED' and row['official_eligible'] is False
    assert row['official_ineligibility_reasons']


def test_retrievable_truth_denominator_is_separate():
    corpus = {'documents': [dict(doc_id='doc', version='1', kind='template', source_path='fake.md',
        body='| ON-30 | 합성 보안 |', item_ids=['ON-30'], effective_from='2026-01-01', observed_at='2026-01-01')]}
    truth = {'queries': [dict(signal='sig', signal_on='2026-11-18', text='합성 보안', locations=[
        dict(doc_id='doc', anchor='ON-30'), dict(doc_id='doc', anchor='missing'),
        dict(doc_id='absent', anchor='document')])]}
    row = le.evaluate_location_retrieval(corpus, truth, DAY)['queries'][0]
    assert row['retrievable_truth_count'] == 1 and row['unavailable_truth_count'] == 2
    assert row['recall']['5'] == dict(numerator=1, denominator=3)
    assert row['retrievable_recall']['5'] == dict(numerator=1, denominator=1)


def holdout_files(tmp_path):
    truth = tmp_path/'holdout_truth.json'
    write_json(truth, build_expanded_truth(spec(), {}, split='holdout'))
    inputs = tmp_path/'holdout'; (inputs/'T02').mkdir(parents=True)
    (inputs/'T02'/'events.jsonl').write_text('{}\n', encoding='utf-8', newline='\n')
    (inputs/'events.jsonl').write_text('{}\n', encoding='utf-8', newline='\n')
    return truth, inputs


@pytest.mark.parametrize('changed', ['truth', 'inputs'])
def test_frozen_holdout_changes_are_rejected_and_audited(tmp_path, monkeypatch, changed):
    truth, inputs = holdout_files(tmp_path)
    runs = frozen_test_runs(es.freeze_holdout(truth, inputs), tmp_path)
    audit = tmp_path/'audit.jsonl'; monkeypatch.setattr(es, 'HOLDOUT_AUDIT_PATH', audit)
    target = truth if changed == 'truth' else inputs/'events.jsonl'
    target.write_text('{"changed": true}\n', encoding='utf-8', newline='\n')
    with pytest.raises(ValueError, match='holdout_manifest_mismatch'):
        es.score_expanded(runs, truth, 'holdout', DAY, allow_holdout=True, audit_path=audit)
    rows = [json.loads(s) for s in audit.read_text(encoding='utf-8').splitlines()]
    assert rows[-1]['action'] == 'manifest_rejected'
    assert not any(r['action'] == 'truth_access' for r in rows)


def test_freeze_is_idempotent_and_does_not_rebaseline(tmp_path):
    truth, inputs = holdout_files(tmp_path)
    first = es.freeze_holdout(truth, inputs)
    assert es.freeze_holdout(truth, inputs) == first
    (inputs/'extra.json').write_text('{}', encoding='utf-8', newline='\n')
    with pytest.raises(ValueError, match='holdout_manifest_already_frozen'):
        es.freeze_holdout(truth, inputs)


def test_freeze_cli_hashes_only_and_no_label_output(tmp_path, monkeypatch, capsys):
    truth, inputs = holdout_files(tmp_path)
    monkeypatch.setattr(es, 'score_expanded', lambda *a, **kw: pytest.fail('freeze tried scoring'))
    monkeypatch.setattr(es, '_load_truth', lambda *a, **kw: pytest.fail('freeze parsed labels'))
    assert es.main(['--freeze-holdout', '--truth', str(truth), '--holdout-input', str(inputs)]) is None
    assert capsys.readouterr().out == 'holdout manifest frozen; no scoring performed\n'


def test_manifest_cannot_probe_unapproved_data_tree(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.setattr(Path, 'iterdir', lambda *a: pytest.fail('unapproved input tree was listed'))
    with pytest.raises(ValueError, match='invalid_manifest_input'):
        es._listed_holdout_input('data/raw/holdout')


@pytest.mark.parametrize('change', ['add', 'delete', 'missing_manifest'])
def test_frozen_input_inventory_changes_rejected(tmp_path, monkeypatch, change):
    truth, inputs = holdout_files(tmp_path); runs = frozen_test_runs(es.freeze_holdout(truth, inputs), tmp_path)
    audit = tmp_path/'audit.jsonl'; monkeypatch.setattr(es, 'HOLDOUT_AUDIT_PATH', audit)
    if change == 'add':
        (inputs/'new.json').write_text('{}', encoding='utf-8', newline='\n')
    elif change == 'delete':
        (inputs/'events.jsonl').unlink()
    else:
        es._manifest_path().unlink()
    with pytest.raises(ValueError, match='holdout_manifest_mismatch'):
        es.score_expanded(runs, truth, 'holdout', DAY, allow_holdout=True, audit_path=audit)
    assert json.loads(audit.read_text(encoding='utf-8').splitlines()[-1])['action'] == 'manifest_rejected'


@pytest.mark.parametrize('target', ['truth', 'audit', 'manifest'])
def test_score_output_cannot_overwrite_protected_files(tmp_path, monkeypatch, target):
    truth, inputs = holdout_files(tmp_path)
    es.freeze_holdout(truth, inputs)
    audit = tmp_path/'audit.jsonl'; monkeypatch.setattr(es, 'HOLDOUT_AUDIT_PATH', audit)
    write_json(tmp_path/'runs.json', {})
    targets = dict(truth=truth, audit=audit, manifest=es.ROOT/'data'/'ground_truth'/'e1502'/'holdout_manifest.json')
    before = truth.read_bytes()
    with pytest.raises(ValueError, match='protected_output_path'):
        es.main(['--truth', str(truth), '--runs', str(tmp_path/'runs.json'), '--split', 'holdout',
                 '--allow-holdout', '--audit', str(audit), '--day', str(DAY), '--out', str(targets[target])])
    assert truth.read_bytes() == before and not audit.exists()


@pytest.mark.parametrize('change', ['missing', 'hash', 'case', 'split', 'path'])
def test_holdout_replay_inputs_rejected_before_label_access(tmp_path, monkeypatch, change):
    truth, inputs = holdout_files(tmp_path)
    case = inputs/'T02'; case.mkdir(exist_ok=True)
    (case/'events.jsonl').write_text('{}\n', encoding='utf-8', newline='\n')
    manifest = es.freeze_holdout(truth, inputs)
    folder = tmp_path/'run'; write_run(folder, cases=('T02',))
    files = [r for r in manifest['input_files'] if r['path'].startswith('T02/')]
    sidecar = dict(schema_version='1.0', split='holdout', case_id='T02',
                   input_root=manifest['inputs_path'], files=files)
    if change == 'hash':
        sidecar['files'] = [dict(path=files[0]['path'], sha256='0'*64)]
    elif change == 'case': sidecar['case_id'] = 'T01'
    elif change == 'split': sidecar['split'] = 'dev'
    elif change == 'path': sidecar['input_root'] = 'out/other/holdout'
    if change != 'missing': write_json(folder/'replay_inputs.json', sidecar)
    audit = tmp_path/'audit.jsonl'; monkeypatch.setattr(es, 'HOLDOUT_AUDIT_PATH', audit)
    monkeypatch.setattr(es, '_load_truth', lambda *a: pytest.fail('labels accessed'))
    original_hash = es.file_sha256
    monkeypatch.setattr(es, 'file_sha256', lambda path: pytest.fail('truth bytes accessed') if path == truth else original_hash(path))
    with pytest.raises(ValueError, match='holdout_replay_inputs_mismatch'):
        es.score_expanded({'T02': folder}, truth, 'holdout', DAY, allow_holdout=True, audit_path=audit)
    records = [json.loads(s) for s in audit.read_text(encoding='utf-8').splitlines()]
    assert records[-1]['action'] == 'replay_inputs_rejected'
    assert not any(r['action'] == 'truth_access' for r in records)


def test_matching_holdout_sidecar_and_dev_metadata(tmp_path, monkeypatch):
    truth, inputs = holdout_files(tmp_path)
    case = inputs/'T02'; case.mkdir(exist_ok=True)
    (case/'events.jsonl').write_text('{}\n', encoding='utf-8', newline='\n')
    manifest = es.freeze_holdout(truth, inputs)
    folder = tmp_path/'run'; write_run(folder, cases=('T02',))
    sidecar = dict(schema_version='1.0', split='holdout', case_id='T02',
        input_root=manifest['inputs_path'], files=[r for r in manifest['input_files'] if r['path'].startswith('T02/')])
    sidecar['output_files'] = output_hashes(folder)
    write_json(folder/'replay_inputs.json', sidecar)
    audit = tmp_path/'audit.jsonl'; monkeypatch.setattr(es, 'HOLDOUT_AUDIT_PATH', audit)
    result = es.score_expanded({'T02': folder}, truth, 'holdout', DAY, allow_holdout=True, audit_path=audit)
    assert result['official_eligible'] is True
    assert result['run_metadata']['T02']['replay_inputs'] == sidecar
    sidecar['split'] = 'dev'; sidecar['case_id'] = 'T01'
    write_run(folder)
    write_json(folder/'replay_inputs.json', sidecar)
    dev = es.score_expanded({'T01': folder}, build_expanded_truth(spec(), {}), 'dev', DAY)
    assert dev['run_metadata']['T01']['replay_inputs'] == sidecar
    assert dev['official_eligible'] is True


@pytest.mark.parametrize('split', ['dev', 'original'])
@pytest.mark.parametrize('kind', ['truth', 'inputs', 'manifest', 'audit'])
@pytest.mark.parametrize('relation', ['same', 'parent', 'child'])
def test_all_splits_protect_frozen_paths_before_score_io(tmp_path, monkeypatch, split, kind, relation):
    truth, inputs = holdout_files(tmp_path); es.freeze_holdout(truth, inputs)
    audit = tmp_path/'fixed.jsonl'; monkeypatch.setattr(es, 'HOLDOUT_AUDIT_PATH', audit)
    protected = dict(truth=truth, inputs=inputs, manifest=es._manifest_path(), audit=audit)[kind]
    output = protected if relation == 'same' else protected.parent if relation == 'parent' else protected/'nested'
    monkeypatch.setattr(es, 'score_expanded', lambda *a, **kw: pytest.fail('score IO'))
    with pytest.raises(ValueError, match='protected_output_path'):
        es.main(['--truth', str(tmp_path/'other_truth.json'), '--runs', str(tmp_path/'absent.json'),
                 '--audit', str(tmp_path/'other_audit.jsonl'), '--split', split,
                 '--day', str(DAY), '--out', str(output)])
    assert not audit.exists()


def test_as_of_retrievable_excludes_future_and_expired_anchors():
    corpus = {'documents': [dict(doc_id='doc', version=version, kind='template', source_path='fake.md',
        body=body, item_ids=['ON-15', 'ON-30'], effective_from=start, effective_to=end)
        for version, body, start, end in [
            ('old', '| ON-15 | 합성 보안 |', '2026-01-01', '2026-11-19'),
            ('new', '| ON-30 | 합성 보안 |', '2026-11-19', None)]]}
    truth = {'queries': [dict(signal='sig', signal_on='2026-11-18', text='합성 보안', locations=[
        dict(doc_id='doc', anchor='ON-15'), dict(doc_id='doc', anchor='ON-30')])]}
    for day in (date(2026,11,18), date(2026,11,19)):
        row = le.evaluate_location_retrieval(corpus, truth, day)['queries'][0]
        assert row['retrievable_truth_count'] == 2
        assert row['as_of_retrievable_truth_count'] == row['as_of_unavailable_truth_count'] == 1
        assert row['recall']['5'] == dict(numerator=1, denominator=2)
        assert row['as_of_retrievable_recall']['5'] == dict(numerator=1, denominator=1)


@pytest.mark.parametrize('selection', [[], ['H01'], ['H01', 'H02', 'extra']])
def test_holdout_requires_exact_frozen_case_inventory_before_truth(tmp_path, monkeypatch, selection):
    truth = tmp_path/'truth.json'; write_json(truth, {})
    inputs = tmp_path/'holdout'
    for case in ('H01', 'H02'):
        (inputs/case).mkdir(parents=True)
        (inputs/case/'events.jsonl').write_text('{}\n', encoding='utf-8', newline='\n')
    es.freeze_holdout(truth, inputs)
    audit = tmp_path/'audit.jsonl'; monkeypatch.setattr(es, 'HOLDOUT_AUDIT_PATH', audit)
    monkeypatch.setattr(es, '_replay_inputs', lambda *a: pytest.fail('sidecar accessed before inventory validation'))
    monkeypatch.setattr(es, 'file_sha256', lambda *a: pytest.fail('truth/input bytes accessed'))
    with pytest.raises(ValueError, match='holdout_run_inventory_mismatch'):
        es.score_expanded({case: tmp_path/case for case in selection}, truth, 'holdout', DAY,
                          allow_holdout=True, audit_path=audit)
    rows = [json.loads(s) for s in audit.read_text(encoding='utf-8').splitlines()]
    assert rows[-1]['action'] == 'replay_inputs_rejected'
    assert rows[-1]['reason'] == 'holdout_run_inventory_mismatch'
    assert not any(r['action'] == 'truth_access' for r in rows)


@pytest.mark.parametrize('change', ['modify', 'delete', 'extra', 'extra_nested_sidecar', 'missing_hashes'])
def test_holdout_output_hashes_rejected_before_truth(tmp_path, monkeypatch, change):
    from scripts.build_corpus_manifest import file_sha256
    truth = tmp_path/'truth.json'; write_json(truth, {})
    inputs = tmp_path/'holdout'
    (inputs/'T02').mkdir(parents=True)
    (inputs/'T02'/'events.jsonl').write_text('{}\n', encoding='utf-8', newline='\n')
    manifest = es.freeze_holdout(truth, inputs)
    folder = tmp_path/'run'; write_run(folder, cases=('T02',))
    files = [{'path': p.relative_to(folder).as_posix(), 'sha256': file_sha256(p)} for p in sorted(folder.rglob('*')) if p.is_file()]
    sidecar = {'schema_version': '1.0', 'split': 'holdout', 'case_id': 'T02', 'input_root': manifest['inputs_path'], 'files': manifest['input_files'], 'output_files': files}
    if change == 'modify': (folder/'2026-11-23'/'freshness.json').write_text('{}', encoding='utf-8', newline='\n')
    elif change == 'delete': (folder/'manifest.json').unlink()
    elif change == 'extra': (folder/'extra.json').write_text('{}', encoding='utf-8', newline='\n')
    elif change == 'extra_nested_sidecar': write_json(folder/'nested'/'replay_inputs.json', {})
    else: sidecar.pop('output_files')
    write_json(folder/'replay_inputs.json', sidecar)
    audit = tmp_path/'audit.jsonl'; monkeypatch.setattr(es, 'HOLDOUT_AUDIT_PATH', audit)
    original_hash = es.file_sha256
    monkeypatch.setattr(es, 'file_sha256', lambda path: pytest.fail('truth accessed') if path == truth else original_hash(path))
    monkeypatch.setattr(es, '_load_truth', lambda *a: pytest.fail('labels parsed'))
    with pytest.raises(ValueError, match='holdout_replay_outputs_mismatch'):
        es.score_expanded({'T02': folder}, truth, 'holdout', DAY, allow_holdout=True, audit_path=audit)
    assert json.loads(audit.read_text(encoding='utf-8').splitlines()[-1])['reason'] == 'holdout_replay_outputs_mismatch'


def test_score_cli_main_has_no_constant_status_return():
    import ast
    from pathlib import Path
    tree = ast.parse(Path(es.__file__).read_text(encoding='utf-8'))
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    assert all(node.value is None for node in ast.walk(main) if isinstance(node, ast.Return))
