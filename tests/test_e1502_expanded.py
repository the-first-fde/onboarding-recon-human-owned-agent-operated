"""E15-02: 공개 가능한 합성 픽스처만으로 생성·채점 경계를 검증한다."""
import ast
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from scripts.build_corpus_manifest import build_corpus_manifest, safe_path, write_json
from scripts.build_expanded_truth import build_expanded_truth, build_location_truth
from scripts.build_synth_cases import build_synth_cases
from eval.expanded_score import score_expanded
from eval.location_retrieval_eval import evaluate_location_retrieval


@pytest.fixture(name='tmp_path', autouse=True)
def checkout_tmp_path(tmp_path_factory, monkeypatch):
    """기존 IO 테스트도 합성 checkout/out 경계 안에서 실행한다."""
    from eval import expanded_score, location_retrieval_eval
    from scripts import build_corpus_manifest, build_expanded_truth, build_synth_cases, run_synth_replay
    root = tmp_path_factory.mktemp('e1502-checkout')
    output = root/'out'
    output.mkdir()
    for module in (expanded_score, location_retrieval_eval, build_corpus_manifest,
                   build_expanded_truth, build_synth_cases, run_synth_replay):
        monkeypatch.setattr(module, 'ROOT', root)
    return output


def freeze_test_holdout(path):
    from eval import expanded_score as es
    folder = path.parent/'holdout'
    (folder/'T02').mkdir(parents=True, exist_ok=True)
    (folder/'T02'/'events.jsonl').write_text('{}\n', encoding='utf-8', newline='\n')
    (folder/'events.jsonl').write_text('{}\n', encoding='utf-8', newline='\n')
    return frozen_test_runs(es.freeze_holdout(path, folder), path.parent)


def output_hashes(folder):
    from scripts.build_corpus_manifest import file_sha256, walk_files
    return [{'path': p.relative_to(folder).as_posix(), 'sha256': file_sha256(p)}
            for p in sorted(walk_files(folder)) if p.name != 'replay_inputs.json']


def frozen_test_runs(manifest, root):
    """정답 접근 감사 테스트를 위한 완전한 합성 실행 증명만 만든다."""
    cases = {Path(row['path']).parts[0] for row in manifest['input_files'] if len(Path(row['path']).parts)>1}
    runs = {}
    for case in cases:
        folder = root/'fake_runs'/case
        write_json(folder/'run.json', {})
        write_json(folder/'replay_inputs.json', {'schema_version': '1.0', 'split': 'holdout', 'case_id': case, 'input_root': manifest['inputs_path'], 'files': [r for r in manifest['input_files'] if Path(r['path']).parts[0] == case], 'output_files': output_hashes(folder)})
        runs[case] = folder
    return runs


def spec():
    return {'signals': {'v3.2': {'signal_on': '2026-11-18', 'template_on': '2026-11-19',
                               'items': ['ON-30'], 'retro_due': '2026-11-25'}},
            'as_of': {'final': '2026-11-23'}, 'rules': {'R': '합성 근거'},
            'cases': [dict(id=ident, name='가상인'+ident, split=split,
                confirmed_on='2026-08-01', start_on='2026-09-01', career=False,
                laptop=True, checklist_created_on='2026-08-02', department='가상팀',
                labels=[dict(signal='v3.2', item_id='ON-30', expected=expected,
                             due='unsure', reason='합성 기준 충돌', basis=['R'])])
                for ident, split, expected in [('T01', 'dev', 'target'),
                                                ('T02', 'holdout', 'unsure')]]}


def test_manifest_inventory_duplicates_and_unknown_observation(tmp_path):
    raw, kb = tmp_path/'raw', tmp_path/'knowledge'
    raw.mkdir(); kb.mkdir()
    (raw/'a.md').write_text('합성 본문', encoding='utf-8', newline='\n')
    (raw/'a (1).md').write_text('합성 본문', encoding='utf-8', newline='\n')
    (raw/'table.csv').write_text('id\n가짜\n', encoding='utf-8', newline='\n')
    result = build_corpus_manifest(raw, kb)
    assert len(result['documents']) == 3
    assert sum(d['duplicate_of'] is not None for d in result['documents']) == 1
    assert all(d['observed_at'] is None for d in result['documents'])


def test_path_rejects_traversal_and_write_is_lf(tmp_path):
    with pytest.raises(ValueError):
        safe_path(tmp_path/'..'/'escape', tmp_path)
    write_json(tmp_path/'out.json', {'x': '가짜'})
    assert b'\r' not in (tmp_path/'out.json').read_bytes()


def test_builders_preserve_labels_and_keep_answers_out_of_mock(tmp_path):
    s = spec()
    truth = build_expanded_truth(s, {'changes': [], 'retro': [], 'targets': []}, split='holdout')
    assert truth['synthetic']['holdout'][0]['labels'][0]['reason'] == '합성 기준 충돌'
    build_synth_cases(s, tmp_path)
    from recon.collectors import MockCollector
    for case in s['cases']:
        folder = tmp_path/case['split']/case['id']
        collector = MockCollector(folder)
        assert len(collector.cases(datetime(2026, 11, 23, tzinfo=timezone.utc))) == 1
        assert not (folder/'labels.jsonl').exists()
        assert 'expected' not in (folder/'cases.json').read_text(encoding='utf-8')


def test_generators_do_not_depend_on_engine_or_llm():
    for filename in ('build_corpus_manifest.py', 'build_expanded_truth.py', 'build_synth_cases.py'):
        tree = ast.parse((Path(__file__).parents[1]/'scripts'/filename).read_text(encoding='utf-8'))
        imports = [n.module or '' for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        imports += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        assert not any(any(term in name for term in ('pipeline', 'retriever', 'mapper', 'anthropic', 'openai'))
                       for name in imports)


def test_holdout_guard_logs_each_authorized_attempt(tmp_path, monkeypatch):
    from eval import expanded_score as es
    truth = build_expanded_truth(spec(), {'changes': [], 'retro': [], 'targets': []}, split='holdout')
    path = tmp_path/'holdout_truth.json'
    write_json(path, truth)
    runs = freeze_test_holdout(path)
    audit = tmp_path/'access.jsonl'
    monkeypatch.setattr(es, 'HOLDOUT_AUDIT_PATH', audit)
    with pytest.raises(PermissionError):
        score_expanded({}, path, 'holdout', date(2026, 11, 23), audit_path=audit)
    assert not audit.exists()
    for _ in range(2):
        report = score_expanded(runs, path, 'holdout', date(2026, 11, 23),
                                allow_holdout=True, audit_path=audit)
    records = [json.loads(s) for s in audit.read_text(encoding='utf-8').splitlines()]
    assert sum(r['action'] == 'score_attempt' for r in records) == 2
    assert sum(r['action'] == 'truth_access' for r in records) == 2
    assert json.loads(audit.read_text(encoding='utf-8').splitlines()[-1])['access_number'] == 2
    assert report['groups'][0]['split'] == 'holdout'
    assert all(g['source'] != 'original' for g in report['groups'])


def test_missing_run_is_not_silent_zero_performance(tmp_path):
    truth = build_expanded_truth(spec(), {'changes': [], 'retro': [], 'targets': []})
    report = score_expanded({}, truth, 'dev', date(2026, 11, 23))
    group = report['groups'][0]
    assert group['status'] == 'NOT RUN'
    assert group['metrics']['VM-04a']['denominator'] == 1
    assert group['metrics']['VM-04a']['numerator'] is None
    assert 'total' not in report


def test_retrieval_leaks_and_exact_location_matching():
    corpus = {'documents': [dict(doc_id='doc', version='v1', kind='template',
                  observed_at='2026-11-19', effective_from='2026-11-01',
                  duplicate_of=None, source_path='fake.md', body='| ON-30 | 합성 보안 |',
                  item_ids=['ON-30'])]}
    truth = {'queries': [dict(signal='sig', signal_on='2026-11-18', text='합성 보안',
                              locations=[dict(doc_id='doc', anchor='ON-30')]) ]}
    report = evaluate_location_retrieval(corpus, truth, date(2026, 11, 18))
    assert report['queries'][0]['temporal_leaks'] == 1
    assert report['queries'][0]['recall']['1'] == {'numerator': 1, 'denominator': 1}


def proposal(item='ON-30', *, judgement='확정', status='남음', due='2026-11-25', case_id='T01'):
    from types import SimpleNamespace as N
    retro = N(case_id=case_id, name='가상인'+case_id, item_id=item,
              due=date.fromisoformat(due) if due else None, status=status)
    return N(proposal_id='fake-'+item, source=N(effective_from=date(2026, 11, 18)),
             target=N(doc_id='onboarding-checklist', item_id=None), op='add',
             check=N(method='new_item', keywords=['합성 보안']), judgement=judgement,
             reflection=N(new_item_id=item, status='남음'), retro=[retro])


def test_original_candidate_confirmed_due_and_reflection(monkeypatch):
    from types import SimpleNamespace as N
    from eval import expanded_score as es
    p = proposal(judgement='확인 필요')
    original = dict(changes=[dict(version='v3.2', date='2026-11-19', doc_id='onboarding-checklist',
        item_id='ON-30', op='add', basis_date='2026-11-18', in_scope=True, reflection='반영됨',
        after='합성 보안')], targets=[], retro=[dict(version='v3.2', basis_date='2026-11-18',
        case_id='T01', name='가상인T01', item_id='ON-30', due='2026-11-25')])
    monkeypatch.setattr(es, '_load_run', lambda *args: N(proposals=[p]))
    report = es.score_expanded({'original': (es.ROOT/'out'/'fake')}, build_expanded_truth(spec(), original),
                               'original', date(2026, 11, 18))
    m = report['groups'][0]['metrics']
    assert m['VM-02a'] == {'numerator': 1, 'denominator': 1}
    assert m['VM-02b']['numerator'] == 0
    assert m['VM-04a']['numerator'] == 1
    assert m['VM-04b']['numerator'] == 0  # 부모가 확인 필요이면 확정이 아니다
    assert m['VM-04c'] == {'numerator': 1, 'denominator': 1}
    assert m['VM-05'] == dict(numerator=None, denominator=0, status='N/A', reason='반영 전')


def test_not_target_and_unsure_are_not_positive_denominators(monkeypatch, tmp_path):
    from types import SimpleNamespace as N
    from eval import expanded_score as es
    s = spec(); s['cases'][0]['labels'][0]['expected'] = 'not_target'
    monkeypatch.setattr(es, '_load_run', lambda *args: N(proposals=[proposal()]))
    result = es.score_expanded({'T01': (es.ROOT/'out'/'fake')}, build_expanded_truth(s, {}),
                               'dev', date(2026, 11, 23))['groups'][0]
    assert result['metrics']['VM-04a']['denominator'] == 0
    assert result['counts']['not_target_proposals'] == 1
    assert result['counts']['retro_false_confirmed'] == 1
    assert result['metrics']['VM-02a']['numerator'] is None


def test_as_of_override_uses_final_unsure_not_day0_positive(monkeypatch):
    from types import SimpleNamespace as N
    from eval import expanded_score as es
    s = spec(); base = s['cases'][0]['labels'][0]
    base['as_of'] = 'v3.2_day0'; s['as_of']['v3.2_day0'] = '2026-11-18'
    s['cases'][0]['labels'].append(dict(base, expected='unsure', as_of='final'))
    monkeypatch.setattr(es, '_load_run', lambda *args: N(proposals=[]))
    truth = build_expanded_truth(s, {})
    early = es.score_expanded({'T01': (es.ROOT/'out'/'fake')}, truth, 'dev', date(2026, 11, 18))
    late = es.score_expanded({'T01': (es.ROOT/'out'/'fake')}, truth, 'dev', date(2026, 11, 23))
    assert early['groups'][0]['metrics']['VM-04a']['denominator'] == 1
    assert late['groups'][0]['metrics']['VM-04a']['denominator'] == 0
    assert late['groups'][0]['counts']['unsure_truth'] == 1


def test_invalid_case_id_does_not_escape_output(tmp_path):
    s = spec(); s['cases'][0]['id'] = '../escape'
    with pytest.raises(ValueError):
        build_synth_cases(s, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_holdout_is_audited_even_if_truth_read_fails(tmp_path, monkeypatch):
    from eval import expanded_score as es
    audit = tmp_path/'audit.jsonl'
    monkeypatch.setattr(es, 'HOLDOUT_AUDIT_PATH', audit)
    with pytest.raises(ValueError, match='holdout_manifest_mismatch'):
        score_expanded({}, tmp_path/'missing.json', 'holdout', date(2026, 11, 23),
                       allow_holdout=True, audit_path=audit)
    rows = [json.loads(s) for s in audit.read_text(encoding='utf-8').splitlines()]
    assert [r['action'] for r in rows] == ['score_attempt', 'manifest_rejected']


def test_unknown_observation_cannot_be_reported_as_verified_zero_leak():
    corpus = {'documents': [dict(doc_id='doc', version='v1', kind='template', observed_at=None,
        effective_from='2026-11-01', duplicate_of=None, source_path='fake.md',
        body='| ON-30 | 합성 보안 |', item_ids=['ON-30'])]}
    truth = {'queries': [dict(signal='sig', signal_on='2026-11-18', text='합성 보안',
                             locations=[dict(doc_id='doc', anchor='ON-30')])]}
    result = evaluate_location_retrieval(corpus, truth, date(2026, 11, 18))['queries'][0]
    assert result['temporal_leaks'] is None and result['observation_unknown'] == 1
    assert result['verified_temporal_leaks'] == 0 and result['leak_status'] == 'NOT_VERIFIED'


def test_location_truth_cites_only_changelog_and_supplement(tmp_path):
    changelog, supplement = tmp_path/'changes.md', tmp_path/'supplement.md'
    changelog.write_text('''## 2. 변경 목록
| 판 | 날짜 | 항목 ID | 변경 | 근거 | 변경 후 |
|---|---|---|---|---|---|
| v3.1 | 2026-09-03 | ON-15 | 추가 | 합성 (2026-08-27) | 가짜 장비 |
| v3.2 | 2026-11-19 | ON-30 | 추가 | 합성 (2026-11-18) | 가짜 보안 |
## 3. 첫 변경
적용 대상은 가상인 한 명
## 4. 두번째 변경
적용 대상은 가상인 한 명
노션 규정 페이지로 옮기는 일은 아직 하지 않았습니다
''', encoding='utf-8', newline='\n')
    supplement.write_text('### 2-2. 합성 문서 연결\n가상 온보딩 페이지 양식 참조\n', encoding='utf-8', newline='\n')
    result = build_location_truth(changelog, supplement)
    assert [len(q['locations']) for q in result['queries']] == [1, 3]
    for query in result['queries']:
        for location in query['locations']:
            basis = location['evidence_location']
            assert basis['file'] in {changelog.as_posix(), supplement.as_posix()}
            assert basis['section'] in {'2', '4', '2-2'}
            assert basis['anchor']


def test_copy_variant_is_distinct_from_byte_identical_duplicate(tmp_path):
    raw, kb = tmp_path/'inputs', tmp_path/'knowledge'; raw.mkdir(); kb.mkdir()
    (raw/'guide.md').write_text('합성 안내 '*100, encoding='utf-8', newline='\n')
    (raw/'guide (1).md').write_text('합성 안내 '*100+'추가', encoding='utf-8', newline='\n')
    result = build_corpus_manifest(raw, kb)
    variant = next(d for d in result['documents'] if d['duplicate_of'])
    assert variant['duplicate_kind'] == 'copy_variant'
    assert result['duplicates'] == 1


def test_raw_and_spec_cannot_be_overwritten(tmp_path):
    from scripts.build_corpus_manifest import validate_output
    for target in (tmp_path/'raw'/'x.json', tmp_path/'synth_cases.yaml'):
        with pytest.raises(ValueError):
            validate_output(target)
        with pytest.raises(ValueError):
            write_json(target, {})


def test_null_retro_item_uses_independently_paired_original_change(monkeypatch):
    from types import SimpleNamespace as N
    from eval import expanded_score as es
    p = proposal(); p.retro[0].item_id = None; p.reflection.new_item_id = None
    truth = build_expanded_truth(spec(), {'changes': [dict(doc_id='onboarding-checklist',
        item_id='ON-30', op='add', basis_date='2026-11-18', in_scope=True, after='합성 보안')]})
    truth['original'] = None  # split 전용 정답에서도 원본 소급 분모를 가져오지 않고 항목을 연결한다.
    monkeypatch.setattr(es, '_load_run', lambda *args: N(proposals=[p]))
    result = es.score_expanded({'T01': (es.ROOT/'out'/'fake')}, truth, 'dev', date(2026, 11, 23))
    assert result['groups'][0]['metrics']['VM-04a'] == {'numerator': 1, 'denominator': 1}


def test_holdout_audit_failure_prevents_truth_access(tmp_path, monkeypatch):
    from eval import expanded_score as es
    called = []
    monkeypatch.setattr(es, '_load_run', lambda *args: called.append(args))
    monkeypatch.setattr(es, '_truth_payload', lambda *args: pytest.fail('truth must not be opened'))
    audit = tmp_path/'directory.jsonl'; audit.mkdir()
    monkeypatch.setattr(es, 'HOLDOUT_AUDIT_PATH', audit)
    with pytest.raises((IsADirectoryError, PermissionError)):
        es.score_expanded({}, {}, 'holdout', date(2026, 11, 23), allow_holdout=True, audit_path=audit)
    assert not called


def test_cli_holdout_guard_does_not_open_missing_inputs(tmp_path):
    from eval.expanded_score import main
    out = Path(__file__).parents[1]/'out'/'eval'/'e1502'/'not_created.json'
    with pytest.raises(SystemExit) as error:
        main(['--truth', str(tmp_path/'missing_truth.json'), '--runs', str(tmp_path/'missing_runs.json'),
              '--split', 'holdout', '--day', '2026-11-23', '--out', str(out)])
    assert error.value.code == 2
    assert not out.exists()


def test_real_contract_reading_and_wrong_day_rejection(tmp_path):
    from eval.expanded_score import _load_run
    from recon.output import FreshnessFile
    payload = FreshnessFile(schema_version='1.0', as_of=datetime(2026,11,23,18,tzinfo=timezone.utc),
        runner='pipeline', rules_version='synthetic', knowledge_version='synthetic', signals=[],
        proposals=[], summary=FreshnessFile.summarize([], []))
    write_json(tmp_path/'2026-11-23'/'freshness.json', payload.model_dump(mode='json'))
    # UTC 18시는 KST 다음 날이므로 폴더 날짜와 맞지 않는다.
    with pytest.raises(ValueError, match='run_day_mismatch'):
        _load_run(tmp_path, date(2026,11,23))
    payload = payload.model_copy(update={'as_of':datetime(2026,11,23,9,tzinfo=timezone.utc)})
    write_json(tmp_path/'2026-11-23'/'freshness.json', payload.model_dump(mode='json'))
    assert _load_run(tmp_path, date(2026,11,23)).runner == 'pipeline'


def test_manifest_rejects_link_before_entering_directory(tmp_path, monkeypatch):
    from scripts.build_corpus_manifest import walk_files
    bad = tmp_path/'link'; bad.mkdir()
    original = Path.is_symlink
    monkeypatch.setattr(Path, 'is_symlink', lambda p: p == bad or original(p))
    with pytest.raises(ValueError, match='linked_path'):
        list(walk_files(tmp_path))


def test_due_denominator_includes_wrong_target_due(monkeypatch):
    from types import SimpleNamespace as N
    from eval import expanded_score as es
    s = spec(); s['cases'][0]['labels'][0]['expected'] = 'not_target'
    monkeypatch.setattr(es, '_load_run', lambda *args: N(proposals=[proposal()]))
    result = es.score_expanded({'T01': (es.ROOT/'out'/'fake')}, build_expanded_truth(s, {}),
                               'dev', date(2026, 11, 23))['groups'][0]
    assert result['metrics']['VM-04c'] == {'numerator': 0, 'denominator': 1}


def test_different_run_modes_are_not_combined(monkeypatch):
    from types import SimpleNamespace as N
    from eval import expanded_score as es
    s = spec(); s['cases'][1]['split'] = 'dev'
    monkeypatch.setattr(es, '_load_run', lambda path, day: N(proposals=[],
        runner='pipeline' if Path(path).name == 'first' else 'baseline'))
    with pytest.raises(ValueError, match='mixed_run_conditions'):
        es.score_expanded({'T01': (es.ROOT/'out'/'first'), 'T02': (es.ROOT/'out'/'second')}, build_expanded_truth(s, {}),
                          'dev', date(2026,11,23))


def test_cli_invalid_yaml_does_not_log_source_content(tmp_path):
    import subprocess
    import sys
    source = tmp_path/'invalid.yaml'
    source.write_text('labels: [SYNTH_PRIVATE_SENTINEL', encoding='utf-8', newline='\n')
    out = Path(__file__).parents[1]/'out'/'eval'/'e1502'/'not_created_invalid'
    result = subprocess.run([sys.executable, '-m', 'scripts.build_synth_cases', '--spec', str(source),
                             '--out-dir', str(out)], capture_output=True, encoding='utf-8')
    assert result.returncode == 1
    assert 'SYNTH_PRIVATE_SENTINEL' not in result.stdout + result.stderr
    assert 'Traceback' not in result.stderr
    assert not out.exists()


def test_copy_only_explicit_signal_refs_and_preserve_absent_case_hint(tmp_path):
    events = tmp_path/'source.jsonl'
    notice = dict(ref='notice-1', ts='2026-11-18T09:00:00+09:00', channel='gmail',
                  kind='received', title='가상 전사 안내', text='합성 안내')
    private = dict(notice, ref='personal-1', title='가상 개인 업무')
    events.write_text(''.join(json.dumps(x)+'\n' for x in [notice, private]),
                      encoding='utf-8', newline='\n')
    out = tmp_path/'generated'
    report = build_synth_cases(spec(), out, original_events=events, signal_refs=['notice-1'])
    for case in spec()['cases']:
        rows = [json.loads(line) for line in (out/case['split']/case['id']/'events.jsonl')
                .read_text(encoding='utf-8').splitlines()]
        copied = next(row for row in rows if row['ref'] == 'notice-1')
        assert copied == notice and 'case_hint' not in copied
        assert not any(row['ref'] == 'personal-1' for row in rows)
    assert report['attached_signal_refs'] == ['notice-1']


@pytest.mark.parametrize('refs', [['missing'], ['notice-1', 'notice-1']])
def test_invalid_signal_selection_writes_nothing(tmp_path, refs):
    source = tmp_path/'source.jsonl'
    source.write_text(json.dumps(dict(ref='notice-1', case_hint='personal'))+'\n',
                      encoding='utf-8', newline='\n')
    out = tmp_path/'generated'
    with pytest.raises(ValueError):
        build_synth_cases(spec(), out, original_events=source, signal_refs=refs)
    assert not out.exists()


def test_selected_personal_case_hint_is_rejected(tmp_path):
    source = tmp_path/'source.jsonl'
    source.write_text(json.dumps(dict(ref='notice-1', case_hint='personal'))+'\n',
                      encoding='utf-8', newline='\n')
    with pytest.raises(ValueError):
        build_synth_cases(spec(), tmp_path/'generated', original_events=source, signal_refs=['notice-1'])


def test_separate_case_runs_pair_each_null_item_proposal(monkeypatch):
    from types import SimpleNamespace as N
    from eval import expanded_score as es
    s = spec(); s['cases'][1]['split'] = 'dev'; s['cases'][1]['labels'][0]['expected'] = 'target'
    truth = build_expanded_truth(s, {'changes': [dict(doc_id='onboarding-checklist',
        item_id='ON-30', op='add', basis_date='2026-11-18', in_scope=True, after='합성 보안')]})
    def load(path, day):
        p = proposal(case_id=Path(path).name); p.retro[0].item_id = None; p.reflection.new_item_id = None
        return N(proposals=[p])
    monkeypatch.setattr(es, '_load_run', load)
    result = es.score_expanded({'T01':es.ROOT/'out'/'T01', 'T02':es.ROOT/'out'/'T02'}, truth, 'dev', date(2026,11,23))
    assert result['groups'][0]['metrics']['VM-04a'] == {'numerator':2, 'denominator':2}


def test_dev_generation_does_not_touch_holdout(tmp_path):
    result = build_synth_cases(spec(), tmp_path, split='dev')
    assert result['case_count'] == 1
    assert (tmp_path/'dev'/'T01').exists()
    assert not (tmp_path/'holdout').exists()


@pytest.mark.parametrize('source,refs', [(None,['notice']), (Path('unused'),[])])
def test_signal_path_and_ref_list_must_be_provided_together(tmp_path, source, refs):
    with pytest.raises(ValueError):
        build_synth_cases(spec(), tmp_path/'generated', original_events=source, signal_refs=refs)
