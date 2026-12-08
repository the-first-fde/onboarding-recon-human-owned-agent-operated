"""E15-02 공개 실행 안내와 cached 리플레이 래퍼 (합성 fixture만)."""
import importlib
import json
from pathlib import Path

import pytest
from test_e1502_expanded import checkout_tmp_path


@pytest.fixture
def replay_module():
    return importlib.import_module('scripts.run_synth_replay')


@pytest.fixture
def inputs(tmp_path, monkeypatch, replay_module):
    m = replay_module
    for name in ('A01', 'B02'):
        (tmp_path / 'mock' / 'dev' / name).mkdir(parents=True)
    (tmp_path / 'mock' / 'dev' / 'ignored.txt').write_text('합성', encoding='utf-8', newline='\n')
    rules = tmp_path / 'rules.yaml'
    rules.write_text('{}\n', encoding='utf-8', newline='\n')
    monkeypatch.setattr(m.rp, 'RULES_PATH', rules)
    monkeypatch.setattr(m, 'validate_output', lambda p: None)
    monkeypatch.setattr(m, 'load_knowledge', lambda p: 'fake-kb')
    monkeypatch.setattr(m, 'MockCollector', lambda p: p)
    monkeypatch.setattr(m, 'CachedClient', lambda client, cache: (client, cache))
    monkeypatch.setattr(m, 'Drafter', lambda client: client)
    return dict(data_root=tmp_path / 'data', knowledge=tmp_path / 'knowledge',
                mock_root=tmp_path / 'mock', out=tmp_path / 'output' / 'runs')


def publish_fake_run(options, **metadata):
    target = options['run_dir']
    target.mkdir(parents=True, exist_ok=True)
    (target / 'run.json').write_text(json.dumps(dict(freshness_failed=[], **metadata)),
                                    encoding='utf-8', newline='\n')


def test_cached_api_and_failed_case_omitted(replay_module, inputs, monkeypatch):
    m = replay_module
    calls = []

    def mapper(mode, kb, max_calls, **kw):
        assert (mode, kb, max_calls) == ('cached', 'fake-kb', 0)
        assert kw['cache_dir'] == inputs['data_root'] / 'mock' / 'llm_cache'
        return 'fake-mapper'

    def replay(folder, rules, start, end, **kw):
        calls.append(folder.name)
        assert (start, end) == (m.rp.DEFAULT_FROM, m.rp.DEFAULT_TO)
        assert kw['runner_name'] == 'pipeline' and kw['drafter_mode'] == 'cached'
        assert kw['drafter'][0] is None
        if folder.name == 'A01':
            raise m.rp.MapperCacheMiss('private input must not appear')
        publish_fake_run(kw)

    monkeypatch.setattr(m.rp, '_make_mapper', mapper)
    monkeypatch.setattr(m.rp, 'replay', replay)
    result = m.run_synth_replay(**inputs)
    assert calls == ['A01', 'B02']
    output = inputs['out'].parent
    runs = json.loads((output / 'runs_dev.json').read_text(encoding='utf-8'))
    assert runs == {'B02': (inputs['out'] / 'dev' / 'B02').as_posix()}
    report = json.loads((output / 'dev_replay_attempts.json').read_text(encoding='utf-8'))
    assert report == result
    assert report['attempts'][0] == dict(case_id='A01', status='NOT RUN', reason='mapper_cache_miss')
    assert report['completed'] == 1 and report['attempted'] == 2
    assert 'private input' not in json.dumps(report)
    assert b'\r' not in (output / 'runs_dev.json').read_bytes()


@pytest.mark.parametrize('kind', ['runtime', 'input', 'io', 'setup'])
def test_case_failures_continue(replay_module, inputs, monkeypatch, kind):
    m = replay_module
    errors = dict(runtime=RuntimeError, input=ValueError, io=OSError, setup=ValueError)
    count = 0

    def mapper(*a, **kw):
        nonlocal count
        count += 1
        if kind == 'setup' and count == 1:
            raise ValueError('secret')

    def replay(folder, *a, **kw):
        if folder.name == 'A01':
            raise errors[kind]('secret')
        publish_fake_run(kw)

    monkeypatch.setattr(m.rp, '_make_mapper', mapper)
    monkeypatch.setattr(m.rp, 'replay', replay)
    report = m.run_synth_replay(**inputs)
    assert report['completed'] == 1
    assert [r['status'] for r in report['attempts']] == ['NOT RUN', 'PASS']
    assert 'secret' not in json.dumps(report)


@pytest.mark.parametrize('changes', [dict(split='holdout'), dict(root_holdout=True)])
def test_holdout_rejected_before_loading(replay_module, inputs, monkeypatch, changes):
    m = replay_module
    if changes.pop('root_holdout', False):
        inputs['mock_root'] = inputs['mock_root'] / 'holdout'
    monkeypatch.setattr(m, 'load_knowledge', lambda p: pytest.fail('holdout was accessed'))
    with pytest.raises(ValueError, match='holdout_requires_allow'):
        m.run_synth_replay(**inputs, **changes)
    assert not inputs['out'].exists()


def test_explicit_holdout_uses_only_fake_fixture(replay_module, inputs, monkeypatch):
    m = replay_module
    (inputs['mock_root'] / 'holdout' / 'H01').mkdir(parents=True)
    parent = inputs['out'].parent
    parent.mkdir(parents=True)
    dev = parent / 'runs_dev.json'
    dev.write_text('{"A01": "dev-result"}\n', encoding='utf-8', newline='\n')
    seen = []
    monkeypatch.setattr(m.rp, '_make_mapper', lambda *a, **kw: None)
    monkeypatch.setattr(m.rp, 'replay', lambda folder, *a, **kw: (seen.append(folder.name), publish_fake_run(kw)))
    report = m.run_synth_replay(**inputs, split='holdout', allow_holdout=True)
    assert seen == ['H01'] and report['split'] == 'holdout'
    assert json.loads(dev.read_text(encoding='utf-8')) == {'A01': 'dev-result'}
    assert set(json.loads((parent / 'runs_holdout.json').read_text(encoding='utf-8'))) == {'H01'}


def test_case_selection(replay_module, inputs, monkeypatch):
    m = replay_module
    seen = []
    monkeypatch.setattr(m.rp, '_make_mapper', lambda *a, **kw: None)
    monkeypatch.setattr(m.rp, 'replay', lambda folder, *a, **kw: (seen.append(folder.name), publish_fake_run(kw)))
    assert m.run_synth_replay(**inputs, case_ids=['B02'])['attempted'] == 1
    assert seen == ['B02']
    for case_ids in (['missing'], ['..'], ['B02', 'B02']):
        with pytest.raises(ValueError):
            m.run_synth_replay(**inputs, case_ids=case_ids)


@pytest.mark.parametrize('option', ['--mapper', '--drafter'])
def test_cli_disallows_live(replay_module, option):
    with pytest.raises(SystemExit) as error:
        replay_module.main(['--data-root', 'data', '--knowledge', 'kb', '--mock-root', 'mock',
                            '--out', 'out', option, 'live'])
    assert error.value.code == 2


def test_api_disallows_live(replay_module, inputs):
    with pytest.raises(ValueError, match='cached_only'):
        replay_module.run_synth_replay(**inputs, mapper='live')


def test_failed_rerun_does_not_reuse_old_mapping(replay_module, inputs, monkeypatch):
    m = replay_module
    old = inputs['out'] / 'dev' / 'A01'
    old.mkdir(parents=True)
    output = inputs['out'].parent / 'runs_dev.json'
    output.write_text(json.dumps({'A01': old.as_posix()}), encoding='utf-8', newline='\n')
    monkeypatch.setattr(m.rp, '_make_mapper', lambda *a, **kw: None)

    def fail(*a, **kw):
        raise RuntimeError('private failure')

    monkeypatch.setattr(m.rp, 'replay', fail)
    report = m.run_synth_replay(**inputs)
    assert report['completed'] == 0
    assert json.loads(output.read_text(encoding='utf-8')) == {}
    assert not old.exists()


def test_replay_internal_freshness_failure_is_not_success(replay_module, inputs, monkeypatch):
    m = replay_module
    monkeypatch.setattr(m.rp, '_make_mapper', lambda *a, **kw: None)

    def replay(folder, *a, **kw):
        publish_fake_run(kw)
        if folder.name == 'A01':
            (kw['run_dir'] / 'run.json').write_text(
                '{"freshness_failed": ["2026-11-18"]}', encoding='utf-8', newline='\n')

    monkeypatch.setattr(m.rp, 'replay', replay)
    report = m.run_synth_replay(**inputs)
    assert report['completed'] == 1
    assert report['attempts'][0]['status'] == 'NOT RUN'
    runs = json.loads((inputs['out'].parent / 'runs_dev.json').read_text(encoding='utf-8'))
    assert set(runs) == {'B02'}


@pytest.mark.parametrize('completed,exit_code', [(1, 0), (0, 1)])
def test_cli_exit_status(replay_module, monkeypatch, completed, exit_code):
    m = replay_module

    def run(**kw):
        assert isinstance(kw['out'], Path) and kw['case_ids'] == ['A01']
        return dict(split='dev', completed=completed, attempted=1)

    monkeypatch.setattr(m, 'run_synth_replay', run)
    assert m.main(['--data-root', 'data', '--knowledge', 'kb', '--mock-root', 'mock',
                   '--out', 'out', '--case-ids', 'A01']) == exit_code


def test_cli_error_is_sanitized(replay_module, monkeypatch, capsys):
    def fail(**kw):
        raise ValueError('private path and source')

    monkeypatch.setattr(replay_module, 'run_synth_replay', fail)
    with pytest.raises(SystemExit) as error:
        replay_module.main(['--data-root', 'data', '--knowledge', 'kb', '--mock-root', 'mock',
                            '--out', 'out'])
    assert error.value.code == 2
    assert capsys.readouterr().err == 'invalid_replay_input\n'


def test_output_boundary_is_enforced(replay_module, tmp_path):
    (tmp_path / 'mock' / 'dev').mkdir(parents=True)
    with pytest.raises(ValueError, match='path_outside_checkout'):
        replay_module.run_synth_replay(data_root=tmp_path, knowledge=tmp_path,
                                      mock_root=tmp_path / 'mock', out=tmp_path.parent / 'runs')


def test_public_readme_has_one_final_brief_section():
    readme = (Path(__file__).parents[1] / 'data' / 'README.md').read_text(encoding='utf-8')
    assert '/Users/' not in readme
    assert '<<' not in readme
    assert readme.count('## E15-02') == 1
    base, section = readme.split('## E15-02 확장 정답 (로컬)')
    assert 'E15-02' not in base
    assert '\n## ' not in section
    assert 'python -m scripts.run_synth_replay' in section
    assert 'PYTHONPATH=src:. python' not in section
    assert '../docs/05_evaluation.md#8-' in section
    assert len(section.splitlines()) < 40
    assert '<worktree>' not in section and '<data>' not in section
    assert 'runs_dev.json' in section and 'runs_holdout.json' in section
    assert 'python -m eval.expanded_score --truth' in section
    assert '--runs "out/eval/e1502/runs_dev.json"' in section


def test_partial_success_merges_and_replaces_same_case(replay_module, inputs, monkeypatch):
    m = replay_module
    parent = inputs['out'].parent
    parent.mkdir(parents=True)
    mapping = parent / 'runs_dev.json'
    mapping.write_text(json.dumps({'A01': 'old-A', 'B02': 'old-B'}), encoding='utf-8', newline='\n')
    holdout = parent / 'runs_holdout.json'
    holdout.write_text('{"H01": "holdout-result"}\n', encoding='utf-8', newline='\n')
    monkeypatch.setattr(m.rp, '_make_mapper', lambda *a, **kw: None)
    monkeypatch.setattr(m.rp, 'replay', lambda *a, **kw: publish_fake_run(kw))
    report = m.run_synth_replay(**inputs, case_ids=['B02'])
    assert json.loads(mapping.read_text(encoding='utf-8')) == {
        'A01': 'old-A', 'B02': (inputs['out'] / 'dev' / 'B02').as_posix()}
    assert report['completed'] == report['attempted'] == 1
    assert report['recorded'] == 2
    assert json.loads(holdout.read_text(encoding='utf-8')) == {'H01': 'holdout-result'}
    assert not (parent / 'runs.json').exists()


def test_partial_failure_removes_attempted_stale_entry_only(replay_module, inputs, monkeypatch):
    m = replay_module
    parent = inputs['out'].parent
    parent.mkdir(parents=True)
    mapping = parent / 'runs_dev.json'
    mapping.write_text('{"A01":"old-A", "B02":"old-B"}', encoding='utf-8', newline='\n')
    monkeypatch.setattr(m.rp, '_make_mapper', lambda *a, **kw: None)

    def fail(*a, **kw):
        raise m.rp.MapperCacheMiss('private')

    monkeypatch.setattr(m.rp, 'replay', fail)
    report = m.run_synth_replay(**inputs, case_ids=['B02'])
    assert report['completed'] == 0
    assert json.loads(mapping.read_text(encoding='utf-8')) == {'A01': 'old-A'}


@pytest.mark.parametrize('marker,split,allow', [
    ('HoLdOuT', 'dev', False), ('HOLDOUT', 'holdout', False),
    ('HoLdOuT', 'dev', True), ('DEV', 'holdout', True),
])
def test_mixed_case_holdout_and_mismatched_root_rejected(
        replay_module, inputs, monkeypatch, marker, split, allow):
    inputs['mock_root'] /= marker
    monkeypatch.setattr(replay_module, 'load_knowledge', lambda p: pytest.fail('input accessed'))
    with pytest.raises(ValueError, match='holdout_requires_allow|split_mock_mismatch'):
        replay_module.run_synth_replay(**inputs, split=split, allow_holdout=allow)


def test_matching_split_directory_supported_case_insensitively(replay_module, inputs, monkeypatch):
    # 대소문자 비구분 파일시스템에서도 기존 dev fixture와 다른 폴더를 쓴다.
    root = inputs['mock_root'] / 'alternate' / 'DeV'
    (root / 'C03').mkdir(parents=True)
    inputs['mock_root'] = root
    monkeypatch.setattr(replay_module.rp, '_make_mapper', lambda *a, **kw: None)
    monkeypatch.setattr(replay_module.rp, 'replay', lambda *a, **kw: publish_fake_run(kw))
    assert replay_module.run_synth_replay(**inputs)['completed'] == 1


@pytest.mark.parametrize('content', ['[]', '{invalid', '{"A01": 123}'])
def test_invalid_existing_mapping_rejected_before_replay(replay_module, inputs, monkeypatch, content):
    parent = inputs['out'].parent
    parent.mkdir(parents=True)
    mapping = parent / 'runs_dev.json'
    mapping.write_text(content, encoding='utf-8', newline='\n')
    monkeypatch.setattr(replay_module, 'load_knowledge', lambda p: pytest.fail('input accessed'))
    with pytest.raises(ValueError):
        replay_module.run_synth_replay(**inputs)
    assert mapping.read_text(encoding='utf-8') == content


@pytest.mark.parametrize('split', ['dev', 'holdout'])
def test_replay_records_actual_input_hashes(replay_module, inputs, monkeypatch, split):
    import hashlib
    m = replay_module
    folder = inputs['mock_root']/split/'C03'; folder.mkdir(parents=True)
    for name in ('cases.json', 'events.jsonl', 'checklist.jsonl', 'distractors.jsonl', 'decisions.jsonl'):
        (folder/name).write_text('{}\n', encoding='utf-8', newline='\n')
    (folder/'labels.jsonl').write_text('not an input', encoding='utf-8', newline='\n')
    monkeypatch.setattr(m.rp, '_make_mapper', lambda *a, **kw: None)
    monkeypatch.setattr(m.rp, 'replay', lambda *a, **kw: publish_fake_run(kw))
    report = m.run_synth_replay(**inputs, split=split, allow_holdout=split=='holdout', case_ids=['C03'])
    assert report['completed'] == 1
    row = json.loads((inputs['out']/split/'C03'/'replay_inputs.json').read_text(encoding='utf-8'))
    assert row == dict(schema_version='1.0', split=split, case_id='C03',
        output_files=[{'path': 'run.json', 'sha256': hashlib.sha256((inputs['out'] / split / 'C03' / 'run.json').read_bytes()).hexdigest()}],
        input_root=folder.parent.relative_to(m.ROOT).as_posix(), files=[
            dict(path=(Path('C03')/name).as_posix(), sha256=hashlib.sha256(b'{}\n').hexdigest())
            for name in ('cases.json', 'checklist.jsonl', 'decisions.jsonl', 'distractors.jsonl', 'events.jsonl')])


def test_input_mutation_during_replay_invalidates_success(replay_module, inputs, monkeypatch):
    m = replay_module
    folder = inputs['mock_root']/'dev'/'A01'
    (folder/'events.jsonl').write_text('{}\n', encoding='utf-8', newline='\n')
    monkeypatch.setattr(m.rp, '_make_mapper', lambda *a, **kw: None)
    def replay(*a, **kw):
        (folder/'events.jsonl').write_text('{"changed":true}\n', encoding='utf-8', newline='\n')
        publish_fake_run(kw)
    monkeypatch.setattr(m.rp, 'replay', replay)
    report = m.run_synth_replay(**inputs, case_ids=['A01'])
    assert report['completed'] == 0
    assert not (inputs['out']/'dev'/'A01'/'replay_inputs.json').exists()


def test_rerun_replaces_entire_result_and_binds_output_hashes(replay_module, inputs, monkeypatch):
    import hashlib
    m = replay_module
    target = inputs['out']/'dev'/'A01'
    (target/'old-day').mkdir(parents=True)
    (target/'old-day'/'freshness.json').write_text('old', encoding='utf-8', newline='\n')
    (target/'replay_inputs.json').write_text('{}', encoding='utf-8', newline='\n')
    monkeypatch.setattr(m.rp, '_make_mapper', lambda *a, **kw: None)
    seen = []
    def replay(*a, **kw):
        seen.append(kw['run_dir'])
        publish_fake_run(kw)
    monkeypatch.setattr(m.rp, 'replay', replay)
    report = m.run_synth_replay(**inputs, case_ids=['A01'])
    assert report['completed'] == 1
    assert seen[0] != target and not seen[0].exists()
    assert not (target/'old-day').exists()
    row = json.loads((target/'replay_inputs.json').read_text(encoding='utf-8'))
    assert row['output_files'] == [{'path': 'run.json', 'sha256': hashlib.sha256((target / 'run.json').read_bytes()).hexdigest()}]
    assert set(target.parent.iterdir()) == {target}


@pytest.mark.parametrize('failure', ['replay', 'sidecar', 'publish'])
def test_failed_rerun_removes_old_and_partial_results(replay_module, inputs, monkeypatch, failure):
    m = replay_module
    target = inputs['out']/'dev'/'A01'
    target.mkdir(parents=True)
    (target/'replay_inputs.json').write_text('{}', encoding='utf-8', newline='\n')
    mapping = inputs['out'].parent/'runs_dev.json'
    mapping.write_text(json.dumps({'A01': target.as_posix(), 'B02': 'previous-B'}), encoding='utf-8', newline='\n')
    monkeypatch.setattr(m.rp, '_make_mapper', lambda *a, **kw: None)
    def replay(*a, **kw):
        # 재실행 도중에도 이전 성공 목록은 제거되어 있어야 한다.
        assert 'A01' not in json.loads(mapping.read_text(encoding='utf-8'))
        publish_fake_run(kw)
        if failure == 'replay': raise OSError('synthetic failure')
    monkeypatch.setattr(m.rp, 'replay', replay)
    write = m.write_json
    def writer(path, value):
        if failure == 'sidecar' and path.name == 'replay_inputs.json':
            raise OSError('synthetic write failure')
        write(path, value)
    monkeypatch.setattr(m, 'write_json', writer)
    replace = Path.replace
    def publish(path, destination):
        if failure == 'publish' and destination == target: raise OSError('synthetic publish failure')
        return replace(path, destination)
    monkeypatch.setattr(Path, 'replace', publish)
    report = m.run_synth_replay(**inputs, case_ids=['A01'])
    assert report['completed'] == 0
    assert not target.exists()
    assert list(target.parent.iterdir()) == []
    assert json.loads(mapping.read_text(encoding='utf-8')) == {'B02': 'previous-B'}


def file_bytes(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('source', ['mock_root', 'case', 'data_root', 'knowledge', 'cache'])
@pytest.mark.parametrize('relation', ['same', 'parent', 'child'])
def test_overlapping_replay_paths_rejected_without_writes(replay_module, inputs, monkeypatch, source, relation):
    m = replay_module
    paths = dict(inputs, case=inputs['mock_root']/'dev'/'A01', cache=inputs['data_root']/'mock'/'llm_cache')
    protected = paths[source]
    protected.mkdir(parents=True, exist_ok=True)
    for name in ('cases.json', 'events.jsonl'):
        (protected/name).write_text('synthetic input\n', encoding='utf-8', newline='\n')
    inputs['out'] = protected if relation == 'same' else protected.parent if relation == 'parent' else protected/'results'
    before = file_bytes(m.ROOT)
    monkeypatch.setattr(m, 'load_knowledge', lambda *a: pytest.fail('loaded before collision check'))
    with pytest.raises(ValueError, match='replay_path_overlap'):
        m.run_synth_replay(**inputs)
    assert file_bytes(m.ROOT) == before


@pytest.mark.parametrize('split', ['dev', 'holdout'])
@pytest.mark.parametrize('kind', ['inputs', 'truth', 'manifest'])
@pytest.mark.parametrize('relation', ['same', 'parent', 'child'])
def test_frozen_holdout_paths_protected_for_all_replays(replay_module, inputs, monkeypatch, split, kind, relation):
    m = replay_module
    frozen = m.ROOT/'out'/'frozen'/'holdout'
    (frozen/'H01').mkdir(parents=True)
    (frozen/'H01'/'events.jsonl').write_text('{}\n', encoding='utf-8', newline='\n')
    truth = frozen.parent/'truth.json'; truth.write_text('{}\n', encoding='utf-8', newline='\n')
    manifest = m.ROOT/'data'/'ground_truth'/'e1502'/'holdout_manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(dict(inputs_path=frozen.relative_to(m.ROOT).as_posix(),
        truth_path=truth.relative_to(m.ROOT).as_posix())), encoding='utf-8', newline='\n')
    if split == 'holdout': (inputs['mock_root']/'holdout'/'H01').mkdir(parents=True)
    protected = dict(inputs=frozen, truth=truth, manifest=manifest)[kind]
    inputs['out'] = protected if relation == 'same' else protected.parent if relation == 'parent' else protected/'results'
    before = file_bytes(m.ROOT)
    monkeypatch.setattr(m, 'load_knowledge', lambda *a: pytest.fail('loaded before fixed path check'))
    with pytest.raises(ValueError, match='replay_path_overlap'):
        m.run_synth_replay(**inputs, split=split, allow_holdout=split=='holdout')
    assert file_bytes(m.ROOT) == before


@pytest.mark.parametrize('operation', ['publish', 'remove'])
@pytest.mark.parametrize('relation', ['same', 'parent', 'child'])
def test_direct_cleanup_and_publish_preserve_protected_inputs(replay_module, tmp_path, monkeypatch, operation, relation):
    m = replay_module
    source = tmp_path/'input'; source.mkdir()
    (source/'cases.json').write_text('[]\n', encoding='utf-8', newline='\n')
    target = source if relation == 'same' else source.parent if relation == 'parent' else source/'results'
    before = file_bytes(m.ROOT)
    monkeypatch.setattr(m, '_replay_case', lambda *a: pytest.fail('replay ran before protection'))
    with pytest.raises(ValueError, match='replay_path_overlap'):
        if operation == 'remove': m._remove_result(target, protected=(source,))
        else: m._publish_case(source, target, {}, None, tmp_path/'cache', 'dev', protected=(source,))
    assert file_bytes(m.ROOT) == before


def test_resolved_input_output_alias_is_rejected(replay_module, inputs, monkeypatch):
    m = replay_module
    folder = inputs['mock_root']/'dev'/'A01'
    (folder/'nested').mkdir()
    inputs['out'] = folder/'nested'/'..'
    before = file_bytes(m.ROOT)
    monkeypatch.setattr(m, 'load_knowledge', lambda *a: pytest.fail('input loaded'))
    with pytest.raises(ValueError, match='replay_path_overlap'):
        m.run_synth_replay(**inputs)
    assert file_bytes(m.ROOT) == before


@pytest.mark.parametrize('kind', ['is_symlink', 'is_junction'])
def test_linked_input_is_rejected_without_creating_links(replay_module, inputs, monkeypatch, kind):
    m = replay_module
    before = file_bytes(m.ROOT)
    # OS 권한 없이 링크 판별만 대체한다. 실제 링크·junction은 생성하지 않는다.
    existing = getattr(Path, kind, lambda p: False)
    monkeypatch.setattr(Path, kind, lambda p: p == inputs['mock_root'] or existing(p), raising=False)
    with pytest.raises(ValueError, match='linked_path'):
        m.run_synth_replay(**inputs)
    assert file_bytes(m.ROOT) == before


def assert_alias_rejected(m, inputs, monkeypatch, alias, operation, relation):
    source = inputs['mock_root']/'dev'/'A01'
    alias_case = alias/'dev'/'A01'
    target = alias_case if relation == 'same' else alias_case.parent if relation == 'parent' else alias_case/'results'
    before = file_bytes(m.ROOT)
    monkeypatch.setattr(m, 'load_knowledge', lambda *a: pytest.fail('loaded before physical collision check'))
    with pytest.raises(ValueError, match='replay_path_overlap'):
        if operation == 'run':
            m.run_synth_replay(**{**inputs, 'out': target})
        else:
            m._remove_result(target, protected=(source,))
    assert file_bytes(m.ROOT) == before


@pytest.mark.parametrize('operation', ['run', 'remove'])
@pytest.mark.parametrize('relation', ['same', 'parent', 'child'])
def test_real_case_insensitive_alias_preserves_inputs(replay_module, inputs, monkeypatch, operation, relation):
    import os
    source = inputs['mock_root']
    (source/'dev'/'A01'/'events.jsonl').write_text('{}\n', encoding='utf-8', newline='\n')
    alias = source.with_name(source.name.upper())
    if not alias.exists() or not os.path.samefile(source, alias):
        pytest.skip('filesystem distinguishes case; simulated identity test covers this OS')
    assert_alias_rejected(replay_module, inputs, monkeypatch, alias, operation, relation)


@pytest.fixture
def physical_alias(inputs, monkeypatch):
    import os
    source = inputs['mock_root']
    alias = source.parent/'other_mock'
    for root in (source, alias):
        (root/'dev'/'A01').mkdir(parents=True, exist_ok=True)
        (root/'dev'/'A01'/'events.jsonl').write_text('{}\n', encoding='utf-8', newline='\n')
    original = os.path.samefile
    def samefile(first, second):
        def canonical(path):
            path = Path(path)
            return source/path.relative_to(alias) if path.is_relative_to(alias) else path
        return original(canonical(first), canonical(second))
    monkeypatch.setattr(os.path, 'samefile', samefile)
    return alias


@pytest.mark.parametrize('operation', ['run', 'remove'])
@pytest.mark.parametrize('relation', ['same', 'parent', 'child'])
def test_simulated_physical_alias_preserves_inputs(replay_module, inputs, monkeypatch, physical_alias, operation, relation):
    assert_alias_rejected(replay_module, inputs, monkeypatch, physical_alias, operation, relation)


def test_missing_paths_use_physical_existing_ancestor(replay_module, inputs, physical_alias):
    m = replay_module
    before = file_bytes(m.ROOT)
    with pytest.raises(ValueError, match='replay_path_overlap'):
        m._protect_outputs((physical_alias/'future'/'results',), (inputs['mock_root']/'future',))
    assert file_bytes(m.ROOT) == before


def test_missing_siblings_with_same_physical_ancestor_are_disjoint(replay_module, inputs, physical_alias):
    replay_module._protect_outputs((physical_alias/'future-output',), (inputs['mock_root']/'future-input',))
