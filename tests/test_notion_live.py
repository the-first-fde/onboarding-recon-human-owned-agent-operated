"""E8-21: 합성 관측만으로 최신화 실행 경계와 기존 엔진 연결을 검증한다."""

from collection_helpers import SuccessfulCollection
import importlib.util
import json
import socket
from datetime import date, datetime, timedelta
from pathlib import Path

from collection_helpers import write_snapshot_fixture_manifest
import pytest
import yaml

from recon import notion_live as live
from recon import notion_normalize
from recon.drafter import CachedClient, Drafter
from recon.judge import KST
from recon.output import Decision, FreshnessFile
from test_drafter import FakeClient
from test_proposals import SyntheticCollector


def symlink_or_skip(link, target, **kwargs):
    try:
        link.symlink_to(target, **kwargs)
    except OSError:
        pytest.skip('symlink creation unavailable on this platform')


def instant(day=10, hour=18):
    return datetime(2026, 2, day, hour, tzinfo=KST)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail('network forbidden')
    monkeypatch.setattr(socket, 'socket', blocked)


@pytest.fixture
def roots(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    out.mkdir()
    monkeypatch.setattr(notion_normalize, 'OUT_ROOT', out)
    return out / 'snapshots', out / 'runs'


def snapshot(root, name, day=10, version='v3.1', start='2026-01-01', title='Old', observation_times=None):
    folder = root / name
    folder.mkdir(parents=True)
    captures = observation_times if observation_times is not None else {
        doc_id: instant(day) for doc_id in ('onboarding-checklist','sample-policy')}
    for doc_id, kind, v, effective, body, items in [
        ('onboarding-checklist', 'template', version, start,
         f'## Synthetic section\n| ID | 제목 | 담당 |\n| --- | --- | --- |\n| ON-01 | {title} | HR |\n', ['ON-01']),
        ('sample-policy', 'policy', 'v1', '2026-02-10',
         'Synthetic policy requires safer setup and training.\n', ['ON-01']),
    ]:
        meta = dict(observed_at=captures[doc_id].isoformat(), id=doc_id, kind=kind, title='Synthetic', source=f'synthetic/{doc_id}',
                    version=v, effective_from=effective, effective_to=None,
                    item_ids=items, access_scope='llm_allowed', observed_basis='manifest', observed_precision='second', observed_kind='observed')
        (folder / f'{doc_id}.md').write_text('---\n' + yaml.safe_dump(meta) + '---\n' + body, encoding='utf-8')
    manifest = {'documents': {doc_id: {'observed_at': captures[doc_id].isoformat()}
                              for doc_id in ('onboarding-checklist', 'sample-policy')}}
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return folder


def run(roots, client=None, decisions=None):
    return live.run_live(*roots, SyntheticCollector(), {'version': 'synthetic', 'template': 'v3.1'}, Drafter(client) if client else None,
                         decisions or {}, rules_version='synthetic')


def read(path):
    return FreshnessFile.model_validate_json(path.read_text(encoding='utf-8'))


def test_fold_closes_previous_version_and_preserves_observed_content(roots):
    snapshots, _ = roots
    snapshot(snapshots, 'z-first')
    snapshot(snapshots, 'a-second', 11, 'v3.2', '2026-02-11', 'safer setup')
    observations = live.load_observations(snapshots)
    assert [o.observed_at for o in observations] == [instant(), instant(11)]
    kb = live.fold(observations)
    old, new = kb.get('onboarding-checklist')
    assert (old.version, new.version) == ('v3.1', 'v3.2')
    assert old.effective_to == new.effective_from == date(2026, 2, 11)
    assert observations[0].docs[0].effective_to is None
    # 재관측 원본의 열린 종료일과 접기 과정에서 닫힌 종료일은 구분한다.
    snapshot(snapshots, 'third', 12, 'v3.2', '2026-02-11', 'safer setup')
    assert live.fold(live.load_observations(snapshots)).docs == kb.docs


@pytest.mark.parametrize('change,code', [('body', 'version_conflict'), ('metadata', 'version_conflict'),
                                        ('order', 'effective_order'), ('equal', 'effective_order')])
def test_conflicts_fail_without_output_or_body(roots, change, code, caplog):
    snapshots, runs = roots
    snapshot(snapshots, 'first')
    kwargs = {'title': 'SECRET BODY'} if change == 'body' else {}
    if change in ('order', 'equal'):
        kwargs.update(version='v3.2', start='2025-12-31' if change == 'order' else '2026-01-01')
    folder = snapshot(snapshots, 'second', 11, **kwargs)
    if change == 'metadata':
        path = folder / 'onboarding-checklist.md'
        path.write_text(path.read_text(encoding='utf-8').replace('title: Synthetic', 'title: SECRET BODY'), encoding='utf-8')
    with pytest.raises(live.LiveRunError) as error:
        run(roots)
    assert error.value.code == code
    assert str(error.value) == f'onboarding-checklist: {code}'
    assert not runs.exists()
    assert 'SECRET BODY' not in caplog.text + str(error.value)


def test_repeat_observation_has_same_proposals_and_no_drafter_call(roots):
    snapshot(roots[0], 'first')
    client = FakeClient()
    first_path = run(roots, client)
    first = read(first_path)
    assert first.proposals and len(client.calls) == 1
    snapshot(roots[0], 'second', 11)
    second_client = FakeClient()
    second_path = run(roots, second_client)
    second = read(second_path)
    assert second.as_of == instant(11)
    assert {p.proposal_id for p in first.proposals} == {p.proposal_id for p in second.proposals}
    assert not second_client.calls
    assert first_path != second_path
    assert second_path == roots[1] / '20260211T180000' / '2026-02-11' / 'freshness.json'
    assert second.knowledge_version.startswith('notion · ')
    assert second.proposals[0].reflection.status == '남음'
    assert all(s.ts <= second.as_of for s in second.signals)
    assert all(s.signal_id != 'mail:future' for s in second.signals)
    assert live.latest_run(roots[1], policy=live.default_access_policy()) == second


@pytest.mark.parametrize('status', ['반영됨', '남음', '확인 필요', '반영하지 않음'])
def test_real_engine_reflection_and_decision_cutoff(roots, status):
    snapshot(roots[0], 'first')
    first = read(run(roots, FakeClient()))
    pid = first.proposals[0].proposal_id
    title = 'safer setup' if status in ('반영됨', '반영하지 않음') else 'Old'
    folder = snapshot(roots[0], 'second', 11, 'v3.2', '2026-02-11', title)
    if status == '확인 필요':
        path = folder / 'onboarding-checklist.md'
        path.write_text(path.read_text(encoding='utf-8').replace('| ON-01 | Old | HR |\n', ''), encoding='utf-8')
    at = instant(11) if status == '반영하지 않음' else instant(12)
    decision = Decision(proposal_id=pid, decision='반영하지 않음', at=at, by='Synthetic HR', note=None, ref='synthetic:decision')
    result = read(run(roots, decisions={pid: decision}))
    assert result.proposals[0].reflection.status == status


@pytest.mark.parametrize('problem', ['missing_root', 'empty', 'no_manifest', 'invalid_json',
                                    'empty_documents', 'naive', 'bad_time', 'wrong_ids', 'bad_knowledge'])
def test_invalid_snapshots_fail_closed(roots, problem):
    snapshots, runs = roots
    if problem == 'empty':
        snapshots.mkdir()
    elif problem != 'missing_root':
        folder = snapshot(snapshots, 'first')
        path = folder / 'manifest.json'
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if problem == 'no_manifest':
            path.unlink()
        elif problem == 'invalid_json':
            path.write_text('SECRET BODY', encoding='utf-8')
        elif problem == 'bad_knowledge':
            (folder / 'sample-policy.md').write_text('SECRET BODY', encoding='utf-8')
        else:
            if problem == 'empty_documents':
                manifest['documents'] = {}
            elif problem == 'wrong_ids':
                manifest['documents'].pop('sample-policy')
            else:
                manifest['documents']['sample-policy']['observed_at'] = (
                    '2026-02-10T18:00:00' if problem == 'naive' else 'SECRET BODY')
            path.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(live.LiveRunError) as error:
        run(roots)
    assert 'SECRET BODY' not in str(error.value)
    assert not runs.exists()


def test_manifest_max_time_is_kst_and_hidden_folders_are_ignored(roots):
    folder = snapshot(roots[0], 'first', observation_times={
        'onboarding-checklist':instant(), 'sample-policy':instant(hour=19)})
    (roots[0] / '.partial').mkdir()
    path = folder / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    manifest['documents']['sample-policy']['observed_at'] = '2026-02-10T10:00:00+00:00'
    path.write_text(json.dumps(manifest), encoding='utf-8')
    observation, = live.load_observations(roots[0])
    assert observation.observed_at == instant(hour=19)
    assert observation.observed_at.utcoffset() == timedelta(hours=9)


def test_stale_snapshot_preserves_previous_run(roots):
    folder = snapshot(roots[0], 'first', 11)
    previous = run(roots, FakeClient())
    content = previous.read_bytes()
    path = folder / 'manifest.json'
    documents=json.loads(path.read_text(encoding='utf-8').replace('2026-02-11','2026-02-10'))['documents']
    write_snapshot_fixture_manifest(folder,documents)
    with pytest.raises(live.LiveRunError, match='stale_snapshot'):
        run(roots)
    assert previous.read_bytes() == content
    assert len(list(roots[1].iterdir())) == 1


@pytest.mark.parametrize('stage', ['engine', 'write'])
def test_failure_leaves_no_output(roots, monkeypatch, stage):
    snapshot(roots[0], 'first')
    def broken(*args, **kwargs):
        if stage == 'write':
            args[1].parent.mkdir(parents=True, exist_ok=True)
            args[1].write_text('partial', encoding='utf-8')
        raise RuntimeError('SECRET BODY')
    monkeypatch.setattr(live, 'build_freshness' if stage == 'engine' else 'write_json', broken)
    with pytest.raises(live.LiveRunError) as error:
        run(roots, FakeClient())
    assert 'SECRET BODY' not in str(error.value)
    assert not roots[1].exists() or not list(roots[1].iterdir())


def test_no_result_writes_nothing(roots):
    folder = snapshot(roots[0], 'first')
    # R1 이후 초안 대상이 없는 경우만 정상적인 결과 없음이다.
    (folder / 'sample-policy.md').unlink()
    manifest = folder / 'manifest.json'
    payload = json.loads(manifest.read_text(encoding='utf-8'))
    del payload['documents']['sample-policy']
    manifest.write_text(json.dumps(payload), encoding='utf-8')
    class EmptyCollector(SuccessfulCollection):
        def cases(self, as_of):
            return []
    assert live.run_live(*roots, EmptyCollector(), {'version': 'synthetic', 'template': 'v3.1'}, None, {}, rules_version='synthetic') is None
    assert not roots[1].exists()


def test_paths_outside_out_and_linked_inputs_are_rejected(roots, tmp_path):
    snapshot(roots[0], 'first')
    with pytest.raises(live.LiveRunError, match='invalid_path'):
        live.load_observations(tmp_path)
    with pytest.raises(live.LiveRunError, match='invalid_path'):
        live.run_live(roots[0], tmp_path, SyntheticCollector(), {}, None, {}, rules_version='synthetic')
    symlink_or_skip(roots[0] / 'first' / 'leak.md', tmp_path / 'secret.md')
    with pytest.raises(live.LiveRunError, match='invalid_path'):
        run(roots)


def test_latest_run_does_not_fall_back_from_corrupt_latest(roots):
    snapshot(roots[0], 'first')
    previous = run(roots, FakeClient())
    bad = roots[1] / '99999999T999999' / '2026-02-11'
    bad.mkdir(parents=True)
    (bad / 'freshness.json').write_text('SECRET BODY', encoding='utf-8')
    state = previous.parent.parent / '_policy.json'
    (bad.parent / '_policy.json').write_bytes(state.read_bytes())
    with pytest.raises(live.LiveRunError, match='invalid_previous'):
        live.latest_run(roots[1], policy=live.default_access_policy())
    assert previous.exists()


def test_r7_knowledge_version_uses_notion_prefix_constant(roots, monkeypatch):
    assert live.NOTION_PREFIX == 'notion · '
    monkeypatch.setattr(live, 'NOTION_PREFIX', 'synthetic · ')
    snapshot(roots[0], 'first')
    result = read(run(roots, FakeClient()))
    assert result.knowledge_version.startswith(live.NOTION_PREFIX)


@pytest.mark.parametrize('entry,is_dir', [
    ('zz-notes', True),
    ('20260211T180000-extra', True),
    ('20260211T18000', True),
    ('zz-notes.txt', False),
    ('99999999T999999', False),
])
def test_r8_latest_run_ignores_non_run_entries(roots, entry, is_dir):
    snapshot(roots[0], 'first')
    previous = read(run(roots, FakeClient()))
    ignored = roots[1] / entry
    if is_dir:
        ignored.mkdir()
    else:
        ignored.write_text('synthetic notes', encoding='utf-8')
    assert live.latest_run(roots[1], policy=live.default_access_policy()) == previous


def test_r8_latest_run_without_run_folders_returns_none(roots):
    notes = roots[1] / 'zz-notes'
    notes.mkdir(parents=True)
    (roots[1] / '99999999T999999').write_text('synthetic notes', encoding='utf-8')
    assert live.latest_run(roots[1], policy=live.default_access_policy()) is None


def command():
    spec = importlib.util.spec_from_file_location('run_notion_freshness', Path(__file__).resolve().parents[1] / 'scripts/run_notion_freshness.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_failure_reports_only_code(roots, capsys):
    module = command()
    assert module.main(['--snapshots', str(roots[0]), '--runs', str(roots[1]),
                        '--mock', 'missing', '--drafter', 'none']) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert 'Traceback' not in captured.err and 'missing' not in captured.err


def test_decision_file_uses_existing_loader(roots):
    snapshot(roots[0], 'first')
    pid = read(run(roots, FakeClient())).proposals[0].proposal_id
    snapshot(roots[0], 'second', 11)
    decision = Decision(proposal_id=pid, decision='반영하지 않음', at=instant(11),
                        by='Synthetic HR', note=None, ref='synthetic:decision')
    path = roots[0].parent / 'decisions.jsonl'
    path.write_text(decision.model_dump_json() + '\n', encoding='utf-8')
    result = read(live.run_live(*roots, SyntheticCollector(),
                               {'version': 'synthetic', 'template': 'v3.1'}, None, path, rules_version='synthetic'))
    assert result.proposals[0].reflection.status == '반영하지 않음'
    assert result.proposals[0].reflection.decision == decision


def test_same_observation_retry_preserves_existing_result(roots):
    snapshot(roots[0], 'first')
    path = run(roots, FakeClient())
    content = path.read_bytes()
    client = FakeClient()
    assert run(roots, client) == path
    assert path.read_bytes() == content and not client.calls


def test_output_links_rejected_without_writing_outside(roots, tmp_path):
    snapshot(roots[0], 'first')
    outside = tmp_path / 'outside'
    outside.mkdir()
    symlink_or_skip(roots[1], outside, target_is_directory=True)
    with pytest.raises(live.LiveRunError, match='invalid_path'):
        run(roots, FakeClient())
    assert not list(outside.iterdir())


def test_cli_success_is_printed_after_publication(roots, tmp_path, capsys, monkeypatch):
    snapshot(roots[0], 'first')
    mock = tmp_path / 'mock'
    mock.mkdir()
    # 기존 SyntheticCollector를 JSON으로 옮겨 CLI의 실제 MockCollector도 검증한다.
    collector = SyntheticCollector()
    (mock / 'cases.json').write_text(json.dumps([collector.cases(instant())[0].model_dump(mode='json')]), encoding='utf-8')
    (mock / 'events.jsonl').write_text(collector.events(None, None, None)[0].model_dump_json() + '\n', encoding='utf-8')
    for name in ('distractors.jsonl', 'checklist.jsonl'):
        (mock / name).write_text('', encoding='utf-8')
    module = command()
    monkeypatch.setattr(module, 'CachedClient', lambda inner, path: FakeClient())
    assert module.main(['--snapshots', str(roots[0]), '--runs', str(roots[1]),
                        '--mock', str(mock), '--drafter', 'cached']) == 0
    captured = capsys.readouterr()
    result_path = Path(captured.out.strip().removeprefix('freshness: '))
    assert result_path.is_file() and read(result_path).as_of == instant()
    assert not captured.err


def test_cli_cached_is_default_and_does_not_create_real_client(roots, monkeypatch):
    module = command()
    seen = {}
    monkeypatch.setattr(module, 'MockCollector', lambda path: SyntheticCollector())
    def forbidden(*args, **kwargs):
        pytest.fail('real client must not be created')
    monkeypatch.setattr(module, 'AnthropicDraftClient', forbidden)
    def cached(inner, path):
        seen.update(inner=inner, path=path)
        return FakeClient()
    monkeypatch.setattr(module, 'CachedClient', cached)
    snapshot(roots[0], 'first')
    mock = roots[0].parent / 'mock'
    assert module.main(['--snapshots', str(roots[0]), '--runs', str(roots[1]), '--mock', str(mock)]) == 0
    assert seen == {'inner': None, 'path': mock / 'llm_cache'}


class NoEventCollector(SyntheticCollector):
    def events(self, case, since, until):
        return []


@pytest.mark.parametrize('mode', ['none', 'cache_miss', 'client_error', 'invalid'])
@pytest.mark.parametrize('events', [True, False])
def test_r1_incomplete_drafts_fail_and_can_retry(roots, mode, events):
    snapshot(roots[0], 'first', 11)
    collector = SyntheticCollector() if events else NoEventCollector()
    client = CachedClient(None, roots[0].parent / 'data/mock/llm_cache') if mode == 'cache_miss' else FakeClient('{"drafts": []}')
    if mode == 'client_error':
        class BrokenClient(FakeClient):
            def complete(self, system, user):
                raise RuntimeError('synthetic failure')
        client = BrokenClient()
    elif mode == 'invalid':
        client = FakeClient('invalid')
    drafter = None if mode == 'none' else Drafter(client)
    with pytest.raises(live.LiveRunError, match='sample-policy: draft_incomplete'):
        live.run_live(*roots, collector, {'version': 'synthetic', 'template': 'v3.1'}, drafter, {}, rules_version='synthetic')
    assert not roots[1].exists()
    client = FakeClient()
    path = live.run_live(*roots, collector, {'version': 'synthetic', 'template': 'v3.1'}, Drafter(client), {}, rules_version='synthetic')
    assert read(path).proposals and len(client.calls) == 1


def test_r2_r4_first_observation_catches_up_then_reflects_without_events(roots):
    snapshot(roots[0], 'first', 11)
    client = FakeClient()
    first = read(live.run_live(*roots, NoEventCollector(), {'version': 'synthetic', 'template': 'v3.1'}, Drafter(client), {}, rules_version='synthetic'))
    assert first.proposals and not first.signals
    assert first.proposals[0].target.version == 'v3.1'
    snapshot(roots[0], 'second', 12, 'v3.2', '2026-02-12', 'safer setup')
    second = read(live.run_live(*roots, NoEventCollector(), {'version': 'synthetic', 'template': 'v3.1'}, Drafter(client), {}, rules_version='synthetic'))
    assert second.proposals[0].proposal_id == first.proposals[0].proposal_id
    assert second.proposals[0].reflection.status == '반영됨'
    assert len(client.calls) == 1


def test_r3_cli_no_result_is_explicit(roots, monkeypatch, capsys):
    module = command()
    monkeypatch.setattr(module, 'MockCollector', lambda path: NoEventCollector())
    monkeypatch.setattr(module, 'run_live', lambda *args, **kwargs: None)
    assert module.main(['--mock', 'synthetic', '--drafter', 'none']) == 0
    captured = capsys.readouterr()
    assert captured.out == 'freshness: no_result\n' and not captured.err


def test_r5_symlink_unavailable_is_skipped(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError('synthetic Windows restriction')
    monkeypatch.setattr(Path, 'symlink_to', unavailable)
    with pytest.raises(pytest.skip.Exception):
        symlink_or_skip(tmp_path / 'link', tmp_path / 'target')


def test_r6_rules_version_passed_to_engine(roots, monkeypatch):
    snapshot(roots[0], 'first')
    original = live.build_freshness
    seen = {}
    def capture(*args, **kwargs):
        seen.update(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(live, 'build_freshness', capture)
    path = live.run_live(*roots, SyntheticCollector(), {}, Drafter(FakeClient()), {},
                         rules_version='synthetic supplied version')
    assert read(path).rules_version == seen['rules_version'] == 'synthetic supplied version'


def test_r6_coded_failure_logs_exception_type_only(roots, monkeypatch, caplog):
    snapshot(roots[0], 'first')
    def broken(*args, **kwargs):
        raise RuntimeError('SECRET BODY')
    monkeypatch.setattr(live, 'build_freshness', broken)
    with caplog.at_level('DEBUG', logger='recon.notion_live'):
        with pytest.raises(live.LiveRunError, match='engine_failed'):
            run(roots)
    messages = [record.getMessage() for record in caplog.records if record.name == 'recon.notion_live']
    assert 'RuntimeError' in messages
    assert all(message in ('RuntimeError', 'LiveRunError') for message in messages)
    assert 'SECRET BODY' not in caplog.text


def test_r6_no_eval_import_and_public_annotations():
    import ast
    import inspect
    tree = ast.parse(Path(live.__file__).read_text(encoding='utf-8'))
    assert not any(isinstance(node, ast.ImportFrom) and (node.module or '').startswith('eval')
                   for node in ast.walk(tree))
    for function in (live.load_observations, live.fold, live.latest_run, live.run_live, command().main):
        signature = inspect.signature(function)
        assert signature.return_annotation is not inspect.Signature.empty
        assert all(parameter.annotation is not inspect.Signature.empty
                   for parameter in signature.parameters.values())


def test_r1_new_unlinked_version_failure_preserves_previous_and_retries(roots):
    snapshot(roots[0], 'first')
    previous = run(roots, FakeClient())
    original_bytes = previous.read_bytes()
    folder = snapshot(roots[0], 'second', 11)
    policy = folder / 'sample-policy.md'
    policy.write_text(policy.read_text(encoding='utf-8').replace('version: v1', 'version: v2')
                      .replace('effective_from: \'2026-02-10\'', 'effective_from: \'2026-02-11\''),
                      encoding='utf-8')
    with pytest.raises(live.LiveRunError, match='sample-policy: draft_incomplete'):
        run(roots, FakeClient('invalid'))
    assert previous.read_bytes() == original_bytes
    assert [path.name for path in roots[1].iterdir()] == ['20260210T180000']
    result = read(run(roots, FakeClient()))
    assert {p.source.version for p in result.proposals} == {'v1', 'v2'}


def test_r1_cli_none_fails_without_success_output(roots, monkeypatch, capsys):
    snapshot(roots[0], 'first')
    module = command()
    monkeypatch.setattr(module, 'MockCollector', lambda path: SyntheticCollector())
    assert module.main(['--snapshots', str(roots[0]), '--runs', str(roots[1]),
                        '--mock', 'synthetic', '--drafter', 'none']) == 1
    captured = capsys.readouterr()
    assert captured.out == '' and captured.err == 'sample-policy: draft_incomplete\n'
    assert not roots[1].exists()


@pytest.mark.parametrize('events', [True, False])
def test_empty_response_is_success_and_retry_depends_on_saved_result(roots, events):
    snapshot(roots[0], 'first', 11)
    collector = SyntheticCollector() if events else NoEventCollector()
    client = FakeClient('{"drafts": []}')
    drafter = Drafter(client)
    args = (*roots, collector, {'version': 'synthetic', 'template': 'v3.1'}, drafter, {})
    path = live.run_live(*args, rules_version='synthetic')
    if events:
        assert path is not None and not read(path).proposals
    else:
        assert path is None and not roots[1].exists()
    snapshot(roots[0], 'second', 12)
    live.run_live(*args, rules_version='synthetic')
    assert len(client.calls) == (1 if events else 2)


def test_mixed_empty_and_valid_sources_are_saved(roots):
    folder = snapshot(roots[0], 'first', 11)
    policy = folder / 'sample-policy.md'
    other = folder / 'second-policy.md'
    other.write_text(policy.read_text(encoding='utf-8').replace('sample-policy', 'second-policy'),
                     encoding='utf-8', newline='\n')
    manifest_path = folder / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['documents']['second-policy'] = manifest['documents']['sample-policy']
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8', newline='\n')
    class MixedClient(FakeClient):
        def complete(self, system, user):
            self.calls.append((system, user))
            return '{"drafts": []}' if 'second-policy' in user else self.response
    client = MixedClient()
    path = live.run_live(*roots, NoEventCollector(), {'version': 'synthetic', 'template': 'v3.1'},
                         Drafter(client), {}, rules_version='synthetic')
    assert {p.source.doc_id for p in read(path).proposals} == {'sample-policy'}
    assert len(client.calls) == 2


def test_saved_mixed_results_do_not_retry_empty_source(roots):
    folder = snapshot(roots[0], 'first', 11)
    policy = folder / 'sample-policy.md'
    (folder / 'second-policy.md').write_text(
        policy.read_text(encoding='utf-8').replace('sample-policy', 'second-policy'),
        encoding='utf-8', newline='\n')
    manifest_path = folder / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['documents']['second-policy'] = manifest['documents']['sample-policy']
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8', newline='\n')
    class MixedClient(FakeClient):
        def complete(self, system, user):
            self.calls.append((system, user))
            return '{"drafts": []}' if 'second-policy' in user else self.response
    client = MixedClient()
    args = (*roots, NoEventCollector(), {'version': 'synthetic', 'template': 'v3.1'}, Drafter(client), {})
    assert live.run_live(*args, rules_version='synthetic') is not None
    snapshot(roots[0], 'second', 12)
    assert live.run_live(*args, rules_version='synthetic') is not None
    assert len(client.calls) == 2


def test_old_empty_result_does_not_mask_new_failure(roots):
    snapshot(roots[0], 'first', 11)
    client = FakeClient('{"drafts": []}')
    drafter = Drafter(client)
    args = (*roots, NoEventCollector(), {'version': 'synthetic', 'template': 'v3.1'}, drafter, {})
    assert live.run_live(*args, rules_version='synthetic') is None
    client.response = 'invalid'
    with pytest.raises(live.LiveRunError, match='sample-policy: draft_incomplete'):
        live.run_live(*args, rules_version='synthetic')


def test_valid_envelope_with_only_rejected_candidates_is_empty(roots):
    snapshot(roots[0], 'first', 11)
    client = FakeClient('{"drafts": [{"op": "invalid"}]}')
    assert live.run_live(*roots, NoEventCollector(), {'version': 'synthetic', 'template': 'v3.1'},
                         Drafter(client), {}, rules_version='synthetic') is None


@pytest.mark.parametrize('failure', ['prompt', 'context'])
def test_context_and_prompt_failures_are_incomplete(roots, monkeypatch, failure):
    import recon.drafter as module
    from recon.context import ContextError
    snapshot(roots[0], 'first', 11)
    def fail(*args, **kwargs):
        raise OSError('synthetic') if failure == 'prompt' else ContextError('knowledge_access_denied')
    monkeypatch.setattr(module, 'build_draft_context', fail)
    with pytest.raises(live.LiveRunError, match='sample-policy: draft_incomplete'):
        live.run_live(*roots, NoEventCollector(), {'version': 'synthetic', 'template': 'v3.1'},
                      Drafter(FakeClient()), {}, rules_version='synthetic')
    assert not roots[1].exists()


def test_rejected_only_is_success_with_source_warning(roots, caplog):
    snapshot(roots[0], 'first', 11)
    drafter = Drafter(FakeClient('{"drafts": [{"op": "invalid"}]}'))
    assert live.run_live(*roots, NoEventCollector(), {'version': 'synthetic', 'template': 'v3.1'},
                         drafter, {}, rules_version='synthetic') is None
    assert drafter.rejected_only == 1
    assert 'draft_rejected_only source=sample-policy@v1' in caplog.text


@pytest.mark.parametrize('new_observation', [False, True])
def test_r26_policy_reduction_rejects_previous_disk_result(roots, monkeypatch, new_observation):
    from recon.access import load_access_policy
    policy_path = roots[0].parent / 'sources.yaml'
    policy_path.write_text('sources: {gmail: [received], chat: [space_post]}', encoding='utf-8', newline='\n')
    monkeypatch.setattr(live, 'default_access_policy', lambda: load_access_policy(policy_path))
    snapshot(roots[0], 'first')
    previous = run(roots, FakeClient())
    assert read(previous).signals[0].channel == 'gmail'
    original = previous.read_bytes()
    policy_path.write_text('sources: {chat: [space_post]}', encoding='utf-8', newline='\n')
    if new_observation:
        snapshot(roots[0], 'second', 11)
    def forbidden(*args, **kwargs):
        pytest.fail('policy mismatch must stop before reusing results or recomputing drafts')
    monkeypatch.setattr(live, 'build_freshness', forbidden)
    monkeypatch.setattr(live, 'read_freshness', forbidden)
    with pytest.raises(live.LiveRunError, match='^policy_changed$'):
        run(roots, FakeClient())
    assert previous.read_bytes() == original
    assert list(roots[1].rglob('freshness.json')) == [previous]
    assert [p.name for p in roots[1].iterdir()] == ['20260210T180000']


@pytest.mark.parametrize('failure,code', [('missing', 'policy_unverified'), ('json', 'policy_unverified'),
                                         ('shape', 'policy_unverified'), ('unreadable', 'policy_unverified'),
                                         ('changed', 'policy_changed')])
def test_r26_unverified_policy_fails_closed_even_for_same_folder(roots, monkeypatch, failure, code):
    snapshot(roots[0], 'first')
    previous = run(roots, FakeClient())
    original = previous.read_bytes()
    state = previous.parent.parent / '_policy.json'
    if failure == 'missing':
        state.unlink(missing_ok=True)
    elif failure == 'json':
        state.write_text('synthetic broken JSON', encoding='utf-8', newline='\n')
    elif failure == 'shape':
        state.write_text('{"policy_sha256": 1}', encoding='utf-8', newline='\n')
    elif failure == 'changed':
        state.write_text(json.dumps({'policy_sha256': '0' * 64}), encoding='utf-8', newline='\n')
    else:
        read_text = Path.read_text
        def denied(path, *args, **kwargs):
            if path == state:
                raise PermissionError('synthetic inaccessible state')
            return read_text(path, *args, **kwargs)
        monkeypatch.setattr(Path, 'read_text', denied)
    def forbidden(*args, **kwargs):
        pytest.fail('unverified policy must stop before reuse or recomputation')
    monkeypatch.setattr(live, 'build_freshness', forbidden)
    monkeypatch.setattr(live, 'read_freshness', forbidden)
    with pytest.raises(live.LiveRunError, match=f'^{code}$') as error:
        run(roots, FakeClient())
    assert 'synthetic' not in str(error.value)
    assert previous.read_bytes() == original
    assert list(roots[1].rglob('freshness.json')) == [previous]


def test_r26_same_normalized_policy_is_published_atomically_and_reused(roots, monkeypatch):
    from recon.access import load_access_policy
    policy_path = roots[0].parent / 'sources.yaml'
    policy_path.write_text('sources: {gmail: [received], chat: [space_post]}', encoding='utf-8', newline='\n')
    monkeypatch.setattr(live, 'default_access_policy', lambda: load_access_policy(policy_path))
    rename = Path.rename
    published = []
    def publish(path, destination):
        state = path / '_policy.json'
        payload = json.loads(state.read_text(encoding='utf-8'))
        assert set(payload) == {'policy_sha256'}
        assert len(payload['policy_sha256']) == 64
        assert len(list(path.glob('*/freshness.json'))) == 1
        published.append(destination)
        return rename(path, destination)
    monkeypatch.setattr(Path, 'rename', publish)
    snapshot(roots[0], 'first')
    first = run(roots, FakeClient())
    state = first.parent.parent / '_policy.json'
    original_state, original_result = state.read_bytes(), first.read_bytes()
    policy_path.write_text('sources:\n  chat: [space_post]\n  gmail: [received, received]\n', encoding='utf-8', newline='\n')
    client = FakeClient()
    assert run(roots, client) == first
    assert not client.calls
    assert state.read_bytes() == original_state and first.read_bytes() == original_result
    assert published == [first.parent.parent]


def test_r26_policy_state_write_failure_cannot_publish_partial_run(roots, monkeypatch):
    snapshot(roots[0], 'first')
    write_text = Path.write_text
    def fail_state(path, *args, **kwargs):
        if path.name == '_policy.json':
            raise PermissionError('synthetic state write failure')
        return write_text(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'write_text', fail_state)
    with pytest.raises(live.LiveRunError, match='^write_failed$'):
        run(roots, FakeClient())
    assert not roots[1].exists() or not list(roots[1].iterdir())



def test_r27_1_latest_run_requires_keyword_policy(roots):
    with pytest.raises(TypeError, match='policy'):
        live.latest_run(roots[1])
    with pytest.raises(TypeError):
        live.latest_run(roots[1], live.default_access_policy())



def test_r27_2_public_policy_writer_round_trips_normalized_policy(roots):
    from recon.access import AccessPolicy
    folder = roots[1] / 'synthetic'
    folder.mkdir(parents=True)
    policy = AccessPolicy(frozenset({('gmail', 'received'), ('chat', 'space_post')}))
    live.write_policy_state(folder, policy)
    state = folder / '_policy.json'
    original = state.read_bytes()
    payload = json.loads(state.read_text(encoding='utf-8'))
    assert set(payload) == {'policy_sha256'}
    assert len(payload['policy_sha256']) == 64
    assert original.endswith(b'\n') and b'\r' not in original
    equivalent = AccessPolicy(frozenset(reversed(sorted(policy.allowed))))
    live.write_policy_state(folder, equivalent)
    assert state.read_bytes() == original
    with pytest.raises(live.LiveRunError, match='^invalid_path$'):
        live.write_policy_state(roots[1].parent.parent, policy)


@pytest.mark.parametrize('producer', ['live', 'trace_fixture'])
def test_r27_2_producers_share_public_policy_writer(roots, monkeypatch, producer):
    from eval import equivalence_trace
    writer = live.write_policy_state
    calls = []
    def tracked(folder, policy):
        calls.append((folder, policy))
        writer(folder, policy)
    if producer == 'live':
        monkeypatch.setattr(live, 'write_policy_state', tracked)
        snapshot(roots[0], 'first')
        result = run(roots, FakeClient())
        folder = result.parent.parent
    else:
        monkeypatch.setattr(equivalence_trace, 'write_policy_state', tracked)
        equivalence_trace._seed_runs(roots[1])
        folder = roots[1] / '20261117T180000'
    assert len(calls) == 1
    assert calls[0][1] == live.default_access_policy()
    assert (folder / '_policy.json').is_file()
    assert live.latest_run(roots[1], policy=live.default_access_policy()) is not None



@pytest.mark.parametrize('change,code', [('missing', 'policy_unverified'),
                                         ('extra_key', 'policy_unverified'),
                                         ('expanded', 'policy_changed')])
def test_r27_3_latest_run_direct_rejects_unverified_or_expanded_policy(roots, monkeypatch, change, code):
    from recon.access import AccessPolicy
    policy = AccessPolicy(frozenset({('gmail', 'received')}))
    monkeypatch.setattr(live, 'default_access_policy', lambda: policy)
    snapshot(roots[0], 'first')
    previous = run(roots, FakeClient())
    original = previous.read_bytes()
    state = previous.parent.parent / '_policy.json'
    if change == 'missing':
        state.unlink()
    elif change == 'extra_key':
        payload = json.loads(state.read_text(encoding='utf-8'))
        payload['synthetic_extra'] = True
        state.write_text(json.dumps(payload), encoding='utf-8', newline='\n')
    else:
        policy = AccessPolicy(policy.allowed | {('chat', 'space_post')})
    reads = []
    read_freshness = live.read_freshness
    def tracked(path):
        reads.append(path)
        return read_freshness(path)
    monkeypatch.setattr(live, 'read_freshness', tracked)
    with pytest.raises(live.LiveRunError, match=f'^{code}$'):
        live.latest_run(roots[1], policy=policy)
    assert reads == []
    assert previous.read_bytes() == original
    assert list(roots[1].rglob('freshness.json')) == [previous]


@pytest.mark.parametrize('older_bad,latest_bad', [(True, False), (False, True)])
def test_r27_3_latest_run_verifies_only_latest_folder(roots, monkeypatch, older_bad, latest_bad):
    snapshot(roots[0], 'first')
    older = run(roots, FakeClient())
    snapshot(roots[0], 'second', 11)
    latest = run(roots, FakeClient())
    for path, bad in ((older, older_bad), (latest, latest_bad)):
        if bad:
            (path.parent.parent / '_policy.json').unlink()
    reads = []
    read_text = Path.read_text
    def tracked(path, *args, **kwargs):
        if path.name == '_policy.json':
            reads.append(path)
        return read_text(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', tracked)
    if latest_bad:
        with pytest.raises(live.LiveRunError, match='^policy_unverified$'):
            live.latest_run(roots[1], policy=live.default_access_policy())
    else:
        assert live.latest_run(roots[1], policy=live.default_access_policy()) == read(latest)
    assert reads == [latest.parent.parent / '_policy.json']
    assert older.exists() and latest.exists()
