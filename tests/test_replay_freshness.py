"""E8-05 리플레이 연결: 가짜 수집기와 tmp_path 출력만 쓴다."""
from datetime import date
from pathlib import Path

from test_drafter import FakeClient, kb, no_network
from test_proposals import SyntheticCollector, assert_daily_proposals
from eval import baseline
from eval.replay import replay
from recon.drafter import Drafter
from recon.knowledge import KnowledgeBase, KnowledgeError
from recon.output import freshness_path, read_freshness, status_path

import pytest
import yaml


@pytest.fixture(autouse=True)
def isolate_default_decisions(tmp_path, monkeypatch):
    """개발자 로컬 결정 파일 대신 합성 테스트의 빈 경로만 읽는다."""
    from eval import replay as module
    original = module.load_decisions
    def load(path, as_of):
        selected = tmp_path / 'absent-decisions.jsonl' if path == module.ROOT / module.DEFAULT_DECISIONS else path
        return original(selected, as_of)
    monkeypatch.setattr(module, 'load_decisions', load)


def test_replay_freshness_roundtrip_and_status_bytes_unchanged(tmp_path, kb):
    client = FakeClient()
    rules = {"version": "synthetic", "template": "v1", "items": [], "roles": {}}
    for label, knowledge in (("plain", None), ("draft", kb), ("empty", KnowledgeBase(()))):
        replay(SyntheticCollector(), rules, date(2026, 2, 10), date(2026, 2, 11),
               runner=baseline.run, runner_name="baseline", run_dir=tmp_path / label,
               kb=knowledge, drafter=Drafter(client))
    for day in (date(2026, 2, 10), date(2026, 2, 11)):
        assert status_path(day, tmp_path / "plain").read_bytes() == status_path(day, tmp_path / "draft").read_bytes()
        assert not freshness_path(day, tmp_path / "plain").exists()
        assert not freshness_path(day, tmp_path / "empty").exists()
    first = read_freshness(freshness_path(date(2026, 2, 10), tmp_path / "draft"))
    second = read_freshness(freshness_path(date(2026, 2, 11), tmp_path / "draft"))
    assert_daily_proposals(first.proposals, second.proposals, date(2026, 2, 11))
    assert len(client.calls) == 1


@pytest.mark.parametrize("mode", ["none", "cached", "anthropic"])
def test_cli_drafter_modes_use_synthetic_paths_only(tmp_path, kb, monkeypatch, mode):
    from eval import replay as module
    root = tmp_path / "root"
    mock = root / "data/mock"
    mock.mkdir(parents=True)
    (mock / "cases.json").write_text("[]", encoding="utf-8")
    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text(yaml.safe_dump({"version": "synthetic", "template": "v1", "items": []}), encoding="utf-8")
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "RULES_PATH", rules_path)
    monkeypatch.setattr(module, "MockCollector", lambda path, **kwargs: SyntheticCollector())
    monkeypatch.setattr(module, "load_knowledge", lambda path, **kwargs: kb)
    client = FakeClient()
    monkeypatch.setattr(module, "AnthropicClient", lambda: client)
    arguments = ["--runner", "baseline", "--from", "2026-02-10", "--to", "2026-02-11",
                 "--out", str(root / "out/output"), "--knowledge", str(tmp_path)]
    if mode != "none":
        arguments.extend(["--drafter", mode])
    assert module.main(arguments) == 0
    result = read_freshness(freshness_path(date(2026, 2, 11), root / "out/output"))
    assert bool(result.proposals) == (mode == "anthropic")
    assert len(client.calls) == (1 if mode == "anthropic" else 0)
    assert bool(list((mock / "llm_cache").glob("*.json"))) == (mode == "anthropic")


def test_cli_without_knowledge_preserves_status(tmp_path, monkeypatch):
    from eval import replay as module
    mock = tmp_path / "data/mock"
    mock.mkdir(parents=True)
    (mock / "cases.json").write_text("[]", encoding="utf-8")
    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text(yaml.safe_dump({"version": "synthetic", "template": "v1", "items": []}), encoding="utf-8")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "RULES_PATH", rules_path)
    monkeypatch.setattr(module, "MockCollector", lambda path, **kwargs: SyntheticCollector())
    assert module.main(["--runner", "baseline", "--from", "2026-02-10", "--to", "2026-02-10",
                        "--out", str(tmp_path / "out/output")]) == 0
    assert status_path(date(2026, 2, 10), tmp_path / "out/output").exists()
    assert not freshness_path(date(2026, 2, 10), tmp_path / "out/output").exists()


def test_r1_cli_uses_draft_adapter(tmp_path, monkeypatch):
    from eval import replay as module
    from recon.drafter import AnthropicDraftClient
    monkeypatch.setattr(module, "ROOT", tmp_path)
    drafter = module._make_drafter("anthropic")
    assert isinstance(drafter.client.inner, AnthropicDraftClient)


def test_r1_bad_knowledge_stops_and_preserves_existing_status(tmp_path, monkeypatch, caplog, capsys):
    from eval import replay as module
    mock = tmp_path / "data/mock"
    mock.mkdir(parents=True)
    (mock / "cases.json").write_text("[]", encoding="utf-8")
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "broken.md").write_text("PRIVATE BAD KNOWLEDGE", encoding="utf-8")
    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text(yaml.safe_dump({"version": "synthetic", "template": "v1", "items": []}), encoding="utf-8")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "RULES_PATH", rules_path)
    monkeypatch.setattr(module, "MockCollector", lambda path, **kwargs: SyntheticCollector())
    output = tmp_path / "out/output"
    for day in (date(2026, 2, 10), date(2026, 2, 11)):
        path = status_path(day, output)
        path.parent.mkdir(parents=True)
        path.write_text("Synthetic existing status", encoding="utf-8", newline="\n")
    before = {p.relative_to(output): p.read_bytes() for p in output.rglob('*') if p.is_file()}
    assert module.main(["--runner", "baseline", "--from", "2026-02-10", "--to", "2026-02-11",
                        "--knowledge", str(knowledge), "--out", str(output)]) == 1
    assert {p.relative_to(output): p.read_bytes() for p in output.rglob('*') if p.is_file()} == before
    for day in (date(2026, 2, 10), date(2026, 2, 11)):
        assert status_path(day, output).exists()
        assert not freshness_path(day, output).exists()
    captured = capsys.readouterr()
    assert captured.err == "knowledge_unavailable\n"
    assert "PRIVATE BAD KNOWLEDGE" not in captured.out + captured.err + caplog.text



@pytest.mark.parametrize("exception", [ValueError, KnowledgeError])
def test_r1_freshness_failure_preserves_status_and_previous_result(tmp_path, kb, monkeypatch, caplog, exception):
    from eval import replay as module
    original, previous = module.build_freshness, []
    def sometimes_broken(*args, **kwargs):
        previous.append(kwargs["prev"])
        if args[3].day == 11:
            raise exception("PRIVATE FRESHNESS ERROR")
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "build_freshness", sometimes_broken)
    rules = {"version": "synthetic", "template": "v1", "items": []}
    bundle = replay(SyntheticCollector(), rules, date(2026, 2, 10), date(2026, 2, 12),
                    runner=baseline.run, runner_name="baseline", run_dir=tmp_path,
                    kb=kb, drafter=Drafter(FakeClient()))
    assert len(bundle.days) == 3 and status_path(date(2026, 2, 11), tmp_path).exists()
    assert not freshness_path(date(2026, 2, 11), tmp_path).exists()
    assert previous[1] is previous[2] and previous[1] is not None
    assert_daily_proposals(previous[1].proposals,
                           read_freshness(freshness_path(date(2026, 2, 12), tmp_path)).proposals,
                           date(2026, 2, 12))
    assert "freshness_build_failed" in caplog.text and "PRIVATE FRESHNESS ERROR" not in caplog.text


@pytest.mark.parametrize("exception", [ValueError, KnowledgeError])
def test_r1_load_boundary_fails_without_exception_payload(tmp_path, monkeypatch, caplog, exception):
    from eval import replay as module
    def broken(path, **kwargs):
        raise exception("PRIVATE LOADER ERROR")
    monkeypatch.setattr(module, "load_knowledge", broken)
    with pytest.raises(KnowledgeError, match="^knowledge_unavailable$"):
        module._load_freshness_knowledge(tmp_path)
    assert "PRIVATE LOADER ERROR" not in caplog.text


def test_r1_replay_internal_error_is_not_silenced(tmp_path, kb, monkeypatch):
    from eval import replay as module
    def broken(*args, **kwargs):
        raise RuntimeError("synthetic internal bug")
    monkeypatch.setattr(module, "build_freshness", broken)
    rules = {"version": "synthetic", "template": "v1", "items": []}
    with pytest.raises(RuntimeError, match="synthetic internal bug"):
        replay(SyntheticCollector(), rules, date(2026, 2, 10), date(2026, 2, 10),
               runner=baseline.run, runner_name="baseline", run_dir=tmp_path, kb=kb)


def test_e806_two_day_reflection_and_decisions_path(tmp_path):
    import json
    from test_reflection import document, HEADER, instant
    from test_drafter import draft, check
    from recon.output import Decision
    from recon.knowledge import KnowledgeBase
    knowledge = KnowledgeBase((
        document('v1', 1, 11, '## Alpha\n' + HEADER + '| ON-01 | Setup | HR | original |\n', id_='onboarding-checklist'),
        document('v2', 11, None, '## Alpha\n' + HEADER + '| ON-01 | Setup | HR | safer setup |\n', id_='onboarding-checklist'),
        document('v1', 10, None, 'Synthetic policy safer setup', ('ON-01',), 'sample-policy')))
    knowledge = KnowledgeBase(tuple(type(d).model_validate(d.model_dump() | {"access_scope": "llm_allowed"})
                                    for d in knowledge.docs))
    response = json.dumps({"drafts": [draft(check=check(fields={"비고": "safer setup"}))]})
    client = FakeClient(response)
    rules = {'version': 'synthetic', 'template': 'v1', 'items': [], 'roles': {}}
    replay(SyntheticCollector(), rules, date(2026, 2, 10), date(2026, 2, 11),
           runner=baseline.run, runner_name='baseline', run_dir=tmp_path / 'draft',
           kb=knowledge, drafter=Drafter(client), decisions_path=tmp_path / 'absent.jsonl')
    first = read_freshness(freshness_path(date(2026, 2, 10), tmp_path / 'draft'))
    second = read_freshness(freshness_path(date(2026, 2, 11), tmp_path / 'draft'))
    assert first.proposals[0].reflection.status == '남음'
    assert second.proposals[0].reflection.status == '반영됨'
    assert second.summary.reflection['반영됨'] == 1
    assert len(client.calls) == 1
    p = second.proposals[0]
    path = tmp_path / 'decisions.jsonl'
    path.write_text(Decision(proposal_id=p.proposal_id, decision='반영하지 않음', by='Synthetic owner',
                             at=instant(11), note=None, ref='synthetic:decision').model_dump_json(), encoding='utf-8')
    replay(SyntheticCollector(), rules, date(2026, 2, 10), date(2026, 2, 11),
           runner=baseline.run, runner_name='baseline', run_dir=tmp_path / 'decided',
           kb=knowledge, drafter=Drafter(FakeClient(response)), decisions_path=path)
    decided = read_freshness(freshness_path(date(2026, 2, 11), tmp_path / 'decided'))
    assert decided.proposals[0].reflection.status == '반영하지 않음'
    for day in (date(2026, 2, 10), date(2026, 2, 11)):
        assert status_path(day, tmp_path / 'draft').read_bytes() == status_path(day, tmp_path / 'decided').read_bytes()


def test_e806_cli_decisions_default_and_override(tmp_path):
    from eval.replay import ROOT, _arguments
    from recon.reflection import DEFAULT_DECISIONS
    assert _arguments([]).decisions == ROOT / DEFAULT_DECISIONS
    path = tmp_path / 'custom.jsonl'
    assert _arguments(['--decisions', str(path)]).decisions == path


@pytest.mark.parametrize('override', [False, True])
def test_e806_replay_loads_decisions_daily_with_selected_path(tmp_path, kb, monkeypatch, override):
    from eval import replay as module
    from test_proposals import instant
    from recon.reflection import DEFAULT_DECISIONS
    calls = []
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    def load(path, as_of):
        calls.append((path, as_of))
        return {}
    monkeypatch.setattr(module, 'load_decisions', load)
    custom = tmp_path / 'synthetic-custom.jsonl'
    replay(SyntheticCollector(), {'version': 'synthetic', 'template': 'v1', 'items': []},
           date(2026, 2, 10), date(2026, 2, 11), runner=baseline.run, runner_name='baseline',
           run_dir=tmp_path / 'output', kb=kb, decisions_path=custom if override else None)
    selected = custom if override else tmp_path / DEFAULT_DECISIONS
    assert calls == [(selected, instant(10)), (selected, instant(11))]


@pytest.mark.parametrize('selection', ['outside', 'traversal', 'symlink', 'default', 'inside'])
def test_r2_cli_decisions_resolved_and_confined_to_data(
        tmp_path, monkeypatch, capsys, selection, symlink_or_skip):
    from eval import replay as module
    from types import SimpleNamespace
    root = tmp_path / 'root'
    mock = root / 'data' / 'mock'
    mock.mkdir(parents=True)
    (mock / 'cases.json').write_text('[]', encoding='utf-8')
    rules_path = tmp_path / 'rules.yaml'
    rules_path.write_text('items: []', encoding='utf-8')
    outside = tmp_path / 'outside.jsonl'
    link = mock / 'link.jsonl'
    if selection == 'symlink':
        symlink_or_skip(link, outside)
    choices = {'outside': outside, 'traversal': Path('data/../outside.jsonl'),
               'symlink': link, 'inside': Path('data/mock/../mock/custom.jsonl')}
    monkeypatch.chdir(root)
    monkeypatch.setattr(module, 'ROOT', root)
    monkeypatch.setattr(module, 'RULES_PATH', rules_path)
    monkeypatch.setattr(module, 'MockCollector', lambda path, **kwargs: SyntheticCollector())
    monkeypatch.setattr(module, '_load_freshness_knowledge', lambda path, **kwargs: None)
    calls = []
    def run(*args, **kwargs):
        calls.append(kwargs['decisions_path'])
        return SimpleNamespace(days={date(2026, 2, 10): SimpleNamespace(cases=[])})
    monkeypatch.setattr(module, 'replay', run)
    # pipeline 판정은 지식 폴더가 필수(E5-04)라, 경로 제한만 보는 이 테스트는 기준선으로 부른다
    arguments = ['--runner', 'baseline']
    if selection != 'default':
        arguments += ['--decisions', str(choices[selection])]
    result = module.main(arguments)
    if selection in {'default', 'inside'}:
        expected = root / module.DEFAULT_DECISIONS if selection == 'default' else choices[selection]
        assert result == 0 and calls == [expected.resolve()]
    else:
        assert result == 1 and calls == []
        assert '--decisions' in capsys.readouterr().err


@pytest.mark.parametrize('at', ['18:00', '00:30'])
def test_e818_replay_passes_previous_status_kst_date(tmp_path, monkeypatch, at):
    from datetime import timezone
    from eval import replay as module

    original = module.build_freshness
    last_runs = []

    def record(*args, **kwargs):
        last_runs.append(kwargs['last_run'])
        return original(*args, **kwargs)

    def utc_runner(*args, **kwargs):
        status = baseline.run(*args, **kwargs)
        return status.model_copy(update={'as_of': status.as_of.astimezone(timezone.utc)})

    monkeypatch.setattr(module, 'build_freshness', record)
    replay(SyntheticCollector(), {'version': 'synthetic', 'template': 'v1', 'items': []},
           date(2026, 2, 8), date(2026, 2, 10), at=at,
           runner=utc_runner, runner_name='baseline', run_dir=tmp_path / 'output',
           kb=KnowledgeBase(()))
    assert last_runs == [None, date(2026, 2, 8), date(2026, 2, 9)]


@pytest.mark.parametrize('exception', [ValueError, KnowledgeError])
@pytest.mark.parametrize('failed_day', [8, 9])
def test_e818_failed_freshness_keeps_last_successful_day(
        tmp_path, monkeypatch, exception, failed_day):
    from eval import replay as module

    original = module.build_freshness
    last_runs = []

    def sometimes_broken(*args, **kwargs):
        assert kwargs['prev'] is None
        last_runs.append(kwargs['last_run'])
        if args[3].day == failed_day:
            raise exception('synthetic failure before first revision')
        result = original(*args, **kwargs)
        assert result is None
        return result

    monkeypatch.setattr(module, 'build_freshness', sometimes_broken)
    bundle = replay(
        SyntheticCollector(), {'version': 'synthetic', 'template': 'v1', 'items': []},
        date(2026, 2, 8), date(2026, 2, 10), runner=baseline.run,
        runner_name='baseline', run_dir=tmp_path / 'output', kb=KnowledgeBase(()))
    assert len(bundle.days) == 3
    if failed_day == 8:
        assert last_runs == [None, None, date(2026, 2, 9)]
    else:
        assert last_runs == [None, date(2026, 2, 8), date(2026, 2, 8)]
