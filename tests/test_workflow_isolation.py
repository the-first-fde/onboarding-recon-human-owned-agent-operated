import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from threading import Barrier

import pytest

from recon.collectors import MockCollector, PolicyCollector
from recon.workflow import nodes
from recon.workflow.graph import run_signal
from recon.workflow.scope import WorkflowDeps, open_scope
from recon.workflow import scope as scope_module
from recon.workflow.state import WorkflowInput
from test_workflow_graph import REQUEST, candidate, deps, event, no_network, seed_cache


def test_ac11_ac14_scope_allocates_and_pins_inputs(deps):
    current = replace(deps(), rules={"items": [{"id": "ON-57"}]})
    request = WorkflowInput(**REQUEST)
    one, two = open_scope(request, current), open_scope(request, current)
    current.rules["items"].clear()
    assert one.rules == two.rules == {"items": [{"id": "ON-57"}]}
    assert one is not two and one.collector is not two.collector
    assert one.kb is not two.kb and one.llm_cache_dir == two.llm_cache_dir == current.llm_cache_dir
    assert {field.name for field in fields(WorkflowDeps)} == {
        "collector", "rules", "rules_version", "kb", "policy", "decisions", "llm_cache_dir",
    }


def test_ac11_ac14_draft_node_creates_a_fresh_read_only_client_per_execution(deps, monkeypatch):
    current = deps()
    original = nodes.evaluation_drafter
    created = []

    def capture(cache_dir):
        assert cache_dir == current.llm_cache_dir
        drafter = original(cache_dir)
        created.append(drafter)
        return drafter

    monkeypatch.setattr(nodes, "evaluation_drafter", capture)
    assert run_signal(REQUEST | {"signal_ref": "unknown"}, current).state.reason == "signal_not_collected"
    assert not created
    assert run_signal(REQUEST, current).state.reason == "draft_cache_miss"
    assert run_signal(REQUEST, current).state.reason == "draft_cache_miss"
    first, second = created
    assert first is not second and first.client is not second.client
    assert first.client.inner is second.client.inner is None


def test_ac14_interleaved_and_repeated_executions_do_not_share_results(deps, monkeypatch):
    successful = deps()
    seed_cache(successful, json.dumps({"drafts": [candidate()]}, ensure_ascii=False))
    excluded = deps(records=[event(ref="alternate", channel="calendar", kind="event_created")])
    alternate = REQUEST | {"run_id": "alternate-run", "signal_ref": "alternate"}
    expected = run_signal(REQUEST, successful)
    assert expected.state.reason == "proposals_ready"
    original = [item.collector.events for item in (successful, excluded)]
    barrier = Barrier(2)

    def synchronize(method):
        def collect(*args):
            barrier.wait(timeout=5)
            return method(*args)
        return collect

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as executor:
        for current, method in zip((successful, excluded), original, strict=True):
            patch.setattr(current.collector, "events", synchronize(method))
        first = executor.submit(run_signal, REQUEST, successful)
        second = executor.submit(run_signal, alternate, excluded)
        assert first.result(timeout=10) == expected
        other = second.result(timeout=10)
    assert (other.state.run_id, other.state.reason, other.proposals) == (
        "alternate-run", "not_signal_kind", ())
    assert other.state.draft_attempts == 0
    assert run_signal(REQUEST, successful) == expected


def test_ac14_reusing_a_wrapped_collector_does_not_reuse_a_cached_report(deps):
    current = deps()
    collector = current.collector
    current = replace(current, collector=PolicyCollector(collector, current.policy))
    assert run_signal(REQUEST, current).state.reason == "draft_cache_miss"
    collector.status = "access_denied"
    assert run_signal(REQUEST, current).state.reason == "access_denied"


def test_ac16_legacy_entry_points_do_not_import_langgraph():
    program = (
        "import sys; import recon.pipeline, recon.proposals, eval.replay, recon.api, ui.app; "
        "assert not any(name == 'langgraph' or name.startswith('langgraph.') for name in sys.modules)"
    )
    completed = subprocess.run([sys.executable, "-B", "-c", program], capture_output=True,
                               encoding="utf-8", check=False)
    assert completed.returncode == 0, completed.stderr


class SyntheticPolicySubclass(PolicyCollector):
    pass


@pytest.mark.parametrize("nested", ["direct", "policy", "other_wrapper"])
def test_pr72_r2_rejects_policy_subclass_before_graph(deps, monkeypatch, nested):
    current = deps()
    collector = SyntheticPolicySubclass(current.collector, current.policy)
    if nested == "policy":
        collector = PolicyCollector(PolicyCollector(collector, current.policy), current.policy)
    elif nested == "other_wrapper":
        class Wrapper:
            def __init__(self, inner):
                self.inner = inner
        collector = Wrapper(collector)
    current = replace(current, collector=collector)
    monkeypatch.setattr("recon.workflow.graph._build_graph", lambda: pytest.fail("graph must not execute"))
    result = run_signal(REQUEST, current)
    assert (result.state.run_status, result.state.reason, result.state.steps) == (
        "failed", "collector_unsupported", ())


def test_pr72_r2_nested_standard_wrappers_refresh_report(deps):
    current = deps()
    original = current.collector
    collector = PolicyCollector(PolicyCollector(original, current.policy), current.policy)
    current = replace(current, collector=collector)
    assert run_signal(REQUEST, current).state.reason == "draft_cache_miss"
    original.status = "access_denied"
    assert run_signal(REQUEST, current).state.reason == "access_denied"


@pytest.mark.parametrize("outer_policy", [False, True])
@pytest.mark.parametrize("delegation", ["inner", "delegate"])
def test_pr72_review_rejects_policy_collector_inside_generic_wrapper(deps, monkeypatch, outer_policy, delegation):
    current = deps()

    class Wrapper:
        def __init__(self, inner):
            self._delegate = inner
            if delegation == "inner":
                self.inner = inner

        def __getattr__(self, name):
            return getattr(self._delegate, name)

    collector = Wrapper(PolicyCollector(current.collector, current.policy))
    if outer_policy:
        collector = PolicyCollector(collector, current.policy)
    current = replace(current, collector=collector)
    monkeypatch.setattr("recon.workflow.graph._build_graph", lambda: pytest.fail("graph must not execute"))
    result = run_signal(REQUEST, current)
    assert (result.state.run_status, result.state.reason, result.state.steps) == (
        "failed", "collector_unsupported", ())


def test_pr72_second_review_supported_sources_are_explicit():
    assert scope_module.SUPPORTED_SOURCE_COLLECTORS == frozenset({MockCollector})


@pytest.mark.parametrize("source_type", ["unknown", "mock_subclass"])
def test_pr72_second_review_rejects_unsupported_source_before_nodes(deps, monkeypatch, source_type):
    current = deps()
    class UnsupportedSource:
        pass
    class MockSubclass(MockCollector):
        pass
    source = UnsupportedSource() if source_type == "unknown" else object.__new__(MockSubclass)
    current = replace(current, collector=source)
    monkeypatch.setattr("recon.workflow.graph._build_graph", lambda: pytest.fail("graph must not execute"))
    result = run_signal(REQUEST, current)
    assert (result.state.run_status, result.state.reason, result.state.steps) == (
        "failed", "collector_unsupported", ())


def test_pr72_second_review_mock_collector_runs_with_synthetic_files(deps, monkeypatch, tmp_path):
    current = deps()
    mock_dir = tmp_path / "mock-input"
    mock_dir.mkdir()
    case = current.collector.cases(REQUEST["as_of"])[0]
    records = {
        "cases.json": json.dumps([case.model_dump(mode="json")], ensure_ascii=False),
        "events.jsonl": json.dumps(event().model_dump(mode="json"), ensure_ascii=False) + "\n",
        "distractors.jsonl": "",
        "checklist.jsonl": "",
    }
    for name, contents in records.items():
        (mock_dir / name).write_text(contents, encoding="utf-8", newline="\n")
    monkeypatch.setattr(scope_module, "SUPPORTED_SOURCE_COLLECTORS", frozenset({MockCollector}))
    current = replace(current, collector=MockCollector(mock_dir, policy=current.policy))
    result = run_signal(REQUEST, current)
    assert (result.state.run_status, result.state.reason) == ("completed", "draft_cache_miss")
    assert [step.node for step in result.state.steps] == [
        "collect", "classify_signal", "select_template", "draft",
    ]
