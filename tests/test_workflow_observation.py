"""Synthetic workflow tests with no external transport."""
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier

import pytest

from eval.equivalence_trace import Receiver
from recon.tracing import LangSmithTracer
from recon.workflow import graph
from recon.workflow.observe import WORKFLOW_PROFILE
from test_tracing import coarse_trace_clock
from test_workflow_graph import MARKERS, REQUEST, candidate, deps, event, no_network, seed_cache


def observation(receiver):
    return LangSmithTracer(lambda: receiver, profile=WORKFLOW_PROFILE)


def test_valid_correlation_ref_with_pii_like_digits_is_sent():
    from recon.access import check_model_input

    ref = "obs-ec65c51c06dd925c7a326d18998151d6"
    assert check_model_input("", ref) == "pii_pattern"
    receiver = Receiver()
    tracer = observation(receiver)
    tracer.annotate(entry="resume_run", correlation_ref=ref)
    tracer.close()

    root, = receiver.runs
    assert root["outputs"]["correlation_ref"] == ref
    assert not tracer.payload_rejected


def test_seeded_correlation_and_observation_refs_are_sent(monkeypatch):
    from random import Random
    from uuid import UUID
    from recon import tracing
    from recon.workflow.observe import correlation_ref

    references = Random(12345)
    spans = Random(67890)
    monkeypatch.setattr(tracing, "uuid4", lambda: UUID(int=spans.getrandbits(128), version=4))
    for _ in range(2000):
        run_id = "run-" + UUID(int=references.getrandbits(128), version=4).hex
        obs_id = "obs-" + UUID(int=references.getrandbits(128), version=4).hex
        for entry, ref in (("resume_run", correlation_ref(run_id)), ("run_signal", obs_id)):
            receiver = Receiver()
            tracer = observation(receiver)
            tracer.annotate(entry=entry, correlation_ref=ref)
            tracer.close()
            assert not tracer.payload_rejected, (entry, ref)
            root, = receiver.runs
            assert root["outputs"]["correlation_ref"] == ref


@pytest.mark.parametrize("scenario", ["hit", "miss", "early", "failed"])
@pytest.mark.parametrize("clock", ["system", "coarse"])
def test_workflow_records_only_executed_steps(deps, scenario, clock, request):
    if clock == "coarse":
        request.getfixturevalue("coarse_trace_clock")
    current = deps(records={"early": [event(channel="calendar", kind="event_created")],
                           "failed": []}.get(scenario))
    if scenario == "hit":
        seed_cache(current, json.dumps({"drafts": [candidate()]}))
    baseline = graph.run_signal(REQUEST, current)
    receiver = Receiver()
    result = graph.run_signal(REQUEST, current, tracer=observation(receiver))
    assert result == baseline and receiver.closed
    root, *children = receiver.runs
    assert root["project_name"] == "recon-v2-workflow"
    outputs = root["outputs"]
    assert outputs["reason"] == result.state.reason
    assert outputs["lifecycle"] == result.state.run_status
    assert root["error"] == (result.state.reason if result.state.run_status == "failed" else None)
    assert outputs["nodes_executed"] == len(result.state.steps)
    assert outputs["entry"] == "run_signal"
    assert outputs["correlation_ref"].startswith("obs-")
    assert outputs["execution_epoch"] is None
    assert outputs["cache_hits"] == (scenario == "hit")
    assert outputs["cache_misses"] == (scenario == "miss")
    assert outputs["completion_attempts"] == (scenario in {"hit", "miss"})
    assert outputs["provider_requests"] == 0
    assert outputs["usage_status"] == outputs["cost_status"] == "no_provider_requests"
    assert outputs["input_tokens"] is outputs["output_tokens"] is None
    assert [(row["name"], row["outputs"]["status"], row["outputs"]["reason"]) for row in children] == [
        (step.node, step.status, step.reason) for step in result.state.steps]
    assert [row["error"] for row in children] == [
        step.reason if step.status == "failed" else None for step in result.state.steps]
    assert not receiver.broken
    timestamps = [root["start_time"]]
    for child in children:
        timestamps.extend((child["start_time"], child["end_time"]))
    timestamps.append(root["end_time"])
    assert all(left < right for left, right in zip(timestamps, timestamps[1:]))
    payload = json.dumps(receiver.runs, default=str)
    assert all(marker not in payload for marker in (*MARKERS, REQUEST["run_id"], REQUEST["signal_ref"]))


@pytest.mark.parametrize("method", [
    "claim", "span", "_record", "annotate", "count_call", "count_cache", "close",
    "count_usage", "fail", "mark_broken",
])
def test_observation_failure_isolated(deps, monkeypatch, tmp_path, method, caplog):
    receiver = Receiver()
    failures = []

    def broken(*args, **kwargs):
        failures.append(method)
        raise RuntimeError("PRIVATE FAILURE")

    if method in {"fail", "count_usage"}:
        from types import SimpleNamespace
        from scripts import run_notion_freshness as script

        tracer = LangSmithTracer(lambda: receiver)
        monkeypatch.setattr(tracer, method, broken)
        monkeypatch.setattr(script, "make_tracer", lambda *args, **kwargs: tracer)
        monkeypatch.setattr(script, "MockCollector", lambda *args: object())
        if method == "fail":
            def run(*args, **kwargs):
                raise RuntimeError("synthetic business failure")
            monkeypatch.setattr(script, "run_live", run)
            assert script.main(["--mock", str(tmp_path), "--drafter", "none"]) == 1
        else:
            anthropic = pytest.importorskip("anthropic")

            class SDK:
                def __init__(self, **kwargs):
                    self.messages = self

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    pass

                def create(self, **kwargs):
                    return SimpleNamespace(stop_reason="end_turn",
                                           content=[SimpleNamespace(type="text", text='{"drafts": []}')],
                                           usage=SimpleNamespace(input_tokens=2, output_tokens=1))

            def run(*args, **kwargs):
                assert args[4].client.complete("synthetic system", "synthetic user") == '{"drafts": []}'

            monkeypatch.setattr(anthropic, "Anthropic", SDK)
            monkeypatch.setattr(script, "run_live", run)
            mock = tmp_path / "data" / "mock"
            assert script.main(["--mock", str(mock), "--drafter", "anthropic"]) == 0
    else:
        current = deps()
        baseline = graph.run_signal(REQUEST, current)
        tracer = observation(receiver)
        monkeypatch.setattr(tracer, method, broken)
        if method == "mark_broken":
            monkeypatch.setattr(tracer, "count_call", broken)
        caplog.set_level("DEBUG", logger="recon.tracing")
        assert graph.run_signal(REQUEST, current, tracer=tracer) == baseline

    assert failures
    assert not receiver.runs
    assert receiver.send_attempts == 0
    assert receiver.closed is (method not in {"claim", "close"})
    assert "PRIVATE FAILURE" not in caplog.text


def test_one_owner_per_tracer_and_random_correlation(deps):
    current = deps()
    receiver = Receiver()
    tracer = observation(receiver)
    barrier = Barrier(2)

    def execute():
        barrier.wait(timeout=5)
        return graph.run_signal(REQUEST, current, tracer=tracer)

    with ThreadPoolExecutor(2) as pool:
        first, second = [pool.submit(execute) for _ in range(2)]
        assert first.result() == second.result()
    count = len(receiver.runs)
    graph.run_signal(REQUEST, current, tracer=tracer)
    assert count == len(receiver.runs)
    roots = [row for row in receiver.runs if row["name"] == "run"]
    assert len(roots) == 1
    other = Receiver()
    graph.run_signal(REQUEST, current, tracer=observation(other))
    assert roots[0]["outputs"]["correlation_ref"] != other.runs[0]["outputs"]["correlation_ref"]


def test_rehydrate_uses_separate_counters():
    receiver = Receiver()
    tracer = observation(receiver)
    tracer.annotate(entry="resume_run")
    with tracer.span("rehydrate"):
        tracer.annotate(nodes_rehydrated=4)
        tracer.count_call()
        tracer.count_cache(True)
    tracer.close()
    root, child = receiver.runs
    assert root["outputs"]["completion_attempts"] == root["outputs"]["cache_hits"] == 0
    assert child["outputs"]["completion_attempts"] == child["outputs"]["cache_hits"] == 1
    assert child["outputs"]["nodes_rehydrated"] == 4


def test_bounded_span_count_and_send_budget(monkeypatch):
    from recon import tracing

    receiver = Receiver()
    tracer = observation(receiver)
    tracer.annotate(entry="run_signal")
    for _ in range(tracing._MAX_SPANS + 2):
        with tracer.span("collect"):
            tracer.annotate(status="ok")
    tracer.close()
    assert len(receiver.runs) == tracing._MAX_SPANS
    assert receiver.runs[0]["outputs"]["truncated"] is True
    assert receiver.runs[0]["outputs"]["nodes_executed"] == tracing._MAX_SPANS + 2

    ticks = [1.0]
    monkeypatch.setattr(tracing, "perf_counter", lambda: ticks[0])

    class Slow(Receiver):
        def create_run(self, **payload):
            super().create_run(**payload)
            ticks[0] += tracing._SEND_BUDGET_SECONDS

    receiver = Slow()
    tracer = observation(receiver)
    tracer.annotate(entry="run_signal")
    with tracer.span("collect"):
        tracer.annotate(status="ok")
    tracer.close()
    assert receiver.send_attempts == 1
    assert tracer.send_failed and not tracer.payload_rejected


def test_observed_node_preserves_graph_interrupt_identity(deps):
    from langgraph.errors import GraphInterrupt
    from langgraph.runtime import Runtime
    from recon.workflow.observe import observed, workflow_tracer
    from recon.workflow.scope import open_scope
    from recon.workflow.state import WorkflowInput, WorkflowState

    current = deps()
    request = WorkflowInput.model_validate(REQUEST)
    scope = open_scope(request, current)
    receiver = Receiver()
    observer = workflow_tracer(observation(receiver))
    observer.annotate(entry="run_signal")
    scope.observer = observer
    failure = GraphInterrupt(())

    def interrupted(state, runtime):
        raise failure

    with pytest.raises(GraphInterrupt) as error:
        observed("collect", interrupted)(WorkflowState(**REQUEST), Runtime(context=scope))
    observer.close()
    assert error.value is failure
    assert not {"status", "reason"} & receiver.runs[1]["outputs"].keys()


def test_ambient_tracing_stays_disabled_with_explicit_observer(deps, monkeypatch):
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.runnables.config import var_child_runnable_config
    from langchain_core.tracers.context import tracing_v2_callback_var
    from langsmith import tracing_context

    class Forbidden(BaseCallbackHandler):
        def on_chain_start(self, *args, **kwargs):
            pytest.fail("ambient callback ran")

    callback = Forbidden()
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    receiver = Receiver()
    intruder = tracing_v2_callback_var.set(callback)
    parent_config = var_child_runnable_config.set({"callbacks": [callback]})
    try:
        with tracing_context(enabled=True, parent=False, metadata={"body": "PRIVATE METADATA"}):
            current = deps()
            graph.run_signal(REQUEST, current)
            graph.run_signal(REQUEST, current, tracer=observation(receiver))
    finally:
        var_child_runnable_config.reset(parent_config)
        tracing_v2_callback_var.reset(intruder)
    assert receiver.runs
    assert "PRIVATE METADATA" not in json.dumps(receiver.runs, default=str)


@pytest.mark.parametrize("refusal", ["missing", "foreign", "revoked"])
def test_resume_refusal_has_no_correlation_and_sends_after_close(deps, monkeypatch, refusal):
    from recon.workflow import runs

    class Connection:
        closed = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

    connection = Connection()

    class CheckedReceiver(Receiver):
        def create_run(self, **payload):
            assert connection.closed
            super().create_run(**payload)

    principal = runs.RunPrincipal(actor_ref="fixture-owner")
    run_id = "run-" + "b" * 32
    author = "synthetic-other" if refusal == "foreign" else principal.actor_ref
    row = None if refusal == "missing" else {"requested_by": author, "run_id": run_id}
    monkeypatch.setattr(runs, "_connect", lambda settings: (connection, None))
    monkeypatch.setattr(runs, "_record", lambda *args: row)
    monkeypatch.setattr(runs, "_audit", lambda *args: None)
    monkeypatch.setattr(runs, "_runtime", lambda: None)
    receiver = CheckedReceiver()
    checks = []

    def deny(actor, identifier, action):
        checks.append((actor, identifier, action))
        return False

    outcome = runs.resume_run(run_id, deps(), principal, deny, None, tracer=observation(receiver))
    assert outcome.code == "run_not_found"
    assert outcome.status is None
    assert checks == ([(principal, run_id, "resume")] if refusal == "revoked" else [])
    trace, = receiver.runs
    assert trace["error"] is None
    assert trace["outputs"]["reason"] == "run_not_found"
    assert trace["outputs"]["correlation_ref"] is None
    assert trace["outputs"]["execution_epoch"] is None


def test_missing_node_output_field_rejects_entire_trace():
    receiver = Receiver()
    tracer = observation(receiver)
    tracer.annotate(entry="run_signal")
    with tracer.span("collect"):
        tracer.annotate(status="ok", reason=None)
    del tracer.records[0]["outputs"]["reason"]
    tracer.close()
    assert tracer.payload_rejected
    assert receiver.send_attempts == 0


@pytest.mark.parametrize("entry", ["start_run", "resume_run"])
@pytest.mark.parametrize("exception_kind", ["entry_validation", "internal_validation", "runtime", "refused"])
def test_persisted_entry_reports_only_confirmed_outcome(deps, monkeypatch, entry, exception_kind):
    from pydantic import ValidationError
    from recon.workflow import runs

    receiver = Receiver()
    principal = runs.RunPrincipal(actor_ref="fixture-owner")
    request = {key: value for key, value in REQUEST.items() if key != "run_id"}
    attempted = []
    try:
        runs.RunPrincipal.model_validate({})
    except ValidationError as error:
        validation_error = error
    failure = {
        "entry_validation": validation_error,
        "internal_validation": validation_error,
        "runtime": RuntimeError("PRIVATE EXCEPTION"),
        "refused": runs.RunRefused("db_unavailable"),
    }[exception_kind]

    def explode(*args):
        attempted.append(True)
        raise failure

    monkeypatch.setattr(runs, "_runtime", lambda: None)
    monkeypatch.setattr(runs, "_connect", explode)
    if exception_kind == "entry_validation":
        model = runs.RunRequest if entry == "start_run" else runs.RunPrincipal
        monkeypatch.setattr(model, "model_validate", explode)
    args = (request, deps(), principal) if entry == "start_run" else ("run-" + "b" * 32, deps(), principal)
    with pytest.raises(type(failure)) as raised:
        getattr(runs, entry)(*args, lambda *_: True, None, tracer=observation(receiver))
    assert raised.value is failure and attempted == [True]
    root, = receiver.runs
    outputs = root["outputs"]
    assert outputs["analysis"] is None
    assert root["error"] == {"entry_validation": "invalid_input", "refused": "db_unavailable"}.get(exception_kind)
    assert (outputs["lifecycle"], outputs["reason"]) == {
        "entry_validation": ("failed", "invalid_input"),
        "internal_validation": (None, None),
        "runtime": (None, None),
        "refused": (None, "db_unavailable"),
    }[exception_kind]



@pytest.mark.parametrize("case, expected", [
    ("database", "db_unavailable"),
    ("busy", "run_busy"),
    ("unauthorized", "run_not_found"),
    ("policy", "knowledge_unapproved"),
])
def test_resume_attempt_error_matches_confirmed_database_failure(deps, monkeypatch, case, expected):
    from contextlib import nullcontext
    from recon.workflow import runs

    principal = runs.RunPrincipal(actor_ref="fixture-owner")
    run_id = "run-" + "b" * 32
    row = {"run_id": run_id, "requested_by": principal.actor_ref, "lifecycle": "running"}
    original = row.copy()
    monkeypatch.setattr(runs, "_runtime", lambda: None)
    monkeypatch.setattr(runs, "_connect", lambda settings: (nullcontext(), None))
    monkeypatch.setattr(runs, "_record", lambda *args: row)
    monkeypatch.setattr(runs, "_audit", lambda *args: None)
    monkeypatch.setattr(runs, "_current_approval_list", lambda: None)

    def check_knowledge(*args):
        if case == "policy":
            raise runs.RunRefused("knowledge_unapproved")

    def lock(*args):
        if case == "database":
            raise runs.db.DbError("synthetic")
        return False

    monkeypatch.setattr(runs, "_recorded_knowledge_permitted", check_knowledge)
    monkeypatch.setattr(runs, "_row_versions", lambda record: None)
    monkeypatch.setattr(runs, "_try_lock", lock)
    receiver = Receiver()
    outcome = runs.resume_run(run_id, deps(), principal, lambda *_: case != "unauthorized",
                              None, tracer=observation(receiver))
    assert outcome.code == expected and outcome.status is None
    assert row == original
    root, = receiver.runs
    assert root["outputs"]["lifecycle"] is None
    assert root["outputs"]["reason"] == expected
    assert root["error"] == ("db_unavailable" if case == "database" else None)


def test_database_failure_with_missing_error_rejects_trace(monkeypatch):
    receiver = Receiver()
    tracer = observation(receiver)
    tracer.annotate(entry="resume_run", reason="db_unavailable")
    record = tracer._record

    def tamper(span):
        record(span)
        if span.step == "run":
            tracer.records[-1]["error"] = None

    monkeypatch.setattr(tracer, "_record", tamper)
    tracer.close()
    assert tracer.payload_rejected and receiver.send_attempts == 0


def test_start_refusal_has_no_correlation_before_first_authorization(deps, monkeypatch):
    from recon.workflow import runs

    principal = runs.RunPrincipal(actor_ref="fixture-owner")
    run_id = "run-" + "b" * 32
    request = {key: value for key, value in REQUEST.items() if key != "run_id"}
    decisions = []

    def deny(actor, identifier, action):
        decisions.append((actor, identifier, action))
        return False

    def cannot_connect(settings):
        pytest.fail("connection opened before authorization")

    monkeypatch.setattr(runs, "_runtime", lambda: None)
    monkeypatch.setattr(runs, "_new_run_id", lambda: run_id)
    monkeypatch.setattr(runs, "_connect", cannot_connect)
    receiver = Receiver()
    with pytest.raises(runs.RunRefused, match="^run_not_found$"):
        runs.start_run(request, deps(), principal, deny, None, tracer=observation(receiver))
    assert decisions == [(principal, run_id, "start")]
    root, = receiver.runs
    assert root["outputs"]["reason"] == "run_not_found"
    assert root["outputs"]["correlation_ref"] is None


@pytest.mark.parametrize("entry", ["start", "resume"])
def test_second_authorization_refusal_clears_correlation(deps, monkeypatch, entry):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from recon.workflow import runs

    principal = runs.RunPrincipal(actor_ref="fixture-owner")
    run_id = "run-" + "b" * 32
    request = {key: value for key, value in REQUEST.items() if key != "run_id"}
    row = request | {"run_id": run_id, "requested_by": principal.actor_ref, "lifecycle": "running",
                     "graph_version": runs.GRAPH_VERSION, "state_schema_version": runs.STATE_SCHEMA_VERSION}
    decisions = iter((True, False))
    events = []
    connection = nullcontext()

    def access_check(actor, identifier, action):
        assert (actor, identifier, action) == (principal, run_id, entry)
        decision = next(decisions)
        events.append(decision)
        return decision

    def lock(active_connection, record):
        assert active_connection is connection and record is row
        events.append("locked")
        return True

    def cannot_execute(*args, **kwargs):
        pytest.fail("workflow executed after access was revoked")

    monkeypatch.setattr(runs, "_runtime", lambda: None)
    monkeypatch.setattr(runs, "_new_run_id", lambda: run_id)
    monkeypatch.setattr(runs, "_connect", lambda settings: (connection, None))
    monkeypatch.setattr(runs, "_current_approval_list", lambda: None)
    monkeypatch.setattr(runs, "_policy_scope", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(runs, "_register", lambda *args: row)
    monkeypatch.setattr(runs, "_record", lambda conn, key: row)
    monkeypatch.setattr(runs, "_recorded_knowledge_permitted", lambda *args: None)
    monkeypatch.setattr(runs, "_audit", lambda *args: None)
    monkeypatch.setattr(runs, "_try_lock", lock)
    monkeypatch.setattr(runs, "_begin_epoch", cannot_execute)
    monkeypatch.setattr(runs, "_resume_locked", cannot_execute)
    receiver = Receiver()
    tracer = observation(receiver)

    if entry == "start":
        with pytest.raises(runs.RunRefused, match="^run_not_found$"):
            runs.start_run(request, deps(), principal, access_check, None, tracer=tracer)
    else:
        outcome = runs.resume_run(run_id, deps(), principal, access_check, None, tracer=tracer)
        assert outcome.code == "run_not_found"
        assert outcome.status is None

    assert events == [True, "locked", False]
    root, = receiver.runs
    assert root["outputs"]["reason"] == "run_not_found"
    assert root["outputs"]["correlation_ref"] is None
    assert root["outputs"]["execution_epoch"] is None


@pytest.mark.parametrize("scenario, lifecycle, analysis, reason, expected_nodes", [
    ("analyzed", "completed", "analyzed", "proposals_ready", [
        ("collect", "ok", None, None),
        ("classify_signal", "ok", None, None),
        ("select_template", "ok", None, None),
        ("draft", "ok", None, None),
        ("judge_rules", "ok", None, None),
        ("verify_reflection", "stopped", "proposals_ready", None),
    ]),
    ("early", "completed", "not_applicable", "not_signal_kind", [
        ("collect", "ok", None, None),
        ("classify_signal", "stopped", "not_signal_kind", None),
    ]),
    ("failed", "failed", None, "dependency_failed", [
        ("collect", "ok", None, None),
        ("classify_signal", "ok", None, None),
        ("select_template", "ok", None, None),
        ("draft", "failed", "dependency_failed", "dependency_failed"),
    ]),
])
def test_workflow_error_payload_tracks_failed_outcomes(
    deps, tmp_path, scenario, lifecycle, analysis, reason, expected_nodes,
):
    from dataclasses import replace

    current = deps(records=[event(channel="calendar", kind="event_created")]) if scenario == "early" else deps()
    if scenario == "analyzed":
        seed_cache(current, json.dumps({"drafts": [candidate()]}))
    elif scenario == "failed":
        current = replace(current, llm_cache_dir=tmp_path / "invalid-cache")
    receiver = Receiver()
    graph.run_signal(REQUEST, current, tracer=observation(receiver))
    root, *children = receiver.runs
    assert (root["outputs"]["lifecycle"], root["outputs"]["analysis"], root["outputs"]["reason"]) == (
        lifecycle, analysis, reason,
    )
    assert root["error"] == {"analyzed": None, "early": None, "failed": "dependency_failed"}[scenario]
    assert [(child["name"], child["outputs"]["status"], child["outputs"]["reason"], child["error"])
            for child in children] == expected_nodes


def test_rehydrate_failure_leaves_count_unknown():
    receiver = Receiver()
    tracer = observation(receiver)
    tracer.annotate(entry='resume_run')
    with pytest.raises(RuntimeError), tracer.span('rehydrate'):
        tracer.count_cache(True)
        raise RuntimeError('synthetic')
    tracer.close()
    root, child = receiver.runs
    assert child['outputs']['nodes_rehydrated'] is None
    assert child['outputs']['cache_hits'] == 1
    assert root['outputs']['cache_hits'] == root['outputs']['nodes_executed'] == 0


def test_inconsistent_node_error_rejects_trace():
    receiver = Receiver()
    tracer = observation(receiver)
    tracer.annotate(entry='run_signal')
    with tracer.span('collect'):
        tracer.annotate(status='ok', reason=None)
    tracer.records[0]['error'] = 'node_failed'
    tracer.close()
    assert tracer.payload_rejected and receiver.send_attempts == 0


def test_node_exception_and_interrupt_final_payload(deps):
    from langgraph.errors import GraphInterrupt
    from langgraph.runtime import Runtime
    from recon.workflow.observe import observed, workflow_tracer
    from recon.workflow.scope import open_scope
    from recon.workflow.state import WorkflowInput, WorkflowState

    for failure, expected in ((RuntimeError('synthetic'), 'node_failed'), (GraphInterrupt(()), None)):
        receiver = Receiver()
        observer = workflow_tracer(observation(receiver))
        observer.annotate(entry='run_signal')
        scope = open_scope(WorkflowInput.model_validate(REQUEST), deps())
        scope.observer = observer

        def raise_failure(state, runtime):
            raise failure

        with pytest.raises(type(failure)) as raised:
            observed('collect', raise_failure)(WorkflowState(**REQUEST), Runtime(context=scope))
        assert raised.value is failure
        observer.close()
        root, node = receiver.runs
        assert root['error'] == node['error'] == expected
        assert root['outputs']['lifecycle'] is root['outputs']['reason'] is None
        if expected:
            assert (node['outputs']['status'], node['outputs']['reason']) == ('failed', 'node_failed')
        else:
            assert 'status' not in node['outputs'] and 'reason' not in node['outputs']


@pytest.mark.parametrize('completed, failure_at', [(3, None), (3, 0), (3, 2)])
def test_resume_rehydration_count_is_only_confirmed_on_success(monkeypatch, completed, failure_at):
    from types import SimpleNamespace
    from recon.workflow import runs
    from recon.workflow.observe import workflow_tracer

    class Connection:
        def execute(self, *args):
            return []

    state = SimpleNamespace(steps=list(range(completed)), run_status="running")
    scope = SimpleNamespace()
    row = {'lifecycle': 'running', 'run_id': 'synthetic', 'thread_id': 'synthetic'}
    monkeypatch.setattr(runs, '_current_approval_list', lambda: None)
    monkeypatch.setattr(runs, '_recorded_knowledge_permitted', lambda *args: None)
    monkeypatch.setattr(runs, '_row_versions', lambda row: runs._VERSIONS)
    monkeypatch.setattr(runs, '_request', lambda row: None)
    monkeypatch.setattr(runs, '_policy_scope', lambda *args, **kwargs: scope)
    monkeypatch.setattr(runs, '_begin_epoch', lambda *args: 1)
    monkeypatch.setattr(runs, '_initial', lambda row: None)
    monkeypatch.setattr(runs, 'load_state', lambda *args: state)
    monkeypatch.setattr(runs, '_build_graph', lambda saver: None)
    monkeypatch.setattr(runs, '_matches_registration', lambda *args: state)
    monkeypatch.setattr(runs, '_snapshot', lambda *args: (state, ('next',)))
    monkeypatch.setattr(runs, '_execute', lambda *args, **kwargs: 'done')

    def rehydrate(*args):
        for index in range(completed):
            scope.observer.count_cache(True)
            if index == failure_at:
                raise runs.ContextMismatch()

    monkeypatch.setattr(runs, 'rehydrate_scope', rehydrate)
    receiver = Receiver()
    observer = workflow_tracer(observation(receiver))
    observer.annotate(entry='resume_run')
    if failure_at is None:
        assert runs._resume_locked(Connection(), None, row, None, None, None, observer) == 'done'
    else:
        with pytest.raises(runs.ContextMismatch):
            runs._resume_locked(Connection(), None, row, None, None, None, observer)
    observer.close()
    root, child = receiver.runs
    assert child['outputs']['nodes_rehydrated'] == (completed if failure_at is None else None)
    assert child['outputs']['cache_hits'] == (completed if failure_at is None else failure_at + 1)
    assert root['outputs']['cache_hits'] == root['outputs']['nodes_executed'] == 0


def test_node_exception_is_part_of_tracer_interface():
    from recon.tracing import NullTracer, Tracer
    from recon.workflow.observe import _Observation

    assert callable(Tracer.node_exception)
    tracer = NullTracer()
    tracer.node_exception()
    observation = _Observation(tracer)
    observation.node_exception()
