from datetime import datetime, timezone

import pytest

from conftest import clear_db_credentials
from recon.workflow.checkpoint import CheckpointWriteRefused, SafeSerializer, thread_config
from recon.workflow.state import WorkflowState

ROUND_REF = "round-" + "a" * 32
DECISION = {"round_ref": ROUND_REF, "decision": "approve"}


def test_serializer_round_trip():
    state = WorkflowState(run_id="run-example", signal_ref="sample-signal", mode="evaluation",
                          as_of=datetime(2026, 1, 1, tzinfo=timezone.utc))
    serde = SafeSerializer()
    assert WorkflowState.model_validate(serde.loads_typed(serde.dumps_typed(state))) == state
    assert serde.with_msgpack_allowlist({("builtins", "object")}) is serde


@pytest.mark.parametrize("value", [object(), {"valid": ["a raw payload"]}, datetime(2026, 1, 1)])
def test_serializer_rejects_unapproved_values(value):
    with pytest.raises(CheckpointWriteRefused, match="checkpoint_write_refused"):
        SafeSerializer().dumps_typed(value)


def test_exception_persists_only_fixed_code():
    serde = SafeSerializer()
    packed = serde.dumps_typed(ValueError("SYNTHETIC MESSAGE DO NOT STORE"))
    assert b"SYNTHETIC" not in packed[1]
    assert serde.loads_typed(packed) == "node_failed"


def test_thread_config_only_exposes_thread_to_graph():
    assert thread_config("0e439fcb-12e8-4a16-89b4-e1b0b0930b49") == {
        "configurable": {"thread_id": "0e439fcb-12e8-4a16-89b4-e1b0b0930b49"}
    }


def test_real_graph_persistence_shapes_without_database(monkeypatch, deps):
    from copy import deepcopy

    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.checkpoint.postgres import PostgresSaver

    from recon.workflow.checkpoint import SafePostgresSaver
    from recon.workflow.graph import _build_graph, _without_tracing
    from recon.workflow.scope import open_scope
    from recon.workflow.state import WorkflowInput
    from test_workflow_graph import REQUEST

    checkpoints = InMemorySaver()
    monkeypatch.setattr(PostgresSaver, "put", lambda self, *args: checkpoints.put(*args))
    monkeypatch.setattr(PostgresSaver, "put_writes",
                        lambda self, *args: checkpoints.put_writes(*args))
    monkeypatch.setattr(PostgresSaver, "get_tuple", lambda self, config: checkpoints.get_tuple(config))
    saver = SafePostgresSaver(None)
    request = WorkflowInput(**REQUEST)
    scope = open_scope(request, deps())
    with _without_tracing():
        graph = _build_graph(saver)
        config = thread_config("0e439fcb-12e8-4a16-89b4-e1b0b0930b49")
        state = graph.invoke(WorkflowState(**REQUEST), config, context=scope, durability="sync")
        saved = graph.get_state(config)
    assert saved.values["reason"] == state["reason"] == "draft_cache_miss"
    assert saved.next == ()
    leaked = deepcopy(checkpoints.get_tuple(config).checkpoint)
    leaked["channel_values"]["signal_ref"] = "DO NOT STORE THIS"
    with pytest.raises(CheckpointWriteRefused):
        saver.put(config | {"metadata": {"ext": "external"}}, leaked, saved.metadata, {})


from test_workflow_graph import deps, no_network


def test_interrupt_and_error_pending_writes_stay_content_free(monkeypatch):
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.types import Interrupt
    from recon.workflow.checkpoint import SafePostgresSaver

    rows = []
    def record(self, config, writes, task_id, path):
        c = config["configurable"]
        rows.extend(self._dump_writes(c["thread_id"], c["checkpoint_ns"],
                                      c["checkpoint_id"], task_id, path, writes))

    monkeypatch.setattr(PostgresSaver, "put_writes", record)
    saver = SafePostgresSaver(None)
    thread = "0e439fcb-12e8-4a16-89b4-e1b0b0930b49"
    next_id = "0e439fcb-12e8-4a16-89b4-e1b0b0930b50"
    config = {"configurable": {"thread_id": thread, "checkpoint_ns": "", "checkpoint_id": next_id}}
    interrupt = Interrupt({"round_ref": ROUND_REF}, id="a" * 32)
    saver.put_writes(config, [("__interrupt__", (interrupt,)), ("__error__", "synthetic-private")],
                     next_id, "~__pregel_pull, review")
    assert saver.serde.loads_typed(rows[0][-2:]) == (interrupt,)
    assert saver.serde.loads_typed(rows[1][-2:]) == "node_failed"
    assert b"synthetic-private" not in rows[1][-1]


@pytest.fixture
def saver_without_sql(monkeypatch):
    """Keep the production saver gates and LangGraph loop, with in-memory SQL storage."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.checkpoint.postgres import PostgresSaver
    from recon.workflow.checkpoint import SafePostgresSaver

    storage = InMemorySaver()
    monkeypatch.setattr(PostgresSaver, "put", lambda self, *args: storage.put(*args))

    def save_writes(saver, config, writes, task_id, task_path):
        c = config["configurable"]
        rows = saver._dump_writes(c["thread_id"], c["checkpoint_ns"], c["checkpoint_id"],
                                  task_id, task_path, writes)
        # Keep the wire values so InMemorySaver cannot alter the interrupt type.
        storage.put_writes(config, [(channel, [kind, payload])
                                   for *_, channel, kind, payload in rows], task_id, task_path)

    def read_tuple(saver, config):
        saved = storage.get_tuple(config)
        if saved is None:
            return None
        pending = [(task_id, name, saver.serde.loads_typed(tuple(value)))
                   for task_id, name, value in saved.pending_writes]
        return saved._replace(pending_writes=pending)

    monkeypatch.setattr(PostgresSaver, "put_writes", save_writes)
    monkeypatch.setattr(PostgresSaver, "get_tuple", read_tuple)
    return SafePostgresSaver(None)


def test_resume_interrupt_accepts_langgraph_version_bookkeeping(saver_without_sql):
    from langgraph.graph import START, StateGraph
    from langgraph.types import Command, interrupt
    from recon.workflow.graph import _without_tracing
    from test_workflow_graph import REQUEST

    def review(state):
        assert interrupt({"round_ref": ROUND_REF}) == DECISION
        return {"run_status": "completed", "analysis": "analyzed", "reason": "no_proposals"}

    builder = StateGraph(WorkflowState)
    builder.add_node("review", review)
    builder.add_edge(START, "review")
    graph = builder.compile(checkpointer=saver_without_sql)
    config = thread_config("0e439fcb-12e8-4a16-89b4-e1b0b0930b49")
    with _without_tracing():
        assert graph.invoke(WorkflowState(**REQUEST), config, durability="sync")["__interrupt__"]
        resumed = graph.invoke(Command(resume=DECISION), config, durability="sync")
        assert resumed["reason"] == "no_proposals"
        assert graph.invoke(Command(resume=DECISION), config, durability="sync") == resumed
    saved = saver_without_sql.get_tuple(config)
    seen = saved.checkpoint["versions_seen"]
    assert "__interrupt__" in seen
    forged = saved.checkpoint | {"versions_seen": seen | {"unauthorized-reader": {}}}
    with pytest.raises(CheckpointWriteRefused, match="checkpoint_write_refused"):
        saver_without_sql.put(saved.config, forged, saved.metadata, {})


def test_resume_after_collect_finishes_remaining_workflow(saver_without_sql, deps, monkeypatch):
    import json
    from contextlib import closing

    from recon.workflow import runs
    from recon.workflow.digests import step_digest
    from recon.workflow.graph import _build_graph, _without_tracing
    from recon.workflow.rehydrate import rehydrate_scope
    from recon.workflow.scope import open_scope
    from recon.workflow.state import WorkflowInput
    from test_workflow_graph import REQUEST, candidate, seed_cache

    current = deps()
    seed_cache(current, json.dumps({"drafts": [candidate()]}))
    request = WorkflowInput(**REQUEST)
    initial = WorkflowState(**REQUEST)
    row = dict(REQUEST, thread_id="0e439fcb-12e8-4a16-89b4-e1b0b0930b49",
               rules_version=None, knowledge_version=None)
    config = thread_config(row["thread_id"])
    original = open_scope(request, current)
    graph = _build_graph(saver_without_sql)
    with _without_tracing():
        with closing(graph.stream(initial, config, context=original, stream_mode="updates",
                                  durability="sync")) as updates:
            first = next(updates)
            assert list(first) == ["collect"]
        state = WorkflowState.model_validate(graph.get_state(config).values)
        rebuilt = rehydrate_scope(state, initial, open_scope(request, current),
                                  {"collect": step_digest("collect", original, first["collect"])})
        executed = []
        monkeypatch.setattr(runs, "_record_digest",
                            lambda conn, row, epoch, name, digest: executed.append(name))
        monkeypatch.setattr(runs, "_finish", lambda *args, state, **kwargs: state)
        result = runs._execute(None, saver_without_sql, row, rebuilt, None, 1,
                               graph, None, resumed=True)
    assert result.reason == "proposals_ready"
    assert executed == ["classify_signal", "select_template", "draft", "judge_rules",
                        "verify_reflection"]


@pytest.mark.parametrize("driver_error", [True, False])
def test_load_state_distinguishes_database_failure_from_invalid_data(monkeypatch, driver_error):
    from langgraph.checkpoint.postgres import PostgresSaver
    from recon import db
    from recon.workflow.checkpoint import CheckpointInvalid, DatabaseDriverError, SafePostgresSaver, load_state

    error = DatabaseDriverError("private details") if driver_error else db.DbConnectionError("db_unavailable")

    def read(*args):
        raise error

    monkeypatch.setattr(PostgresSaver, "get_tuple", read)
    saver = SafePostgresSaver(None)
    with pytest.raises(type(error)) as failure:
        load_state(saver, "0e439fcb-12e8-4a16-89b4-e1b0b0930b49")
    assert failure.value is error
    monkeypatch.setattr(PostgresSaver, "get_tuple", lambda *_: object())
    with pytest.raises(CheckpointInvalid, match="checkpoint_invalid"):
        load_state(saver, "0e439fcb-12e8-4a16-89b4-e1b0b0930b49")


@pytest.mark.parametrize("explicit_observation", [False, True], ids=["tracer-off", "tracer-on"])
def test_persisted_entry_points_disable_tracing_through_graph_restore_and_failure(
    saver_without_sql, deps, monkeypatch, explicit_observation,
):
    clear_db_credentials(monkeypatch)
    import json
    import socket
    from types import SimpleNamespace
    from uuid import uuid4

    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.runnables.config import var_child_runnable_config
    from langchain_core.tracers.context import tracing_v2_callback_var
    from langsmith import Client, get_tracing_context, tracing_context
    from eval.equivalence_trace import Receiver
    from recon import db
    from recon.tracing import LangSmithTracer
    from recon.workflow import nodes, runs
    from recon.workflow.digests import knowledge_version
    from recon.workflow.observe import WORKFLOW_PROFILE
    from recon.workflow.scope import open_scope
    from test_workflow_graph import REQUEST, candidate, seed_cache

    current = deps()
    seed_cache(current, json.dumps({"drafts": [candidate()]}))
    principal = runs.RunPrincipal(actor_ref="fixture-owner")
    request = {key: value for key, value in REQUEST.items() if key != "run_id"}
    rows, digests = {}, {}
    prohibited = []
    checkpoint_reads = []
    fault = None
    receivers = []
    run_refs = iter(f"run-{letter * 32}" for letter in "abc")

    def explicit_tracer():
        if not explicit_observation:
            return None
        receiver = Receiver()
        receivers.append(receiver)
        return LangSmithTracer(receiver.factory, profile=WORKFLOW_PROFILE)

    def assert_business_tracing_disabled():
        assert tracing_v2_callback_var.get() is None
        assert var_child_runnable_config.get() is None
        context = get_tracing_context()
        assert context["enabled"] is False
        assert context["parent"] is None

    def trap(kind):
        def called(*args, **kwargs):
            prohibited.append(kind)
            raise AssertionError(kind)
        return called

    class CallbackSpy(BaseCallbackHandler):
        on_chain_start = trap("callback")
        on_chain_end = trap("callback")
        on_chain_error = trap("callback")

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def transaction(self):
            from contextlib import nullcontext
            return nullcontext()

        def execute(self, sql, params=()):
            if sql == "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY":
                return None
            assert "FROM recon.workflow_step_digest" in sql
            return [{"node": node, "digest": value} for node, value in digests[params[0]].items()]

    def prepare_scope(conn, workflow_request, dependencies, policy, **kwargs):
        assert_business_tracing_disabled()
        scope = open_scope(workflow_request, dependencies)
        scope.capture_draft_digest = True
        return scope

    def register(conn, workflow_request, scope, dependencies, actor):
        row = workflow_request.model_dump() | {
            "requested_by": actor.actor_ref, "thread_id": str(uuid4()),
            "rules_version": dependencies.rules_version, "knowledge_version": knowledge_version(scope),
            "lifecycle": "running", "analysis": None, "reason": None, "steps": [],
            "proposal_ids": [], "prompt_version": None, "created_at": workflow_request.as_of,
            "updated_at": workflow_request.as_of, "graph_version": runs.GRAPH_VERSION,
            "state_schema_version": runs.STATE_SCHEMA_VERSION,
        }
        rows[row["run_id"]] = row
        digests[row["run_id"]] = {}
        return row

    def record(conn, row, epoch, name, value):
        digests[row["run_id"]][name] = value
        if fault == "after_collect" and name == "collect":
            raise db.DbConnectionError("db_unavailable")

    def finish(conn, row, epoch, actor, *, state=None, failure=None, resumed=False):
        if state is None:
            return SimpleNamespace(reason=failure, lifecycle="failed", analysis=None)
        return SimpleNamespace(reason=state.reason, lifecycle=state.run_status, analysis=state.analysis)

    actual_get_tuple = saver_without_sql.get_tuple

    def restore(config):
        assert_business_tracing_disabled()
        result = actual_get_tuple(config)
        if result is not None:
            checkpoint_reads.append(True)
        return result

    monkeypatch.setattr(runs, "_connect", lambda _: (Connection(), saver_without_sql))
    monkeypatch.setattr(runs, "_new_run_id", lambda: next(run_refs))
    monkeypatch.setattr(runs, "_recorded_knowledge_permitted", lambda *_: None)
    monkeypatch.setattr(runs, "_policy_scope", prepare_scope)
    monkeypatch.setattr(runs, "_register", register)
    monkeypatch.setattr(runs, "_record", lambda _, run_id: rows.get(run_id))
    monkeypatch.setattr(runs, "_audit", lambda *args: None)
    monkeypatch.setattr(runs, "_try_lock", lambda *_: True)
    monkeypatch.setattr(runs, "_begin_epoch", lambda *_: 1)
    monkeypatch.setattr(runs, "_record_digest", record)
    monkeypatch.setattr(runs, "_finish", finish)
    monkeypatch.setattr(saver_without_sql, "get_tuple", restore)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr(Client, "__init__", trap("client"))
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, trap("socket"))
    for name in ("create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, name, trap("socket"))

    callback = CallbackSpy()
    ambient_tracer = tracing_v2_callback_var.set(callback)
    child = var_child_runnable_config.set({"callbacks": [callback]})
    try:
        with tracing_context(enabled=True, parent=False, metadata={"scope": "synthetic-ambient"}):
            allow = lambda *_: True
            started = runs.start_run(request, current, principal, allow, None, tracer=explicit_tracer())
            assert started.reason == "proposals_ready"
            fault = "after_collect"
            with pytest.raises(runs.RunRefused, match="^db_unavailable$"):
                runs.start_run(request, current, principal, allow, None, tracer=explicit_tracer())
            run_id = next(reversed(rows))
            before = len(checkpoint_reads)
            status = runs.get_run_status(run_id, principal, allow, None, deps=current)
            assert status.steps == ()
            assert len(checkpoint_reads) > before

            fault = None
            resumed = runs.resume_run(run_id, current, principal, allow, None, tracer=explicit_tracer())
            assert resumed.code == "resumed" and resumed.status.reason == "proposals_ready"

            def fail(state, runtime):
                assert_business_tracing_disabled()
                raise ValueError("private node details")

            monkeypatch.setattr(nodes, "classify_signal", fail)
            failed = runs.start_run(request, current, principal, allow, None, tracer=explicit_tracer())
            assert failed.reason == "node_failed"
            assert list(digests[next(reversed(rows))]) == ["collect"]
    finally:
        var_child_runnable_config.reset(child)
        tracing_v2_callback_var.reset(ambient_tracer)
    assert prohibited == []
    if explicit_observation:
        assert len(receivers) == 4
        assert all(receiver.closed and receiver.runs[0]["name"] == "run" for receiver in receivers)
        assert [(receiver.runs[0]["outputs"]["entry"], receiver.runs[0]["outputs"]["reason"])
                for receiver in receivers] == [
            ("start_run", "proposals_ready"), ("start_run", "db_unavailable"),
            ("resume_run", "proposals_ready"), ("start_run", "node_failed"),
        ]
        payload = json.dumps([receiver.runs for receiver in receivers], default=str)
        assert "synthetic-ambient" not in payload
        assert "private node details" not in payload


@pytest.mark.parametrize("suffix_sample", [0.0, 0.25, 1e-7, 0.12345678901234567])
def test_postgres_channel_version_formats_preserve_completed_steps(
    saver_without_sql, deps, monkeypatch, suffix_sample,
):
    import json

    from langgraph.checkpoint.postgres import base as postgres_base

    from recon.workflow.checkpoint import NODES
    from recon.workflow.graph import _build_graph, _without_tracing
    from recon.workflow.scope import open_scope
    from recon.workflow.state import WorkflowInput
    from test_workflow_graph import REQUEST, candidate, seed_cache

    monkeypatch.setattr(postgres_base.random, "random", lambda: suffix_sample)
    current = deps()
    seed_cache(current, json.dumps({"drafts": [candidate()]}))
    request = WorkflowInput(**REQUEST)
    scope = open_scope(request, current)
    config = thread_config("0e439fcb-12e8-4a16-89b4-e1b0b0930b49")

    with _without_tracing():
        graph = _build_graph(saver_without_sql)
        finished = WorkflowState.model_validate(
            graph.invoke(WorkflowState(**REQUEST), config, context=scope, durability="sync")
        )
        saved = graph.get_state(config)

    assert (finished.run_status, finished.reason) == ("completed", "proposals_ready")
    assert tuple(step.node for step in finished.steps) == NODES
    assert WorkflowState.model_validate(saved.values) == finished
    assert saved.next == ()


@pytest.mark.parametrize("suffix", ["0000000000001.25", "00000000000000-1", "0.25000000000000",
                                    "00000000001e+007", "not-a-version"])
def test_channel_version_rejects_impossible_postgres_suffix(suffix):
    from recon.workflow.checkpoint import _versions

    with pytest.raises(CheckpointWriteRefused, match="^checkpoint_write_refused$"):
        _versions({"run_status": "0" * 31 + "1." + suffix})


@pytest.mark.parametrize("payload", [
    "review", "가나다", ["approve"], {"other": "approve"},
    {"round_ref": "round-short"}, {"round_ref": "round-" + "a" * 32, "extra": "body"},
])
def test_r6_interrupt_rejects_payload_on_store_and_decode(payload):
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from langgraph.types import Interrupt
    from recon.workflow.checkpoint import CheckpointInvalid, SafePostgresSaver

    saver = SafePostgresSaver(None)
    task_id = "0e439fcb-12e8-4a16-89b4-e1b0b0930b49"
    with pytest.raises(CheckpointWriteRefused, match="checkpoint_write_refused"):
        saver._dump_writes(task_id, "", task_id, task_id, "",
                           [("__interrupt__", (Interrupt(payload, id="a" * 32),))])
    _, packed = JsonPlusSerializer().dumps_typed([{"id": "a" * 32, "value": payload}])
    with pytest.raises(CheckpointInvalid, match="checkpoint_invalid"):
        saver.serde.loads_typed(("recon-interrupts", packed))


@pytest.mark.parametrize("payload", [
    "approve", "가나다", ["approve"], {"decision": "reject"},
    {"round_ref": "round-" + "a" * 32, "decision": "hold"},
    {"round_ref": "round-" + "a" * 32, "decision": "approve", "note": "업무원문"},
])
def test_r6_resume_rejects_unapproved_value(payload):
    from recon.workflow.checkpoint import _channel

    with pytest.raises(CheckpointWriteRefused, match="checkpoint_write_refused"):
        _channel("__resume__", payload)


def test_r6_digest_is_recorded_before_collect_is_persisted(saver_without_sql, deps, monkeypatch):
    from recon import db
    from recon.workflow import runs
    from recon.workflow.graph import _without_tracing
    from recon.workflow.scope import open_scope
    from recon.workflow.state import WorkflowInput
    from test_workflow_graph import REQUEST

    initial = WorkflowState(**REQUEST)
    scope = open_scope(WorkflowInput(**REQUEST), deps())
    row = dict(REQUEST, thread_id="0e439fcb-12e8-4a16-89b4-e1b0b0930b49",
               rules_version=None, knowledge_version=None)

    def interrupt(*args):
        raise db.DbConnectionError("db_unavailable")

    monkeypatch.setattr(runs, "_record_digest", interrupt)
    with _without_tracing(), pytest.raises(db.DbConnectionError):
        runs._execute(None, saver_without_sql, row, scope, None, 1,
                      runs._build_graph(saver_without_sql), initial)
    saved = saver_without_sql.get_tuple(thread_config(row["thread_id"]))
    assert not any(name == "steps" for _, name, _ in saved.pending_writes)
    assert not saved.checkpoint["channel_values"].get("steps")


@pytest.mark.parametrize("boundary", ["digest", "pending", "checkpoint"])
def test_r6_resume_verifies_original_digest_at_each_write_boundary(
    saver_without_sql, deps, monkeypatch, boundary,
):
    import json

    from recon import db
    from recon.workflow import checkpoint, runs
    from recon.workflow.graph import _without_tracing
    from recon.workflow.rehydrate import ContextMismatch
    from recon.workflow.scope import open_scope
    from test_workflow_graph import REQUEST, candidate, seed_cache

    current = deps()
    seed_cache(current, json.dumps({"drafts": [candidate()]}))
    row = dict(REQUEST, thread_id="0e439fcb-12e8-4a16-89b4-e1b0b0930b49",
               rules_version=None, knowledge_version=None, lifecycle="running",
               graph_version=checkpoint.GRAPH_VERSION,
               state_schema_version=checkpoint.STATE_SCHEMA_VERSION)
    saved_digests = {}

    class Connection:
        def execute(self, sql, params):
            assert "recon.workflow_step_digest" in sql
            return [{"node": name, "digest": value} for name, value in saved_digests.items()]

    conn = Connection()
    def prepare_scope(conn, request, deps, policy, **kwargs):
        scope = open_scope(request, deps)
        scope.capture_draft_digest = True
        return scope

    def record(conn, row, epoch, name, value):
        if saved_digests.setdefault(name, value) != value:
            raise ContextMismatch()

    finish_calls = []
    def finish(*args, state, **kwargs):
        finish_calls.append(state)
        return state

    monkeypatch.setattr(runs, "_record_digest", record)
    monkeypatch.setattr(runs, "_recorded_knowledge_permitted", lambda *_: None)
    monkeypatch.setattr(runs, "_policy_scope", prepare_scope)
    monkeypatch.setattr(runs, "_begin_epoch", lambda *_: 1)
    monkeypatch.setattr(runs, "_finish", finish)
    initial = runs._initial(row)
    with _without_tracing(), monkeypatch.context() as patch:
        put = saver_without_sql.put

        def save(config, saved, metadata, versions):
            if metadata["step"] != 1:
                return put(config, saved, metadata, versions)
            if boundary == "checkpoint":
                put(config, saved, metadata, versions)
            raise db.DbConnectionError("db_unavailable")

        def record_and_stop(*args):
            record(*args)
            raise db.DbConnectionError("db_unavailable")

        if boundary == "digest":
            patch.setattr(runs, "_record_digest", record_and_stop)
        else:
            patch.setattr(saver_without_sql, "put", save)
        with pytest.raises(db.DbConnectionError, match="db_unavailable"):
            runs._execute(conn, saver_without_sql, row, prepare_scope(None, initial, current, None),
                          None, 1, runs._build_graph(saver_without_sql), initial)
    assert list(saved_digests) == ["collect"]
    config = thread_config(row["thread_id"])
    saved = saver_without_sql.get_tuple(config)
    committed = checkpoint.load_state(saver_without_sql, row["thread_id"])
    assert bool(committed.steps) is (boundary == "checkpoint")
    assert any(name == "steps" for _, name, _ in saved.pending_writes) is (boundary == "pending")

    if boundary != "digest":
        value = saved_digests.pop("collect")
        with _without_tracing(), pytest.raises(checkpoint.CheckpointInvalid, match="checkpoint_invalid"):
            runs._resume_locked(conn, saver_without_sql, row, current, None, None)
        assert not saved_digests and not finish_calls
        saved_digests["collect"] = value

    event, = current.collector.records
    current.collector.records = [event.model_copy(update={"text": "Changed synthetic body"})]
    with _without_tracing(), pytest.raises(ContextMismatch, match="resume_context_mismatch"):
        runs._resume_locked(conn, saver_without_sql, row, current, None, None)
    assert list(saved_digests) == ["collect"] and not finish_calls

    current.collector.records = [event]
    with _without_tracing():
        result = runs._resume_locked(conn, saver_without_sql, row, current, None, None)
    assert result.reason == "proposals_ready"
    assert tuple(saved_digests) == checkpoint.NODES
