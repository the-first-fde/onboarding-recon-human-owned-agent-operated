from datetime import datetime, timezone

import pytest

from conftest import clear_db_credentials
from recon.workflow.checkpoint import CheckpointWriteRefused, SafeSerializer, thread_config
from recon.workflow.state import WorkflowState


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
    interrupt = Interrupt("review", id="a" * 32)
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
        assert interrupt("review") == "approve"
        return {"run_status": "completed", "analysis": "analyzed", "reason": "no_proposals"}

    builder = StateGraph(WorkflowState)
    builder.add_node("review", review)
    builder.add_edge(START, "review")
    graph = builder.compile(checkpointer=saver_without_sql)
    config = thread_config("0e439fcb-12e8-4a16-89b4-e1b0b0930b49")
    with _without_tracing():
        assert graph.invoke(WorkflowState(**REQUEST), config, durability="sync")["__interrupt__"]
        resumed = graph.invoke(Command(resume="approve"), config, durability="sync")
        assert resumed["reason"] == "no_proposals"
        assert graph.invoke(Command(resume="approve"), config, durability="sync") == resumed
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


def test_persisted_entry_points_disable_tracing_through_graph_restore_and_failure(
    saver_without_sql, deps, monkeypatch,
):
    clear_db_credentials(monkeypatch)
    import json
    import socket
    from types import SimpleNamespace
    from uuid import uuid4

    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.runnables.config import var_child_runnable_config
    from langchain_core.tracers.context import tracing_v2_callback_var
    from langsmith import Client, tracing_context
    from recon import db
    from recon.workflow import nodes, runs
    from recon.workflow.digests import knowledge_version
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

        def execute(self, sql, params):
            assert "FROM recon.workflow_step_digest" in sql
            return [{"node": node, "digest": value} for node, value in digests[params[0]].items()]

    def prepare_scope(conn, workflow_request, dependencies, policy, **kwargs):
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
        return SimpleNamespace(reason=state.reason if state is not None else failure)

    actual_get_tuple = saver_without_sql.get_tuple

    def restore(config):
        result = actual_get_tuple(config)
        if result is not None:
            checkpoint_reads.append(True)
        return result

    monkeypatch.setattr(runs, "_connect", lambda _: (Connection(), saver_without_sql))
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
    tracer = tracing_v2_callback_var.set(callback)
    child = var_child_runnable_config.set({"callbacks": [callback]})
    try:
        with tracing_context(enabled=True, parent=False):
            allow = lambda *_: True
            assert runs.start_run(request, current, principal, allow, None).reason == "proposals_ready"
            fault = "after_collect"
            with pytest.raises(runs.RunRefused, match="^db_unavailable$"):
                runs.start_run(request, current, principal, allow, None)
            run_id = next(reversed(rows))
            before = len(checkpoint_reads)
            status = runs.get_run_status(run_id, principal, allow, None, deps=current)
            assert [step.node for step in status.steps] == ["collect"]
            assert len(checkpoint_reads) > before

            fault = None
            resumed = runs.resume_run(run_id, current, principal, allow, None)
            assert resumed.code == "resumed" and resumed.status.reason == "proposals_ready"

            def fail(state):
                raise ValueError("private node details")

            monkeypatch.setattr(nodes, "classify_signal", fail)
            assert runs.start_run(request, current, principal, allow, None).reason == "node_failed"
    finally:
        var_child_runnable_config.reset(child)
        tracing_v2_callback_var.reset(tracer)
    assert prohibited == []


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
