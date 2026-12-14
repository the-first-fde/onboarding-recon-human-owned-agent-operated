"""Crash and resume using separate Python interpreters and the same database."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from recon import db
from recon.workflow import checkpoint, runs
from test_workflow_postgres_integration import (
    OPERATIONS, PRINCIPAL, allow, connect, start, workflow_database,
)
from test_db_integration import isolated_objects
from test_kms_import_integration import kms
from test_workflow_graph import deps

pytestmark = pytest.mark.skipif(os.environ.get("RECON_DB_TESTS") != "1",
                                reason="RECON_DB_TESTS is not enabled")
ROOT = Path(__file__).resolve().parents[1]
_CHILD = """
import json
import os
from pathlib import Path
import sys
import time

from pytest import MonkeyPatch
from recon import db
from recon.workflow import checkpoint, runs
from test_workflow_graph import deps
from test_workflow_postgres_integration import OPERATIONS, PRINCIPAL, REQUEST_FIELDS, allow

phase, directory, approval, run_id, node = sys.argv[1:]
with MonkeyPatch.context() as patch:
    current = deps.__wrapped__(Path(directory), patch)()
    patch.setattr(runs, "_APPROVAL_LIST", Path(approval))
    app = db.load_settings()
    if phase == "resume_event":
        event, = current.collector.records
        current.collector.records = [event.model_copy(update={"text": "Changed synthetic body"})]
    if phase == "resume_response":
        path, = current.llm_cache_dir.glob("*.json")
        cached = json.loads(path.read_text(encoding="utf-8"))
        value = json.loads(cached["response"])
        value["drafts"][0]["proposed"] += " Changed wording."
        cached["response"] = json.dumps(value)
        path.write_text(json.dumps(cached), encoding="utf-8", newline="\\n")
    if phase == "registered":
        original = runs._register
        def register(*args, **kwargs):
            original(*args, **kwargs)
            os._exit(47)
        patch.setattr(runs, "_register", register)
    elif phase == "pending":
        original = checkpoint.SafePostgresSaver.put_writes
        def put_writes(self, config, writes, task_id, task_path=""):
            result = original(self, config, writes, task_id, task_path)
            if any(name == "steps" and value and value[-1]["node"] == node
                   for name, value in writes):
                os._exit(47)
            return result
        patch.setattr(checkpoint.SafePostgresSaver, "put_writes", put_writes)
    elif phase in {"before_checkpoint", "checkpoint", "end"}:
        original = checkpoint.SafePostgresSaver.put
        def put(self, config, saved, metadata, versions):
            if phase == "before_checkpoint":
                os._exit(47)
            result = original(self, config, saved, metadata, versions)
            values = saved["channel_values"]
            if (phase == "checkpoint" and metadata["step"] == checkpoint.NODES.index(node) + 1
                    or phase == "end" and values.get("run_status") == "completed"):
                os._exit(47)
            return result
        patch.setattr(checkpoint.SafePostgresSaver, "put", put)
    elif phase == "digest":
        original = runs._record_digest
        def record(conn, row, epoch, name, value):
            original(conn, row, epoch, name, value)
            if name == node:
                os._exit(47)
        patch.setattr(runs, "_record_digest", record)
    elif phase == "waiting":
        original = runs._record_digest
        def record(conn, row, epoch, name, digest):
            original(conn, row, epoch, name, digest)
            pid = conn.info.backend_pid
            (Path(directory) / "ready").write_text(str(pid), encoding="utf-8", newline="\\n")
            deadline = time.monotonic() + 30
            while not (Path(directory) / "continue").exists():
                if time.monotonic() > deadline:
                    os._exit(48)
                time.sleep(0.05)
        patch.setattr(runs, "_record_digest", record)
    if run_id:
        from recon.workflow import nodes
        executed = []
        build = runs._build_graph
        def observe_execution(saver):
            with MonkeyPatch.context() as node_patch:
                for name in checkpoint.NODES:
                    handler = getattr(nodes, name)
                    def observe(state, runtime, name=name, handler=handler):
                        executed.append(name)
                        return handler(state, runtime)
                    node_patch.setattr(nodes, name, observe)
                return build(saver)
        patch.setattr(runs, "_build_graph", observe_execution)
        tracer = None
        if phase == "observed_resume":
            from eval.equivalence_trace import Receiver
            from recon.tracing import LangSmithTracer
            from recon.workflow.observe import WORKFLOW_PROFILE
            receiver = Receiver()
            tracer = LangSmithTracer(lambda: receiver, profile=WORKFLOW_PROFILE)
        outcome = runs.resume_run(run_id, current, PRINCIPAL, allow, app,
                                  operations_policy=OPERATIONS, tracer=tracer)
        result = {"code": outcome.code,
                  "reason": outcome.status.reason if outcome.status else None,
                  "ids": list(outcome.status.proposal_ids) if outcome.status else [],
                  "executed": executed}
        if tracer is not None:
            result["trace"] = [[row["name"], row["outputs"]] for row in receiver.runs]
        print(json.dumps(result))
    else:
        try:
            runs.start_run(REQUEST_FIELDS, current, PRINCIPAL, allow, app,
                           operations_policy=OPERATIONS)
        except runs.RunRefused as error:
            print(json.dumps({"code": error.code}))
"""


def child_args(fixture, phase, run_id="", node="collect"):
    env = {key: value for key, value in os.environ.items()
           if key.upper() not in db._PRIVILEGED_ENV_KEYS and not key.upper().startswith("PG")}
    env["RECON_DATABASE_URL"] = fixture.app.url
    env["PYTHONPATH"] = os.pathsep.join(str(path) for path in (ROOT / "src", ROOT, ROOT / "tests"))
    args = [sys.executable, "-c", _CHILD, phase, str(fixture.root), str(fixture.approval), run_id, node]
    return args, env


def run_child(fixture, phase, run_id="", node="collect"):
    args, env = child_args(fixture, phase, run_id, node)
    return subprocess.run(args, env=env, cwd=ROOT, capture_output=True, encoding="utf-8", timeout=40)


def running_registration(fixture):
    with connect(fixture.owner) as conn:
        return conn.execute(
            "SELECT * FROM recon.workflow_run WHERE lifecycle='running' ORDER BY created_at DESC LIMIT 1"
        ).fetchone()


@pytest.mark.parametrize("phase", ["registered", "before_checkpoint", "pending", "checkpoint", "digest", "end"])
def test_restart_at_commit_boundaries(workflow_database, phase):
    fixture = workflow_database
    normal = start(fixture)
    assert (normal.lifecycle, normal.reason) == ("completed", "proposals_ready")
    assert tuple(step.node for step in normal.steps) == checkpoint.NODES
    failed_process = run_child(fixture, phase)
    assert failed_process.returncode == 47, (
        f"child returned {failed_process.returncode}; diagnostic output withheld")
    registration = running_registration(fixture)
    with connect(fixture.app) as conn:
        saver = checkpoint.open_checkpointer(conn)
        config = checkpoint.thread_config(registration["thread_id"])
        saved = saver.get_tuple(config)
        if phase in {"pending", "checkpoint", "digest"}:
            recorded = conn.execute("SELECT node FROM recon.workflow_step_digest WHERE run_id=%s",
                                    (registration["run_id"],)).fetchall()
            assert recorded == [{"node": "collect"}]
            committed = checkpoint.load_state(saver, registration["thread_id"])
            assert [step.node for step in committed.steps] == (["collect"] if phase == "checkpoint" else [])
            pending_result = any(channel == "steps" for _, channel, _ in saved.pending_writes)
            assert pending_result is (phase == "pending")
    restarted = run_child(fixture, "resume", registration["run_id"])
    assert restarted.returncode == 0
    result = json.loads(restarted.stdout)
    assert result["code"] == "resumed"
    completed_before_restart = {"checkpoint": 1, "pending": 1, "end": len(normal.steps)}.get(phase, 0)
    assert result["executed"] == [step.node for step in normal.steps[completed_before_restart:]]
    assert (result["reason"], result["ids"]) == (normal.reason, list(normal.proposal_ids))
    with connect(fixture.owner) as conn:
        stored = runs._record(conn, registration["run_id"])
        assert stored["thread_id"] == registration["thread_id"]
        assert conn.execute("SELECT count(*) AS n FROM recon.workflow_step_digest WHERE run_id=%s",
                            (stored["run_id"],)).fetchone()["n"] == len(normal.steps)


@pytest.mark.parametrize("phase", ["pending", "checkpoint", "digest"])
@pytest.mark.parametrize("node,resume", [("collect", "resume_event"), ("draft", "resume_response")])
def test_r6_restart_refuses_changed_node_input(workflow_database, phase, node, resume):
    fixture = workflow_database
    assert run_child(fixture, phase, node=node).returncode == 47
    row = running_registration(fixture)
    key = (row["run_id"],)
    with connect(fixture.owner) as owner:
        digests = "SELECT node,digest FROM recon.workflow_step_digest WHERE run_id=%s ORDER BY node"
        before = owner.execute(digests, key).fetchall()
        assert {item["node"] for item in before} == set(checkpoint.NODES[:checkpoint.NODES.index(node) + 1])
        restarted = run_child(fixture, resume, row["run_id"])
        assert restarted.returncode == 0
        result = json.loads(restarted.stdout)
        assert result == {"code": "resume_context_mismatch", "reason": None, "ids": [],
                          "executed": [node] if phase == "digest" else []}
        assert owner.execute(digests, key).fetchall() == before
        assert runs._record(owner, row["run_id"])["lifecycle"] == "running"
        assert owner.execute(
            """SELECT event,reason FROM recon.workflow_audit WHERE run_id=%s
               ORDER BY audit_id""", key,
        ).fetchall() == [{"event": "run_started", "reason": None},
                         {"event": "resume_requested", "reason": None},
                         {"event": "resume_refused", "reason": "resume_context_mismatch"}]


def test_live_lock_and_terminated_backend_fence(workflow_database):
    fixture = workflow_database
    args, env = child_args(fixture, "waiting")
    with subprocess.Popen(args, env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          encoding="utf-8") as original:
        path = fixture.root / "ready"
        try:
            deadline = time.monotonic() + 20
            while not path.exists() and original.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert path.exists()
            row = running_registration(fixture)
            busy = run_child(fixture, "resume", row["run_id"])
            assert busy.returncode == 0 and json.loads(busy.stdout)["code"] == "run_busy"
            pid = int(path.read_text(encoding="utf-8"))
            with db.connect_psycopg(fixture.admin, dbname=fixture.dbname, autocommit=True) as admin:
                assert admin.execute("SELECT pg_terminate_backend(%s,5000)", (pid,)).fetchone()[0]
            resumed = run_child(fixture, "resume", row["run_id"])
            assert resumed.returncode == 0 and json.loads(resumed.stdout)["code"] == "resumed"
            result = json.loads(resumed.stdout)
            assert result["reason"] == "proposals_ready"
            assert result["executed"] == list(checkpoint.NODES)
            (fixture.root / "continue").touch()
            stdout, _ = original.communicate(timeout=10)
            assert json.loads(stdout)["code"] == "db_unavailable"
            with connect(fixture.owner) as conn:
                current = runs._record(conn, row["run_id"])
                assert current["execution_epoch"] == row["execution_epoch"] + 1
                assert current["lifecycle"] == "completed"
        finally:
            if original.poll() is None:
                original.kill()
                original.wait(timeout=10)


@pytest.mark.parametrize("kind", ["knowledge", "rules", "policy", "event", "stored_response"])
def test_resume_refuses_changed_approved_context(workflow_database, kind, monkeypatch):
    from dataclasses import replace

    from recon.access import AccessPolicy
    from recon.knowledge import KnowledgeBase

    fixture = workflow_database
    # Crash after all graph effects are persisted and before publishing the result.
    assert run_child(fixture, "end").returncode == 47
    row = running_registration(fixture)
    current = fixture.deps
    if kind == "knowledge":
        template, source = current.kb.docs
        changed = source.model_copy(update={"body": source.body + " Synthetic revision."})
        current = replace(current, kb=KnowledgeBase((template, changed)))
    elif kind == "rules":
        current = replace(current, rules={"different": []})
    elif kind == "policy":
        current = replace(current, policy=AccessPolicy(frozenset({("gmail", "received")})))
    elif kind == "event":
        event, = current.collector.records
        current.collector.records = [event.model_copy(update={"text": "Changed synthetic body"})]
    elif kind == "stored_response":
        path, = current.llm_cache_dir.glob("*.json")
        cached = json.loads(path.read_text(encoding="utf-8"))
        value = json.loads(cached["response"])
        value["drafts"][0]["proposed"] = "Changed synthetic wording"
        cached["response"] = json.dumps(value)
        path.write_text(json.dumps(cached), encoding="utf-8", newline="\n")
    calls = []
    def forbidden_graph_execution(*args, **kwargs):
        calls.append(True)
        pytest.fail("Workflow graph ran before validating its context")

    monkeypatch.setattr(runs, "_execute", forbidden_graph_execution)
    result = runs.resume_run(row["run_id"], current, PRINCIPAL, allow, fixture.app,
                             operations_policy=OPERATIONS)
    expected = "knowledge_unapproved" if kind == "knowledge" else "resume_context_mismatch"
    assert result.code == expected and calls == []


def test_restart_with_observed_rehydration(workflow_database):
    from recon.workflow.observe import correlation_ref

    fixture = workflow_database
    baseline_crash = run_child(fixture, "checkpoint", node="draft")
    assert baseline_crash.returncode == 47
    baseline_row = running_registration(fixture)
    baseline = run_child(fixture, "resume", baseline_row["run_id"])
    assert baseline.returncode == 0
    expected = json.loads(baseline.stdout)
    assert expected["code"] == "resumed"

    crash = run_child(fixture, "checkpoint", node="draft")
    assert crash.returncode == 47
    registration = running_registration(fixture)
    resumed = run_child(fixture, "observed_resume", registration["run_id"])
    assert resumed.returncode == 0
    result = json.loads(resumed.stdout)
    assert (result["code"], result["reason"], result["executed"]) == (
        "resumed", "proposals_ready", ["judge_rules", "verify_reflection"])
    assert (result["ids"], result["reason"]) == (expected["ids"], expected["reason"])
    with connect(fixture.owner) as conn:
        counts = [conn.execute("SELECT count(*) AS n FROM recon.workflow_step_digest WHERE run_id=%s",
                               (row["run_id"],)).fetchone()["n"]
                  for row in (baseline_row, registration)]
    assert counts == [len(checkpoint.NODES)] * 2
    trace = dict(result["trace"])
    assert list(trace) == ["run", "rehydrate", *result["executed"]]
    assert trace["run"]["correlation_ref"] == correlation_ref(registration["run_id"])
    assert trace["run"]["execution_epoch"] == registration["execution_epoch"] + 1
    assert trace["run"]["completion_attempts"] == trace["run"]["cache_hits"] == 0
    assert trace["rehydrate"]["nodes_rehydrated"] == 4
    assert trace["rehydrate"]["completion_attempts"] == trace["rehydrate"]["cache_hits"] == 1
