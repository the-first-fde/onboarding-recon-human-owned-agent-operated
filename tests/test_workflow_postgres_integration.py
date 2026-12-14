"""E13-02 on an isolated, explicitly selected PostgreSQL test database."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from conftest import clear_db_credentials
from recon import db, kms_db
from recon.workflow import checkpoint, ledger, runs
from test_db_integration import isolated_objects
from test_kms_import_integration import kms
from test_workflow_graph import REQUEST, candidate, deps, seed_cache
from test_workflow_runs import write_edition_file

pytestmark = pytest.mark.skipif(os.environ.get("RECON_DB_TESTS") != "1",
                                reason="RECON_DB_TESTS is not enabled")
PRINCIPAL = runs.RunPrincipal(actor_ref="fixture-owner")
REQUEST_FIELDS = {key: value for key, value in REQUEST.items() if key != "run_id"}
OPERATIONS = SimpleNamespace(halted=lambda: False)


def allow(*args):
    return True


@pytest.fixture
def workflow_database(kms, isolated_objects, deps, tmp_path, monkeypatch):
    engine, _, _ = kms
    current = deps()
    monkeypatch.setenv("RECON_DRAFT_MODEL", "workflow-fixture-model")
    seed_cache(current, json.dumps({"drafts": [candidate()]}))
    approvals = [
        dict(doc_id=doc.id, version=doc.version, access_scope=doc.access_scope,
             content_hash=kms_db.content_hash(doc), edition_hash=kms_db.edition_hash(doc))
        for doc in current.kb.docs
    ]
    path = tmp_path / "approvals.yaml"
    path.write_text(yaml.safe_dump({"editions": approvals}), encoding="utf-8", newline="\n")
    approval_hash = kms_db.file_hash(path.read_bytes())
    fixture_hash = "a" * 64
    app = db.DbSettings(isolated_objects["env"]["RECON_DATABASE_URL"])
    owner = db.DbSettings(isolated_objects["env"]["RECON_DB_MIGRATION_URL"])
    with db.connect_psycopg(owner, autocommit=True) as conn:
        index = conn.execute(
            "INSERT INTO recon.index_version(status,manifest_digest) VALUES ('building',%s) RETURNING index_version_id",
            (fixture_hash,),
        ).fetchone()[0]
        for doc in current.kb.docs:
            digest = kms_db.content_hash(doc)
            write_edition_file(doc)
            file_hash = kms_db.file_hash(doc.path.read_bytes())
            conn.execute(
                """INSERT INTO recon.knowledge_doc
                   (doc_id,version,kind,title,source,kms_path,body,content_hash,file_hash,observed_at,
                    observed_basis,observed_precision,observed_kind,first_index_version_id,effective_from,
                    approval_status,approval_source_kind,approval_source_path,approval_source_hash)
                   VALUES (%s,%s,%s,%s,%s,'fixture.md',%s,%s,%s,%s,%s,%s,%s,%s,%s,
                           'approved','repo_approval_list','fixture.yaml',%s)""",
                (doc.id, doc.version, doc.kind, doc.title, doc.source, doc.body, digest, file_hash,
                 doc.observed_at, doc.observed_basis, doc.observed_precision, doc.observed_kind,
                 index, doc.effective_from, approval_hash),
            )
            conn.execute("""INSERT INTO recon.access_current(doc_id,version,access_scope,source_file_hash)
                            VALUES (%s,%s,%s,%s)""", (doc.id, doc.version, doc.access_scope, file_hash))
        conn.execute("""INSERT INTO recon.access_sync_state(id,status,checked_at,manifest_digest)
                        VALUES (1,'verified',now(),%s)""", (fixture_hash,))
    monkeypatch.setattr(runs, "_APPROVAL_LIST", path.resolve())
    admin_settings = db.DbSettings(isolated_objects["env"]["RECON_DB_ADMIN_URL"])
    clear_db_credentials(monkeypatch)
    return SimpleNamespace(app=app, owner=owner, engine=engine, deps=current, approval=path.resolve(),
                           root=tmp_path, admin=admin_settings, dbname=isolated_objects["db"])


def start(fixture):
    return runs.start_run(REQUEST_FIELDS, fixture.deps, PRINCIPAL, allow, fixture.app,
                          operations_policy=OPERATIONS)


def connect(settings):
    conn = db.connect_psycopg(settings, autocommit=True)
    checkpoint.open_checkpointer(conn)
    return conn


def test_permissions_audit_privacy_and_purge(workflow_database):
    fixture = workflow_database
    result = start(fixture)
    assert (result.lifecycle, result.reason) == ("completed", "proposals_ready")
    assert len(result.proposal_ids) == 1
    db.check_database(fixture.engine)
    with connect(fixture.app) as conn:
        saver = checkpoint.open_checkpointer(conn)
        row = runs._record(conn, result.run_id)
        subject = ledger.ReviewSubject(knowledge_digest=row["knowledge_digest"],
                                        rules_digest=row["rules_digest"], prompt_digest=row["prompt_digest"],
                                        result_digest="1" * 64)
        first = ledger.open_review_round(conn, result.run_id, result.proposal_ids[0], subject)
        assert first.decision_version == 1
        for operation in (saver.setup, lambda: saver.delete_thread(row["thread_id"]),
                          lambda: saver.prune([row["thread_id"]], strategy="delete"),
                          lambda: conn.execute("UPDATE recon.workflow_run SET signal_ref=signal_ref"),
                          lambda: conn.execute("UPDATE recon.workflow_audit SET event=event"),
                          lambda: conn.execute("DELETE FROM recon.workflow_audit"),
                          lambda: conn.execute("TRUNCATE recon.workflow_audit"),
                          lambda: conn.execute("CREATE TABLE recon.forbidden_test(id int)")):
            with pytest.raises(checkpoint.DatabaseDriverError) as error:
                operation()
            assert error.value.sqlstate == "42501"
        for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
            with pytest.raises(checkpoint.DatabaseDriverError) as error:
                conn.execute(f"DELETE FROM recon.{table} WHERE thread_id=%s", (row["thread_id"],))
            assert error.value.sqlstate == "42501"

    def approve():
        with connect(fixture.app) as conn:
            return ledger.record_decision(conn, result.run_id, result.proposal_ids[0], first.round_ref, "approve",
                                          PRINCIPAL.actor_ref, subject).code

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: approve(), range(2))) == ["duplicate", "recorded"]
    with connect(fixture.app) as conn:
        repeated = ledger.record_decision(conn, result.run_id, result.proposal_ids[0], first.round_ref, "approve",
                                          PRINCIPAL.actor_ref, subject)
        assert (repeated.code, repeated.decision_version) == ("duplicate", 1)
        assert ledger.record_decision(conn, result.run_id, result.proposal_ids[0], first.round_ref, "reject",
                                      PRINCIPAL.actor_ref, subject).code == "decision_conflict"
        changed = subject.model_copy(update={"result_digest": "2" * 64})
        assert ledger.record_decision(conn, result.run_id, result.proposal_ids[0], first.round_ref, "approve",
                                      PRINCIPAL.actor_ref, changed).code == "decision_subject_changed"
        second = ledger.open_review_round(conn, result.run_id, result.proposal_ids[0], changed)
        assert second.decision_version == 2
        assert ledger.record_decision(conn, result.run_id, result.proposal_ids[0], second.round_ref,
                                      "approve", PRINCIPAL.actor_ref, subject).code == "decision_subject_changed"
        assert ledger.record_decision(conn, result.run_id, result.proposal_ids[0], first.round_ref,
                                      "approve", PRINCIPAL.actor_ref, subject).code == "duplicate"
    with connect(fixture.owner) as conn:
        for statement in ("UPDATE recon.workflow_run SET graph_version=graph_version",
                          "UPDATE recon.workflow_audit SET event=event",
                          "DELETE FROM recon.workflow_audit", "TRUNCATE recon.workflow_audit"):
            with pytest.raises(checkpoint.DatabaseDriverError) as error:
                conn.execute(statement)
            assert error.value.sqlstate == "P0001"
        for statement in ("TABLE recon.checkpoint_migrations", "TABLE recon.checkpoints",
                          "TABLE recon.checkpoint_blobs", "TABLE recon.checkpoint_writes"):
            rows = conn.execute(statement).fetchall()
            corpus = repr(rows).encode("utf-8")
            markers = ("PRIVATE PROPOSAL TEXT", "PRIVATE EVENT TITLE", "PRIVATE EVENT BODY",
                       "PRIVATE ACTOR", "PRIVATE CASE NAME", PRINCIPAL.actor_ref,
                       fixture.app.connection_parameters()["password"])
            if any(marker.encode("utf-8") in corpus for marker in markers):
                pytest.fail("Checkpoint table contains a forbidden marker")
        audit_sql = "SELECT * FROM recon.workflow_audit WHERE run_id=%s ORDER BY audit_id"
        old_audit = conn.execute(audit_sql, (result.run_id,)).fetchall()
        ledger.purge_checkpoints(conn, result.run_id, "fixture-approver")
        assert conn.execute("SELECT count(*) AS n FROM recon.review_decision").fetchone()["n"] == 1
        assert conn.execute("SELECT count(*) AS n FROM recon.workflow_audit").fetchone()["n"] > 3
        new_audit = conn.execute(audit_sql, (result.run_id,)).fetchall()
        assert new_audit[:-1] == old_audit
        assert (new_audit[-1]["event"], new_audit[-1]["actor_ref"]) == (
            "checkpoints_purged", "fixture-approver")
        for statement in ("TABLE recon.checkpoints", "TABLE recon.checkpoint_blobs",
                          "TABLE recon.checkpoint_writes"):
            assert conn.execute(statement).fetchall() == []
    assert runs.get_run_status(result.run_id, PRINCIPAL, allow, fixture.app,
                               deps=fixture.deps, operations_policy=OPERATIONS) == result


def test_denied_queries_and_foreign_resume_have_no_audit(workflow_database):
    fixture = workflow_database
    result = start(fixture)
    stranger = runs.RunPrincipal(actor_ref="fixture-stranger")
    missing = "run-" + "0" * 32
    with connect(fixture.owner) as conn:
        def events():
            return conn.execute("SELECT event,reason FROM recon.workflow_audit ORDER BY audit_id").fetchall()

        before = events()
        for key in (result.run_id, missing):
            with pytest.raises(runs.RunRefused, match="run_not_found"):
                runs.get_run_status(key, stranger, allow, fixture.app)
            assert runs.resume_run(key, fixture.deps, stranger, allow, fixture.app).code == "run_not_found"
        assert events() == before
        assert runs.resume_run(result.run_id, fixture.deps, PRINCIPAL,
                               lambda *_: False, fixture.app).code == "run_not_found"
        assert events()[-1] == {"event": "resume_refused", "reason": "permission_denied"}


def test_v0003_matches_postgres_saver_setup(workflow_database):
    from importlib import import_module
    from langgraph.checkpoint.postgres import PostgresSaver

    fixture = workflow_database
    revision = import_module("migrations.versions.0003_workflow_runs")
    assert len(PostgresSaver.MIGRATIONS) == len(revision.CHECKPOINT_DDL) == 10
    expected = tuple(ddl.strip().replace("CONCURRENTLY ", "") for ddl in PostgresSaver.MIGRATIONS)
    assert revision.CHECKPOINT_DDL == expected
    # Only the admin creates the comparison schema and assigns its owner. Setup runs as migrator.
    from psycopg import sql
    with connect(fixture.owner) as conn:
        current = conn.execute("SELECT current_user AS who").fetchone()["who"]
    with db.connect_psycopg(fixture.admin, dbname=fixture.dbname, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA saver_reference AUTHORIZATION {}").format(
            sql.Identifier(current)))
    with connect(fixture.owner) as conn:
        conn.execute("SET search_path TO saver_reference, public")
        PostgresSaver(conn).setup()

        def catalog(schema):
            columns = conn.execute("""
                SELECT table_name,column_name,data_type,column_default,is_nullable,ordinal_position
                FROM information_schema.columns WHERE table_schema=%s
                  AND table_name IN ('checkpoints','checkpoint_blobs','checkpoint_writes','checkpoint_migrations')
                ORDER BY table_name,ordinal_position
            """, (schema,)).fetchall()
            indexes = conn.execute("""
                SELECT tablename,indexname,replace(indexdef,%s,'') AS indexdef
                  FROM pg_indexes WHERE schemaname=%s
                  AND tablename IN ('checkpoints','checkpoint_blobs','checkpoint_writes','checkpoint_migrations')
                ORDER BY tablename,indexname
            """, (schema + ".", schema)).fetchall()
            return columns, indexes

        assert catalog("recon") == catalog("saver_reference")
        assert conn.execute("SELECT array_agg(v ORDER BY v) AS v FROM recon.checkpoint_migrations").fetchone()["v"] == list(range(10))


def test_interrupt_resumes_with_single_decision_and_no_prior_node_reexecution(workflow_database):
    from langgraph.graph import START, StateGraph
    from langgraph.types import Command, interrupt

    from recon.workflow.graph import _without_tracing
    from recon.workflow.state import WorkflowState

    fixture = workflow_database
    result = start(fixture)
    subject = ledger.ReviewSubject(knowledge_digest="1" * 64, rules_digest="2" * 64,
                                    prompt_digest="3" * 64, result_digest="4" * 64)
    completed = []

    def collect(state):
        completed.append("collect")
        return {"draft_valid": 1}

    def review(state):
        actual = interrupt({"round_ref": opened.round_ref})
        assert actual == decision
        return {"run_status": "completed", "analysis": "analyzed", "reason": "no_proposals"}

    with connect(fixture.app) as conn, _without_tracing():
        proposal = result.proposal_ids[0]
        opened = ledger.open_review_round(conn, result.run_id, proposal, subject)
        assert opened.decision_version == 1
        decision = {"round_ref": opened.round_ref, "decision": "approve"}
        builder = StateGraph(WorkflowState)
        builder.add_node("collect", collect)
        builder.add_node("review", review)
        builder.add_edge(START, "collect")
        builder.add_edge("collect", "review")
        graph = builder.compile(checkpointer=checkpoint.open_checkpointer(conn))
        import uuid
        config = checkpoint.thread_config(str(uuid.uuid4()))
        initial = WorkflowState(**REQUEST)
        paused = graph.invoke(initial, config, durability="sync")
        assert paused["__interrupt__"]
        previous = None
        for expected in ("recorded", "duplicate"):
            assert ledger.record_decision(conn, result.run_id, proposal, opened.round_ref, "approve",
                                          PRINCIPAL.actor_ref, subject).code == expected
            resumed = graph.invoke(Command(resume=decision), config, durability="sync")
            assert resumed["reason"] == "no_proposals"
            if previous is not None:
                assert resumed == previous
            previous = resumed
        assert completed == ["collect"]
        assert conn.execute("SELECT count(*) AS n FROM recon.review_decision").fetchone()["n"] == 1


def test_kms_policy_and_authority_are_revalidated(workflow_database, monkeypatch):
    from dataclasses import replace

    fixture = workflow_database
    original = runs._execute

    def interrupt_after_registration(*args, **kwargs):
        raise runs.RunRefused("db_unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_execute", interrupt_after_registration)
        with pytest.raises(runs.RunRefused, match="db_unavailable"):
            start(fixture)
    with connect(fixture.owner) as owner:
        run_id = owner.execute("SELECT run_id FROM recon.workflow_run").fetchone()["run_id"]
        original_checks = []
        def revoked_after_lock(*args):
            original_checks.append(args)
            return len(original_checks) == 1
        assert runs.resume_run(run_id, fixture.deps, PRINCIPAL, revoked_after_lock, fixture.app,
                               operations_policy=OPERATIONS).code == "run_not_found"
        assert len(original_checks) == 2
        assert runs.resume_run(run_id, fixture.deps, PRINCIPAL, allow, fixture.app).code == "operations_halted"
        changed = replace(fixture.deps, rules={"items": []})
        assert runs.resume_run(run_id, changed, PRINCIPAL, allow, fixture.app,
                               operations_policy=OPERATIONS).code == "resume_context_mismatch"
        owner.execute("UPDATE recon.access_current SET access_scope='code_only'")
        assert runs.resume_run(run_id, fixture.deps, PRINCIPAL, allow, fixture.app,
                               operations_policy=OPERATIONS).code == "knowledge_unapproved"
        owner.execute("UPDATE recon.access_sync_state SET status='syncing'")
        assert runs.resume_run(run_id, fixture.deps, PRINCIPAL, allow, fixture.app,
                               operations_policy=OPERATIONS).code == "access_sync_unverified"
        assert owner.execute("SELECT count(*) AS n FROM recon.checkpoints").fetchone()["n"] == 0
    assert runs._execute is original


def test_resume_refuses_version_corruption_and_terminal_runs(workflow_database, monkeypatch):
    fixture = workflow_database
    terminal = start(fixture)
    assert runs.resume_run(terminal.run_id, fixture.deps, PRINCIPAL, allow, fixture.app,
                           operations_policy=OPERATIONS).new_run_required

    def interrupted(*args, **kwargs):
        raise runs.RunRefused("db_unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_finish", interrupted)
        with pytest.raises(runs.RunRefused, match="db_unavailable"):
            start(fixture)
    with connect(fixture.owner) as conn:
        row = conn.execute("SELECT * FROM recon.workflow_run WHERE lifecycle='running'").fetchone()
        with monkeypatch.context() as patch:
            patch.setattr(runs, "_VERSIONS", ("later-graph", row["state_schema_version"]))
            result = runs.resume_run(row["run_id"], fixture.deps, PRINCIPAL, allow, fixture.app,
                                     operations_policy=OPERATIONS)
            assert result.code == "resume_version_incompatible" and result.new_run_required
        conn.execute("""UPDATE recon.checkpoints SET checkpoint=jsonb_set(
                        checkpoint, '{channel_values,signal_ref}', to_jsonb('different-fixture'::text))
                        WHERE thread_id=%s""", (row["thread_id"],))
        view = runs.get_run_status(row["run_id"], PRINCIPAL, allow, fixture.app,
                                   deps=fixture.deps, operations_policy=OPERATIONS)
        assert view.lifecycle == "running" and view.reason == "checkpoint_invalid" and not view.steps
        result = runs.resume_run(row["run_id"], fixture.deps, PRINCIPAL, allow, fixture.app,
                                 operations_policy=OPERATIONS)
        assert result.code == "checkpoint_invalid" and result.new_run_required
        conn.execute("DELETE FROM recon.checkpoints WHERE thread_id=%s", (row["thread_id"],))
        assert runs.resume_run(row["run_id"], fixture.deps, PRINCIPAL, allow, fixture.app,
                               operations_policy=OPERATIONS).code == "checkpoint_invalid"


def test_review_decision_waits_for_round_commit(workflow_database):
    from queue import Queue
    from time import monotonic, sleep

    fixture = workflow_database
    status = start(fixture)
    run_id, proposal_id = status.run_id, status.proposal_ids[0]
    old = ledger.ReviewSubject(knowledge_digest="1" * 64, rules_digest="2" * 64,
                               prompt_digest="3" * 64, result_digest="4" * 64)
    new = old.model_copy(update={"result_digest": "5" * 64})
    backend = Queue()

    def record_old_subject():
        with connect(fixture.app) as conn, conn.transaction():
            conn.execute("SET LOCAL lock_timeout = '10s'")
            backend.put(conn.info.backend_pid)
            return ledger.record_decision(conn, run_id, proposal_id, first.round_ref,
                                          "approve", PRINCIPAL.actor_ref, old)

    with ThreadPoolExecutor(max_workers=1) as pool, connect(fixture.app) as opener:
        first = ledger.open_review_round(opener, run_id, proposal_id, old)
        assert first.decision_version == 1
        with opener.transaction():
            second = ledger.open_review_round(opener, run_id, proposal_id, new)
            assert second.decision_version == 2
            with connect(fixture.app) as contender:
                assert ledger.open_review_round(contender, run_id, proposal_id, old) is None
            result = pool.submit(record_old_subject)
            pid = backend.get(timeout=5)
            deadline = monotonic() + 5
            with connect(fixture.owner) as observer:
                while True:
                    waiting = observer.execute(
                        "SELECT EXISTS (SELECT FROM pg_locks WHERE pid=%s AND locktype='advisory' "
                        "AND NOT granted) AS waiting", (pid,),
                    ).fetchone()["waiting"]
                    if waiting:
                        break
                    assert not result.done() and monotonic() < deadline
                    sleep(0.02)
        assert result.result(timeout=10).code == "decision_round_stale"
        assert opener.execute("SELECT count(*) AS n FROM recon.review_decision").fetchone()["n"] == 0
        third = ledger.open_review_round(opener, run_id, proposal_id, old)
        assert third.decision_version == 3
        delayed = ledger.record_decision(opener, run_id, proposal_id, first.round_ref,
                                         "approve", PRINCIPAL.actor_ref, old)
        assert delayed.code == "decision_round_stale"
        recorded = ledger.record_decision(opener, run_id, proposal_id, third.round_ref,
                                          "approve", PRINCIPAL.actor_ref, old)
        assert (recorded.code, recorded.decision_version) == ("recorded", 3)
        fourth = ledger.open_review_round(opener, run_id, proposal_id, old)
        fifth = ledger.open_review_round(opener, run_id, proposal_id, old)
        assert (fourth.decision_version, fifth.decision_version) == (4, 5)
        for round_, code in ((third, "duplicate"), (fourth, "decision_round_stale")):
            outcome = ledger.record_decision(opener, run_id, proposal_id, round_.round_ref,
                                             "approve", PRINCIPAL.actor_ref, old)
            assert outcome.code == code
        rows = opener.execute("SELECT decision_version FROM recon.review_decision").fetchall()
        assert rows == [{"decision_version": 3}]
        event = opener.execute(
            "SELECT reason FROM recon.workflow_audit WHERE run_id=%s ORDER BY audit_id DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        assert event["reason"] == "decision_round_stale"


def test_terminal_status_policy_refusals_leave_database_unchanged(workflow_database, monkeypatch):
    from recon.snapshot import CollectionFailed

    fixture = workflow_database
    status = start(fixture)
    with connect(fixture.owner) as owner:
        def records():
            return [owner.execute(query).fetchall() for query in (
                "SELECT * FROM recon.workflow_run ORDER BY run_id",
                "SELECT * FROM recon.workflow_audit ORDER BY audit_id",
                "SELECT * FROM recon.workflow_step_digest ORDER BY run_id,node",
                "SELECT * FROM recon.checkpoints ORDER BY thread_id,checkpoint_id",
                "SELECT * FROM recon.checkpoint_blobs ORDER BY thread_id,channel,version",
                "SELECT * FROM recon.checkpoint_writes ORDER BY thread_id,checkpoint_id,task_id,idx",
            )]

        ledger.purge_checkpoints(owner, status.run_id, "fixture-approver")
        before = records()

        def query(check=allow, *, operations=OPERATIONS):
            return runs.get_run_status(status.run_id, PRINCIPAL, check, fixture.app,
                                       deps=fixture.deps, operations_policy=operations)

        assert query() == status
        with pytest.raises(runs.RunRefused, match="^run_not_found$"):
            query(lambda *_: False)
        with pytest.raises(runs.RunRefused, match="^operations_halted$"):
            query(operations=SimpleNamespace(halted=lambda: True))
        with monkeypatch.context() as patch:
            def unavailable(*_):
                raise CollectionFailed("access_denied")
            patch.setattr(runs, "require_collection", unavailable)
            with pytest.raises(runs.RunRefused, match="^access_denied$"):
                query()
        owner.execute("UPDATE recon.access_sync_state SET status='syncing'")
        with pytest.raises(runs.RunRefused, match="^access_sync_unverified$"):
            query()
        assert records() == before


def test_postgres_entry_points_suppress_inherited_tracing(workflow_database, monkeypatch):
    """Exercise real checkpoint writes and reads under an inherited tracer."""
    import socket

    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.runnables.config import var_child_runnable_config
    from langchain_core.tracers.context import tracing_v2_callback_var
    from langsmith import Client, tracing_context

    from recon.workflow import nodes

    fixture = workflow_database
    forbidden = []
    restored = []
    interrupted_runs = []
    interrupt_after_collect = False
    original_record = runs._record_digest
    original_get_tuple = checkpoint.SafePostgresSaver.get_tuple
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_create_connection = socket.create_connection
    original_getaddrinfo = socket.getaddrinfo
    db_params = fixture.app.connection_parameters()
    db_port = db_params["port"]

    def reject(kind):
        def called(*args, **kwargs):
            forbidden.append(kind)
            raise AssertionError(kind)
        return called

    class CallbackSpy(BaseCallbackHandler):
        on_chain_start = reject("callback")
        on_chain_end = reject("callback")
        on_chain_error = reject("callback")

    def is_database_address(address):
        return (isinstance(address, tuple) and len(address) >= 2
                and address[0] in {"127.0.0.1", "::1", "localhost"}
                and address[1] == db_port)

    def guarded_connect(sock, address):
        if not is_database_address(address):
            return reject("socket")(sock, address)
        return original_connect(sock, address)

    def guarded_connect_ex(sock, address):
        if not is_database_address(address):
            return reject("socket")(sock, address)
        return original_connect_ex(sock, address)

    def guarded_create_connection(address, *args, **kwargs):
        if not is_database_address(address):
            return reject("socket")(address)
        return original_create_connection(address, *args, **kwargs)

    def guarded_getaddrinfo(host, port, *args, **kwargs):
        if not is_database_address((host, port)):
            return reject("dns")(host, port)
        return original_getaddrinfo(host, port, *args, **kwargs)

    def record_and_interrupt(conn, row, epoch, name, digest):
        original_record(conn, row, epoch, name, digest)
        if interrupt_after_collect and name == "collect":
            interrupted_runs.append(row["run_id"])
            raise db.DbConnectionError("db_unavailable")

    def observe_restore(saver, config):
        saved = original_get_tuple(saver, config)
        if saved is not None:
            restored.append(saved.config["configurable"]["thread_id"])
        return saved

    monkeypatch.setattr(runs, "_record_digest", record_and_interrupt)
    monkeypatch.setattr(checkpoint.SafePostgresSaver, "get_tuple", observe_restore)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr(Client, "__init__", reject("client"))
    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)

    callback = CallbackSpy()
    tracer_token = tracing_v2_callback_var.set(callback)
    callback_token = var_child_runnable_config.set({"callbacks": [callback]})
    try:
        with tracing_context(enabled=True, parent=False):
            finished = start(fixture)
            assert (finished.lifecycle, finished.reason) == ("completed", "proposals_ready")

            interrupt_after_collect = True
            with pytest.raises(runs.RunRefused, match="^db_unavailable$"):
                start(fixture)
            assert len(interrupted_runs) == 1
            run_id = interrupted_runs[0]
            interrupt_after_collect = False

            before = len(restored)
            status = runs.get_run_status(run_id, PRINCIPAL, allow, fixture.app,
                                         deps=fixture.deps, operations_policy=OPERATIONS)
            assert (status.lifecycle, status.steps) == ("running", ())
            assert len(restored) > before

            before = len(restored)
            outcome = runs.resume_run(run_id, fixture.deps, PRINCIPAL, allow, fixture.app,
                                      operations_policy=OPERATIONS)
            assert (outcome.code, outcome.status.reason) == ("resumed", "proposals_ready")
            assert len(restored) > before

            def fail_node(state):
                raise ValueError("synthetic node failure")

            monkeypatch.setattr(nodes, "classify_signal", fail_node)
            failed = start(fixture)
            assert (failed.lifecycle, failed.reason) == ("failed", "node_failed")
    finally:
        var_child_runnable_config.reset(callback_token)
        tracing_v2_callback_var.reset(tracer_token)
    assert forbidden == []


@pytest.mark.parametrize("field", ["body", "effective_from", "observed_at"])
def test_r6_unsynced_edition_prevents_start_and_resume(workflow_database, monkeypatch, field):
    from dataclasses import replace
    from datetime import timedelta

    from recon.knowledge import KnowledgeBase

    fixture = workflow_database
    assert start(fixture).reason == "proposals_ready"
    with monkeypatch.context() as patch:
        def stop(*args, **kwargs):
            raise runs.RunRefused("db_unavailable")
        patch.setattr(runs, "_execute", stop)
        with pytest.raises(runs.RunRefused, match="db_unavailable"):
            start(fixture)
    template, source = fixture.deps.kb.docs
    change = source.body + " Synthetic revision." if field == "body" else (
        getattr(source, field) - timedelta(days=1)
    )
    amended = source.model_copy(update={field: change})
    write_edition_file(amended)
    current = replace(fixture.deps, kb=KnowledgeBase((template, amended)))
    approved = yaml.safe_load(fixture.approval.read_text(encoding="utf-8"))
    for edition in approved["editions"]:
        if edition["doc_id"] == amended.id:
            edition.update(content_hash=kms_db.content_hash(amended),
                           edition_hash=kms_db.edition_hash(amended))
    fixture.approval.write_text(yaml.safe_dump(approved), encoding="utf-8", newline="\n")

    def side_effect(*args):
        pytest.fail("unsynchronized edition reached registration, lock, or graph")

    monkeypatch.setattr(runs, "_try_lock", side_effect)
    monkeypatch.setattr(runs, "_register", side_effect)
    monkeypatch.setattr(runs, "_build_graph", side_effect)
    with connect(fixture.owner) as owner:
        row = owner.execute("SELECT run_id FROM recon.workflow_run WHERE lifecycle='running'").fetchone()
        def counts():
            return [owner.execute(f"SELECT count(*) AS n FROM recon.{table}").fetchone()["n"]
                    for table in ("workflow_run", "checkpoints", "checkpoint_blobs",
                                  "checkpoint_writes", "workflow_audit")]

        before = counts()
        with pytest.raises(runs.RunRefused, match="^knowledge_unapproved$"):
            runs.start_run(REQUEST_FIELDS, current, PRINCIPAL, allow, fixture.app,
                           operations_policy=OPERATIONS)
        assert counts() == before
        if field == "body":
            result = runs.resume_run(row["run_id"], current, PRINCIPAL, allow, fixture.app,
                                     operations_policy=OPERATIONS)
            assert result.code == "knowledge_unapproved"
            assert counts()[:-1] == before[:-1]


@pytest.mark.parametrize("reason", ["resume_version_incompatible", "resume_context_mismatch"])
def test_r6_abandon_refused_run_and_preserve_records(workflow_database, monkeypatch, reason):
    from dataclasses import replace

    fixture = workflow_database
    def stop(*args, **kwargs):
        raise runs.RunRefused("db_unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_finish", stop)
        with pytest.raises(runs.RunRefused, match="db_unavailable"):
            start(fixture)

    with connect(fixture.owner) as owner:
        row = owner.execute("SELECT * FROM recon.workflow_run WHERE lifecycle='running'").fetchone()
        run_id = row["run_id"]
        approver = "fixture-approver"
        refusal_id = 1

        with pytest.raises(ValueError, match="run_not_abandonable"):
            ledger.abandon_run(owner, run_id, refusal_id, approver, reason)

        halted = SimpleNamespace(halted=lambda: True)
        assert runs.resume_run(run_id, fixture.deps, PRINCIPAL, allow, fixture.app,
                               operations_policy=halted).code == "operations_halted"
        with pytest.raises(ValueError, match="run_not_abandonable"):
            ledger.abandon_run(owner, run_id, refusal_id, approver, reason)

        current = fixture.deps
        if reason == "resume_version_incompatible":
            monkeypatch.setattr(runs, "_VERSIONS", ("workflow.new", row["state_schema_version"]))
        else:
            current = replace(current, rules={"items": []})
        assert runs.resume_run(run_id, current, PRINCIPAL, allow, fixture.app,
                               operations_policy=OPERATIONS).code == reason
        with pytest.raises(ValueError, match="run_not_abandonable"):
            ledger.abandon_run(owner, run_id, refusal_id, approver, "checkpoint_invalid")

        refusal_id = owner.execute(
            "SELECT audit_id FROM recon.workflow_audit WHERE run_id=%s AND event='resume_refused' ORDER BY audit_id DESC LIMIT 1",
            (run_id,),
        ).fetchone()["audit_id"]
        query = "SELECT * FROM recon.workflow_audit WHERE run_id=%s ORDER BY audit_id"
        previous_audit = owner.execute(query, (run_id,)).fetchall()
        previous = runs._record(owner, run_id)
        digests = owner.execute("SELECT * FROM recon.workflow_step_digest WHERE run_id=%s ORDER BY node",
                                (run_id,)).fetchall()
        assert len(digests) == len(checkpoint.NODES)
        with connect(fixture.app) as competitor:
            assert runs._try_lock(competitor, row)
            with pytest.raises(ValueError, match="run_busy"):
                ledger.abandon_run(owner, run_id, refusal_id, approver, reason)
        ledger.abandon_run(owner, run_id, refusal_id, approver, reason)
        saved = runs._record(owner, run_id)
        assert (saved["execution_epoch"], saved["lifecycle"], saved["reason"]) == (
            previous["execution_epoch"] + 1, "failed", reason)
        assert saved["finished_at"] is not None
        ledger.purge_checkpoints(owner, run_id, approver)
        assert owner.execute("SELECT * FROM recon.workflow_step_digest WHERE run_id=%s ORDER BY node",
                             (run_id,)).fetchall() == digests
        audit = owner.execute(query, (run_id,)).fetchall()
        assert audit[:-2] == previous_audit
        assert (audit[-2]["event"], audit[-2]["reason"], audit[-2]["actor_ref"]) == (
            "run_abandoned", reason, approver)
        assert audit[-1]["event"] == "checkpoints_purged"

        def status(check=allow, operations=OPERATIONS):
            return runs.get_run_status(run_id, PRINCIPAL, check, fixture.app,
                                       deps=current, operations_policy=operations)
        assert (status().lifecycle, status().reason) == ("failed", reason)
        with pytest.raises(runs.RunRefused, match="run_not_found"):
            status(check=lambda *_: False)
        with pytest.raises(runs.RunRefused, match="operations_halted"):
            status(operations=halted)
        owner.execute("UPDATE recon.access_sync_state SET status='syncing'")
        with pytest.raises(runs.RunRefused, match="access_sync_unverified"):
            status()


@pytest.mark.parametrize("channel,payload", [
    ("__interrupt__", {"round_ref": "round-" + "a" * 32, "extra": "업무원문"}),
    ("__resume__", {"round_ref": "round-" + "a" * 32, "decision": "hold"}),
    ("__resume__", ["approve"]),
    ("__resume__", [{"round_ref": "round-" + "a" * 32, "decision": "approve"}]),
])
def test_r6_postgres_restore_refuses_forged_review_payload(workflow_database, channel, payload):
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    fixture = workflow_database
    status = start(fixture)
    with connect(fixture.owner) as conn:
        row = runs._record(conn, status.run_id)
        saver = checkpoint.open_checkpointer(conn)
        config = checkpoint.thread_config(row["thread_id"])
        saved = saver.get_tuple(config)
        if channel == "__interrupt__":
            _, blob = JsonPlusSerializer().dumps_typed([{"id": "a" * 32, "value": payload}])
            kind = "recon-interrupts"
        else:
            kind, blob = JsonPlusSerializer().dumps_typed(payload)
        conn.execute(
            """INSERT INTO recon.checkpoint_writes
               (thread_id,checkpoint_ns,checkpoint_id,task_id,task_path,idx,channel,type,blob)
               VALUES (%s,'',%s,'00000000-0000-0000-0000-000000000000','',0,%s,%s,%s)""",
            (row["thread_id"], saved.checkpoint["id"], channel, kind, blob),
        )
        with pytest.raises(checkpoint.CheckpointInvalid, match="checkpoint_invalid"):
            saver.get_tuple(config)


def test_r6_postgres_restore_refuses_forged_checkpoint_review_channel(workflow_database):
    from psycopg.types.json import Jsonb

    fixture = workflow_database
    status = start(fixture)
    with connect(fixture.owner) as conn:
        row = runs._record(conn, status.run_id)
        saver = checkpoint.open_checkpointer(conn)
        config = checkpoint.thread_config(row["thread_id"])
        saved = saver.get_tuple(config)
        conn.execute(
            """UPDATE recon.checkpoints SET checkpoint=jsonb_set(
                   checkpoint, '{channel_values,__resume__}', %s)
               WHERE thread_id=%s AND checkpoint_id=%s""",
            (Jsonb({"round_ref": "round-" + "a" * 32, "decision": "reject", "extra": "가나다"}),
             row["thread_id"], saved.checkpoint["id"]),
        )
        with pytest.raises(checkpoint.CheckpointInvalid, match="checkpoint_invalid"):
            saver.get_tuple(config)


def test_r7_terminal_recorded_knowledge_survives_purge_and_revocation(workflow_database, monkeypatch):
    from dataclasses import replace
    from recon.knowledge import KnowledgeBase

    fixture = workflow_database
    template, source = fixture.deps.kb.docs
    assert template.access_scope == source.access_scope == "llm_allowed"
    result, purged_result = start(fixture), start(fixture)
    assert result.lifecycle == purged_result.lifecycle == "completed"
    remaining = replace(fixture.deps, kb=KnowledgeBase((template,)))
    control = runs.start_run(REQUEST_FIELDS, remaining, PRINCIPAL, allow, fixture.app,
                             operations_policy=OPERATIONS)
    assert control.lifecycle == "completed"

    def query(run, deps):
        return runs.get_run_status(run.run_id, PRINCIPAL, allow, fixture.app,
                                   deps=deps, operations_policy=OPERATIONS)

    with connect(fixture.owner) as owner:
        def recorded(run):
            return owner.execute("SELECT doc_id,version,access_scope FROM recon.workflow_run_knowledge "
                                 "WHERE run_id=%s ORDER BY doc_id", (run.run_id,)).fetchall()

        assert len(recorded(result)) == len(recorded(purged_result)) == 2
        assert recorded(control) == [{"doc_id": template.id, "version": template.version,
                                      "access_scope": "llm_allowed"}]
        assert query(result, fixture.deps) == result
        assert query(purged_result, fixture.deps) == purged_result
        ledger.purge_checkpoints(owner, purged_result.run_id, "fixture-approver")
        assert query(purged_result, fixture.deps) == purged_result
        with monkeypatch.context() as patch:
            patch.setattr(runs, "_VERSIONS", ("graph.changed", "schema.changed"))
            patch.setattr(runs, "PROMPT_VERSION", "prompt.changed")
            changed = replace(fixture.deps, rules_version="rules.changed")
            assert query(result, changed) == result

        # A narrowed recorded edition must be rejected even while it is still in the input.
        owner.execute("UPDATE recon.access_current SET access_scope='code_only' WHERE doc_id=%s AND version=%s",
                      (source.id, source.version))
        with pytest.raises(runs.RunRefused, match="^knowledge_unapproved$"):
            query(result, fixture.deps)
        owner.execute("UPDATE recon.access_current SET access_scope='llm_allowed' WHERE doc_id=%s AND version=%s",
                      (source.id, source.version))

        approvals = yaml.safe_load(fixture.approval.read_text(encoding="utf-8"))
        approvals["editions"] = [item for item in approvals["editions"]
                                 if (item["doc_id"], item["version"]) != (source.id, source.version)]
        fixture.approval.write_text(yaml.safe_dump(approvals), encoding="utf-8", newline="\n")
        approved, approval_hash = kms_db._read_approval_list(fixture.approval)
        snapshot = ({(template.id, template.version):
                     (template, "fixture.md", kms_db.file_hash(template.path.read_bytes()))},
                    {}, set(), None, None, None, None, None, approved, approval_hash)
        engine = db.create_engine(fixture.owner)
        try:
            with engine.begin() as connection:
                kms_db._phase_a(connection, snapshot)
        finally:
            engine.dispose()
        # Phase B refreshes the approval-list hash for the retained edition.
        owner.execute("UPDATE recon.knowledge_doc SET approval_source_hash=%s WHERE doc_id=%s AND version=%s",
                      (approval_hash, template.id, template.version))
        withdrawn = owner.execute("SELECT approval_status FROM recon.knowledge_doc WHERE doc_id=%s AND version=%s",
                                  (source.id, source.version)).fetchone()
        assert withdrawn["approval_status"] == "withdrawn"
        assert owner.execute("SELECT 1 FROM recon.access_current WHERE doc_id=%s AND version=%s",
                             (source.id, source.version)).fetchone() is None
        assert owner.execute("SELECT status FROM recon.access_sync_state WHERE id=1").fetchone()["status"] == "verified"
        # Current B-only policy passes; only the older run's recorded A blocks access.
        runs._policy_scope(owner, runs._request(runs._record(owner, result.run_id)), remaining, OPERATIONS,
                           approval=runs._current_approval_list())
        assert query(control, remaining) == control
        tables = ("workflow_run", "workflow_audit", "workflow_step_digest", "workflow_run_knowledge",
                  "checkpoints", "checkpoint_blobs", "checkpoint_writes")
        def counts():
            return [owner.execute(f"SELECT count(*) AS n FROM recon.{table}").fetchone()["n"]
                    for table in tables]
        before = counts()
        for run in (result, purged_result):
            with pytest.raises(runs.RunRefused, match="^knowledge_unapproved$"):
                query(run, remaining)
        assert counts() == before
        ledger.purge_checkpoints(owner, result.run_id, "fixture-approver")
        before = counts()
        with pytest.raises(runs.RunRefused, match="^knowledge_unapproved$"):
            query(result, remaining)
        assert counts() == before
    with connect(fixture.app) as app:
        for sql in ("UPDATE recon.workflow_run_knowledge SET access_scope=access_scope",
                    "DELETE FROM recon.workflow_run_knowledge"):
            with pytest.raises(Exception) as error:
                app.execute(sql)
            assert error.value.sqlstate == "42501"


def test_r7_abandon_binds_specific_refusal_and_epoch(workflow_database, monkeypatch):
    from dataclasses import replace

    fixture = workflow_database
    original_record = runs._record_digest
    def interrupt_after_collect(conn, row, epoch, name, value):
        original_record(conn, row, epoch, name, value)
        if name == "collect":
            raise db.DbConnectionError("db_unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_record_digest", interrupt_after_collect)
        with pytest.raises(runs.RunRefused, match="db_unavailable"):
            start(fixture)
    other = start(fixture)
    with connect(fixture.owner) as owner:
        row = owner.execute("SELECT * FROM recon.workflow_run WHERE lifecycle='running'").fetchone()
        run_id, approver = row["run_id"], "fixture-approver"
        changed = replace(fixture.deps, rules={"items": []})
        def refusal():
            assert runs.resume_run(run_id, changed, PRINCIPAL, allow, fixture.app,
                                   operations_policy=OPERATIONS).code == "resume_context_mismatch"
            return owner.execute("SELECT audit_id,execution_epoch FROM recon.workflow_audit "
                                 "WHERE run_id=%s AND event='resume_refused' ORDER BY audit_id DESC LIMIT 1",
                                 (run_id,)).fetchone()
        old = refusal()
        assert old["execution_epoch"] == row["execution_epoch"]
        non_refusal = owner.execute("SELECT audit_id FROM recon.workflow_audit WHERE run_id=%s AND event='run_started'",
                                    (run_id,)).fetchone()["audit_id"]
        ledger.append_audit(owner, other.run_id, ledger.AuditEvent.RESUME_REFUSED, PRINCIPAL.actor_ref,
                            "resume_context_mismatch")
        other_id = owner.execute("SELECT audit_id FROM recon.workflow_audit WHERE run_id=%s AND event='resume_refused'",
                                 (other.run_id,)).fetchone()["audit_id"]
        for invalid_id in (non_refusal, other_id):
            with pytest.raises(ValueError, match="^run_not_abandonable$"):
                ledger.abandon_run(owner, run_id, invalid_id, approver, "resume_context_mismatch")
        with pytest.raises(ValueError, match="^run_not_abandonable$"):
            ledger.abandon_run(owner, run_id, old["audit_id"], approver, "checkpoint_invalid")
        with monkeypatch.context() as patch:
            patch.setattr(runs, "_record_digest", interrupt_after_collect)
            assert runs.resume_run(run_id, fixture.deps, PRINCIPAL, allow, fixture.app,
                                   operations_policy=OPERATIONS).code == "db_unavailable"
        after = runs._record(owner, run_id)
        assert after["execution_epoch"] == old["execution_epoch"] + 1
        with pytest.raises(ValueError, match="^run_not_abandonable$"):
            ledger.abandon_run(owner, run_id, old["audit_id"], approver, "resume_context_mismatch")
        assert runs._record(owner, run_id)["lifecycle"] == "running"
        fresh = refusal()
        second = refusal()
        assert fresh["execution_epoch"] == second["execution_epoch"] == after["execution_epoch"]
        assert fresh["audit_id"] != second["audit_id"]
        ledger.abandon_run(owner, run_id, fresh["audit_id"], approver, "resume_context_mismatch")
        assert runs._record(owner, run_id)["lifecycle"] == "failed"
        abandoned = owner.execute("SELECT refusal_audit_id FROM recon.workflow_audit "
                                  "WHERE run_id=%s AND event='run_abandoned'", (run_id,)).fetchone()
        assert abandoned["refusal_audit_id"] == fresh["audit_id"]



def test_r7b_status_uses_one_snapshot_across_knowledge_revocation(workflow_database, monkeypatch):
    fixture = workflow_database
    result = start(fixture)
    original = runs._recorded_knowledge_permitted
    source = fixture.deps.kb.docs[1]
    def revoke_after_check(conn, run_id, approval):
        original(conn, run_id, approval)
        with connect(fixture.owner) as owner:
            with owner.transaction():
                owner.execute("UPDATE recon.knowledge_doc SET approval_status='withdrawn' "
                              "WHERE doc_id=%s AND version=%s", (source.id, source.version))
                owner.execute("DELETE FROM recon.access_current WHERE doc_id=%s AND version=%s",
                              (source.id, source.version))
    with monkeypatch.context() as patch:
        patch.setattr(runs, "_recorded_knowledge_permitted", revoke_after_check)
        assert runs.get_run_status(result.run_id, PRINCIPAL, allow, fixture.app,
                                   deps=fixture.deps, operations_policy=OPERATIONS) == result
    with pytest.raises(runs.RunRefused, match="^knowledge_unapproved$"):
        runs.get_run_status(result.run_id, PRINCIPAL, allow, fixture.app,
                            deps=fixture.deps, operations_policy=OPERATIONS)


@pytest.mark.parametrize("reason", sorted(runs.ABANDONABLE_REASONS))
def test_r7b_abandonable_refusal_audited_with_session_lock(workflow_database, monkeypatch, reason):
    from dataclasses import replace

    fixture = workflow_database
    with monkeypatch.context() as patch:
        patch.setattr(runs, "_execute", lambda *a, **kw: (_ for _ in ()).throw(runs.RunRefused("db_unavailable")))
        with pytest.raises(runs.RunRefused, match="db_unavailable"):
            start(fixture)
    with connect(fixture.owner) as owner:
        run_id = owner.execute("SELECT run_id FROM recon.workflow_run WHERE lifecycle='running'").fetchone()["run_id"]
    captured = []
    original_audit = runs._audit
    def audit_with_lock_check(conn, row, event, principal, audit_reason=None):
        if event == ledger.AuditEvent.RESUME_REFUSED:
            locked = conn.execute("SELECT " + runs._FENCE_LOCK + " AS locked", runs._fence_key(run_id)).fetchone()["locked"]
            captured.append((audit_reason, locked))
        return original_audit(conn, row, event, principal, audit_reason)
    monkeypatch.setattr(runs, "_audit", audit_with_lock_check)
    deps = fixture.deps
    if reason == "resume_version_incompatible":
        monkeypatch.setattr(runs, "_VERSIONS", ("graph.changed", runs.STATE_SCHEMA_VERSION))
    elif reason == "resume_context_mismatch":
        deps = replace(deps, rules={"items": []})
    else:
        assert reason == "checkpoint_invalid"
        monkeypatch.setattr(runs, "load_state", lambda *_: (_ for _ in ()).throw(checkpoint.CheckpointInvalid()))
    outcome = runs.resume_run(run_id, deps, PRINCIPAL, allow, fixture.app, operations_policy=OPERATIONS)
    assert outcome.code == reason
    assert captured == [(reason, True)]
    # Refusals before lock acquisition are authorization, KMS and contention outcomes only.
    pre_lock_reasons = {"permission_denied", "access_sync_unverified", "knowledge_unapproved", "run_busy"}
    assert pre_lock_reasons.isdisjoint(runs.ABANDONABLE_REASONS)
    assert runs.resume_run(run_id, deps, PRINCIPAL, lambda *_: False, fixture.app,
                           operations_policy=OPERATIONS).code == "run_not_found"
    assert captured[-1] == ("permission_denied", False)


def test_r7b_abandon_audit_reference_constraints(workflow_database):
    fixture = workflow_database
    result = start(fixture)
    with connect(fixture.owner) as owner:
        original = owner.execute("SELECT audit_id FROM recon.workflow_audit WHERE run_id=%s LIMIT 1",
                                 (result.run_id,)).fetchone()["audit_id"]
        sql = """INSERT INTO recon.workflow_audit
                 (run_id,execution_epoch,event,actor_ref,graph_version,state_schema_version,refusal_audit_id)
                 SELECT run_id,execution_epoch,%s,requested_by,graph_version,state_schema_version,%s
                 FROM recon.workflow_run WHERE run_id=%s"""
        for event, refusal_id, state in (("run_abandoned", None, "23514"),
                                          ("resume_refused", original, "23514"),
                                          ("run_abandoned", 9223372036854775807, "23503")):
            with pytest.raises(Exception) as error:
                owner.execute(sql, (event, refusal_id, result.run_id))
            assert error.value.sqlstate == state


@pytest.mark.parametrize("change", ["removed", "narrowed", "hash_only"])
def test_r8_terminal_recorded_edition_checks_current_approval_before_and_after_purge(
    workflow_database, change,
):
    from dataclasses import replace
    from recon.knowledge import KnowledgeBase

    fixture = workflow_database
    source = fixture.deps.kb.docs[1]
    assert source.access_scope == "llm_allowed"
    single = replace(fixture.deps, kb=KnowledgeBase((source,)))
    def start_single():
        return runs.start_run(REQUEST_FIELDS, single, PRINCIPAL, allow, fixture.app,
                              operations_policy=OPERATIONS)
    result, purged = start_single(), start_single()
    assert result.lifecycle == purged.lifecycle == "completed"
    def query(status, deps):
        return runs.get_run_status(status.run_id, PRINCIPAL, allow, fixture.app,
                                   deps=deps, operations_policy=OPERATIONS)
    with connect(fixture.owner) as owner:
        for status in (result, purged):
            recorded = owner.execute("SELECT doc_id, version FROM recon.workflow_run_knowledge WHERE run_id=%s",
                                     (status.run_id,)).fetchall()
            assert recorded == [{"doc_id": source.id, "version": source.version}]
            assert query(status, single) == status
        ledger.purge_checkpoints(owner, purged.run_id, "fixture-approver")
        assert query(purged, single) == purged
        original = fixture.approval.read_text(encoding="utf-8")
        approvals = yaml.safe_load(original)
        current = replace(single, kb=KnowledgeBase(()))
        assert not current.kb.docs
        if change == "removed":
            approvals["editions"] = [entry for entry in approvals["editions"]
                                     if (entry["doc_id"], entry["version"]) != (source.id, source.version)]
        elif change == "narrowed":
            for entry in approvals["editions"]:
                if (entry["doc_id"], entry["version"]) == (source.id, source.version):
                    entry["access_scope"] = "code_only"
        amended = original + "\n" if change == "hash_only" else yaml.safe_dump(approvals)
        fixture.approval.write_text(amended, encoding="utf-8", newline="\n")
        assert owner.execute("SELECT approval_status FROM recon.knowledge_doc WHERE doc_id=%s AND version=%s",
                             (source.id, source.version)).fetchone()["approval_status"] == "approved"
        scope = runs._policy_scope(owner, runs._request(runs._record(owner, result.run_id)), current,
                                   OPERATIONS, approval=runs._current_approval_list())
        assert not scope.kb.docs
        for status in (result, purged):
            with pytest.raises(runs.RunRefused, match="^knowledge_unapproved$"):
                query(status, current)
        ledger.purge_checkpoints(owner, result.run_id, "fixture-approver")
        with pytest.raises(runs.RunRefused, match="^knowledge_unapproved$"):
            query(result, current)


def persisted(fixture, run_id):
    with connect(fixture.owner) as conn:
        row = runs._record(conn, run_id)
        digests = conn.execute(
            "SELECT node, digest FROM recon.workflow_step_digest WHERE run_id=%s ORDER BY node",
            (run_id,),
        ).fetchall()
        audit = conn.execute(
            "SELECT event, actor_ref, reason, graph_version, state_schema_version, execution_epoch "
            "FROM recon.workflow_audit WHERE run_id=%s ORDER BY audit_id",
            (run_id,),
        ).fetchall()
    # Saver and execution views are scoped to the application role.
    with connect(fixture.app) as conn:
        saver = checkpoint.open_checkpointer(conn)
        state = checkpoint.load_state(saver, row["thread_id"]).model_dump(exclude={"run_id"})
        checkpoint_text = repr(list(saver.list(checkpoint.thread_config(row["thread_id"]))))
        for field in ("correlation_ref", "provider_requests", "cache_hits", "truncated"):
            assert field not in checkpoint_text
    differing = {"run_id", "thread_id", "created_at", "updated_at", "finished_at"}
    return {key: value for key, value in row.items() if key not in differing}, digests, audit, state


def test_observation_preserves_persisted_execution_and_sends_after_disconnect(workflow_database, monkeypatch):
    from eval.equivalence_trace import Receiver
    from recon.tracing import LangSmithTracer
    from recon.workflow.observe import WORKFLOW_PROFILE

    fixture = workflow_database
    sessions = []
    open_execution = runs._connect

    def capture_session(settings):
        conn, saver = open_execution(settings)
        sessions.append((conn, conn.info.backend_pid))
        return conn, saver

    class CheckedReceiver(Receiver):
        disconnect_checks = 0

        def create_run(self, **payload):
            session, pid = sessions[-1]
            assert session.closed
            with connect(fixture.owner) as conn:
                assert conn.execute(
                    "SELECT count(*) AS n FROM pg_locks WHERE pid=%s AND locktype='advisory'",
                    (pid,),
                ).fetchone()["n"] == 0
            self.disconnect_checks += 1
            super().create_run(**payload)

    def tracer(receiver):
        return LangSmithTracer(lambda: receiver, profile=WORKFLOW_PROFILE)

    monkeypatch.setattr(runs, "_connect", capture_session)
    baseline = start(fixture)
    expected = persisted(fixture, baseline.run_id)
    for fault in (None, "transport", "span", "annotate", "count_cache"):
        receiver = CheckedReceiver(broken=fault == "transport")
        observed_tracer = tracer(receiver)
        failed = []

        def raise_fault():
            failed.append(fault)
            raise RuntimeError("synthetic instrumentation error")

        if fault == "span":
            from contextlib import contextmanager
            original_span = observed_tracer.span

            @contextmanager
            def span(step):
                if step == "draft":
                    raise_fault()
                with original_span(step):
                    yield

            observed_tracer.span = span
        elif fault == "annotate":
            original_annotate = observed_tracer.annotate

            def annotate(**fields):
                if "status" in fields:
                    raise_fault()
                original_annotate(**fields)

            observed_tracer.annotate = annotate
        elif fault == "count_cache":
            observed_tracer.count_cache = lambda hit: raise_fault()

        actual = runs.start_run(REQUEST_FIELDS, fixture.deps, PRINCIPAL, allow, fixture.app,
                                operations_policy=OPERATIONS, tracer=observed_tracer)
        assert actual.model_dump(exclude={"run_id", "created_at", "updated_at"}) == baseline.model_dump(
            exclude={"run_id", "created_at", "updated_at"})
        assert persisted(fixture, actual.run_id) == expected
        assert receiver.closed
        if fault in {"span", "annotate", "count_cache"}:
            assert failed == [fault]
            assert receiver.disconnect_checks == receiver.send_attempts == 0
        else:
            assert receiver.disconnect_checks == (1 if fault == "transport" else 1 + len(actual.steps))
        count = receiver.send_attempts
        assert runs.get_run_status(actual.run_id, PRINCIPAL, allow, fixture.app,
                                   deps=fixture.deps, operations_policy=OPERATIONS) == actual
        # Polling get_run_status is outside the observation boundary.
        assert receiver.send_attempts == count


def test_resume_observation_separates_rehydration_and_requires_authorization(workflow_database, monkeypatch):
    from eval.equivalence_trace import Receiver
    from recon.tracing import LangSmithTracer
    from recon.workflow.observe import WORKFLOW_PROFILE, correlation_ref

    fixture = workflow_database

    def tracer(receiver):
        return LangSmithTracer(lambda: receiver, profile=WORKFLOW_PROFILE)

    def halt_after_record(conn, row, epoch, name, digest):
        record(conn, row, epoch, name, digest)
        if name == "judge_rules":
            aborted.append(row["run_id"])
            raise db.DbConnectionError("db_unavailable")

    record = runs._record_digest
    aborted = []

    def interrupt(observer=None):
        with monkeypatch.context() as patch, pytest.raises(runs.RunRefused, match="db_unavailable"):
            patch.setattr(runs, "_record_digest", halt_after_record)
            runs.start_run(REQUEST_FIELDS, fixture.deps, PRINCIPAL, allow, fixture.app,
                           operations_policy=OPERATIONS, tracer=observer)
        return aborted.pop()

    def refuse_attempts(run_id, *, observe=False):
        for requested, actor, access in (
            (run_id, PRINCIPAL, lambda *_: False),
            (run_id, runs.RunPrincipal(actor_ref="synthetic-other"), allow),
            ("run-" + "a" * 32, PRINCIPAL, allow),
        ):
            refused = Receiver()
            outcome = runs.resume_run(requested, fixture.deps, actor, access, fixture.app,
                                      operations_policy=OPERATIONS,
                                      tracer=tracer(refused) if observe else None)
            assert outcome.code == "run_not_found"
            if observe:
                root, = refused.runs
                assert root["outputs"]["reason"] == "run_not_found"
                assert root["outputs"]["correlation_ref"] is None

    baseline = interrupt()
    refuse_attempts(baseline)
    baseline_outcome = runs.resume_run(baseline, fixture.deps, PRINCIPAL, allow, fixture.app,
                                       operations_policy=OPERATIONS)
    assert baseline_outcome.code == "resumed"
    expected = persisted(fixture, baseline)

    first = Receiver()
    run_id = interrupt(tracer(first))
    refuse_attempts(run_id, observe=True)
    second = Receiver()
    outcome = runs.resume_run(run_id, fixture.deps, PRINCIPAL, allow, fixture.app,
                              operations_policy=OPERATIONS, tracer=tracer(second))
    assert outcome.code == "resumed" and outcome.status.reason == "proposals_ready"
    assert persisted(fixture, run_id) == expected
    root, reconstructed, judge, verify = second.runs
    assert [item["name"] for item in (reconstructed, judge, verify)] == [
        "rehydrate", "judge_rules", "verify_reflection"]
    assert root["id"] != first.runs[0]["id"]
    assert root["outputs"]["correlation_ref"] == first.runs[0]["outputs"]["correlation_ref"] == correlation_ref(run_id)
    assert root["outputs"]["execution_epoch"] == first.runs[0]["outputs"]["execution_epoch"] + 1
    assert root["outputs"]["nodes_executed"] == 2
    assert root["outputs"]["cache_hits"] == root["outputs"]["completion_attempts"] == 0
    assert reconstructed["outputs"]["nodes_rehydrated"] == 4
    assert reconstructed["outputs"]["cache_hits"] == reconstructed["outputs"]["completion_attempts"] == 1
    assert all(node["outputs"]["cache_hits"] == node["outputs"]["completion_attempts"] == 0
               for node in (judge, verify))
