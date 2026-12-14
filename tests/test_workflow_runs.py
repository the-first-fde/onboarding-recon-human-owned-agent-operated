import json

from conftest import clear_db_credentials

from recon.workflow import nodes
from recon.workflow.digests import step_digest
from recon.workflow.scope import open_scope
from recon.workflow.state import WorkflowInput, WorkflowState
from test_workflow_graph import REQUEST, candidate, deps, no_network, seed_cache


def test_rejected_response_content_changes_digest(deps):
    current = deps()
    valid = candidate()

    def response(wording):
        return json.dumps({"drafts": [valid, valid | {"quote": "absent from source",
                                                        "proposed": wording}]})

    cache = seed_cache(current, response("Synthetic variant A"))
    request = WorkflowInput(**REQUEST)
    state = WorkflowState(**REQUEST)

    def execute():
        scope = open_scope(request, current)
        scope.capture_draft_digest = True
        for handler in (nodes._collect, nodes._classify_signal, nodes._select_template):
            handler(state, scope)
        update = nodes._draft(state, scope)
        return update, step_digest("draft", scope, update)

    first, first_digest = execute()
    payload = json.loads(cache.read_text(encoding="utf-8"))
    payload["response"] = response("Synthetic variant B")
    cache.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
    second, second_digest = execute()
    assert first == second and first["draft_rejected"] == 1
    assert first_digest != second_digest


def test_run_request_forbids_caller_supplied_id():
    import pytest
    from pydantic import ValidationError
    from recon.workflow.runs import RunRequest

    for key in ("run_id", "thread_id", "checkpoint_id"):
        with pytest.raises(ValidationError):
            RunRequest.model_validate({k: v for k, v in REQUEST.items() if k != "run_id"} |
                                      {key: "caller-id"})


def test_rehydrate_completed_graph_with_same_inputs(deps):
    import pytest
    from langgraph.checkpoint.memory import InMemorySaver
    from recon.workflow.graph import _build_graph, _without_tracing
    from recon.workflow.rehydrate import ContextMismatch, rehydrate_scope

    current = deps()
    seed_cache(current, json.dumps({"drafts": [candidate()]}))
    request = WorkflowInput(**REQUEST)
    initial = WorkflowState(**REQUEST)
    scope = open_scope(request, current)
    scope.capture_draft_digest = True
    saver = InMemorySaver()
    config = {"configurable": {"thread_id": "test-thread"}}
    with _without_tracing():
        graph = _build_graph(saver)
        recorded = {
            name: step_digest(name, scope, result)
            for updates in graph.stream(initial, config, context=scope, stream_mode="updates",
                                        durability="sync")
            for name, result in updates.items()
        }
        state = WorkflowState.model_validate(graph.get_state(config).values)
    rebuilt = open_scope(request, current)
    rebuilt.capture_draft_digest = True
    assert rehydrate_scope(state, initial, rebuilt, recorded).proposals == scope.proposals
    assert state.reason == "proposals_ready"
    with pytest.raises(ContextMismatch):
        rehydrate_scope(state, initial, rebuilt, recorded | {"collect": "0" * 64})


def test_run_view_separates_execution_and_analysis():
    import pytest
    from pydantic import ValidationError
    from recon.output import RunStatusView
    from recon.workflow.runs import _view

    fields = dict(REQUEST, run_id="run-" + "a" * 32, lifecycle="completed",
                  analysis="not_applicable", reason="not_signal_kind", proposal_ids=[],
                  graph_version="workflow.v1", state_schema_version="workflow-state.v1",
                  rules_version="rules-v1", knowledge_version="sha256:" + "0" * 64,
                  steps=[], prompt_version=None, created_at=REQUEST["as_of"],
                  updated_at=REQUEST["as_of"], thread_id="internal")
    view = _view(fields)
    assert view.lifecycle == "completed" and view.analysis == "not_applicable"
    assert "thread_id" not in view.model_dump()
    with pytest.raises(ValidationError):
        RunStatusView.model_validate(view.model_dump() | {"analysis": "analyzed"})


def test_all_public_entry_points_disable_inherited_tracing(monkeypatch, deps):
    clear_db_credentials(monkeypatch)
    from contextlib import nullcontext

    import pytest
    from langchain_core.runnables.config import var_child_runnable_config
    from langchain_core.tracers.context import tracing_v2_callback_var
    from langsmith import tracing_context
    from langsmith.utils import tracing_is_enabled
    from recon.workflow import runs

    examined = []

    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return None
        def transaction(self):
            return nullcontext()
        def execute(self, statement):
            assert statement == "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"

    def connect(_):
        assert tracing_is_enabled() is False
        assert tracing_v2_callback_var.get() is None
        assert var_child_runnable_config.get() is None
        examined.append(True)
        return Connection(), object()

    monkeypatch.setattr(runs, "_connect", connect)
    monkeypatch.setattr(runs, "_record", lambda *_: None)
    monkeypatch.setattr(runs, "_policy_scope",
                        lambda *args, **kwargs: (_ for _ in ()).throw(runs.RunRefused("operations_halted")))
    principal = runs.RunPrincipal(actor_ref="fixture-owner")
    request = {key: value for key, value in REQUEST.items() if key != "run_id"}
    check = lambda *_: True
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    tracer = tracing_v2_callback_var.set(object())
    child = var_child_runnable_config.set({"callbacks": [object()]})
    try:
        with tracing_context(enabled=True, parent=False):
            with pytest.raises(runs.RunRefused, match="operations_halted"):
                runs.start_run(request, deps(), principal, check, object())
            assert runs.resume_run("run-test", deps(), principal, check, object()).code == "run_not_found"
            with pytest.raises(runs.RunRefused, match="run_not_found"):
                runs.get_run_status("run-test", principal, check, object())
    finally:
        var_child_runnable_config.reset(child)
        tracing_v2_callback_var.reset(tracer)
    assert len(examined) == 3



def write_edition_file(doc):
    import yaml

    front_matter = yaml.safe_dump(doc.model_dump(mode="json", exclude={"body", "path"}))
    doc.path.write_text(f"---\n{front_matter}---\n{doc.body}", encoding="utf-8", newline="\n")


def edition_row(doc, approval_hash):
    from recon import kms_db

    return dict(status="verified", doc_id=doc.id, version=doc.version, access_scope=doc.access_scope,
                source_file_hash=kms_db.file_hash(doc.path.read_bytes()), approval_status="approved",
                content_hash=kms_db.content_hash(doc), approval_source_hash=approval_hash,
                observed_at=doc.observed_at, observed_basis=doc.observed_basis,
                observed_precision=doc.observed_precision, observed_kind=doc.observed_kind,
                effective_from=doc.effective_from, effective_to=doc.effective_to)

def test_approval_checks_original_edition_when_observation_projects_dates(deps, monkeypatch):
    from dataclasses import replace
    from datetime import timedelta
    from types import SimpleNamespace

    import pytest
    from recon import kms_db
    from recon.knowledge import KnowledgeBase
    from recon.workflow import runs

    current = deps()
    template, source = current.kb.docs
    future = template.model_copy(update={
        "version": "v2", "observed_at": REQUEST["as_of"] + timedelta(days=1),
        "effective_from": REQUEST["as_of"].date() + timedelta(days=2),
    })
    template = template.model_copy(update={"effective_to": future.effective_from})
    current = replace(current, kb=KnowledgeBase((template, future, source)))
    approved = {
        (doc.id, doc.version): {"content_hash": kms_db.content_hash(doc),
                                "edition_hash": kms_db.edition_hash(doc),
                                "access_scope": doc.access_scope}
        for doc in (template, source)
    }
    monkeypatch.setattr(kms_db, "_read_approval_list", lambda _: (approved, "fixture-hash"))

    for doc in (template, source):
        write_edition_file(doc)
    rows = [edition_row(doc, "fixture-hash") for doc in (template, source)]

    class Connection:
        def execute(self, statement, params=()):
            if "recon.workflow_run_knowledge" in statement:
                return SimpleNamespace(fetchall=lambda: [])
            assert "recon.access_sync_state" in statement
            return SimpleNamespace(
                fetchone=lambda: {"status": "verified"},
                fetchall=lambda: rows,
            )

    request = WorkflowInput(**REQUEST)
    operations = SimpleNamespace(halted=lambda: False)
    scope = runs._policy_scope(Connection(), request, current, operations, approval=(approved, "fixture-hash"))
    assert scope.kb.get(template.id)[0].effective_to is None
    for key in ("content_hash", "observed_basis", "effective_to", "approval_source_hash",
                "source_file_hash", "approval_status"):
        original = rows[0][key]
        rows[0][key] = "different"
        with pytest.raises(runs.RunRefused, match="knowledge_unapproved"):
            runs._policy_scope(Connection(), request, current, operations, approval=(approved, "fixture-hash"))
        rows[0][key] = original
    approved[template.id, template.version]["edition_hash"] = "0" * 64
    with pytest.raises(runs.RunRefused, match="knowledge_unapproved"):
        runs._policy_scope(Connection(), request, current, operations, approval=(approved, "fixture-hash"))


def test_workflow_run_sample_matches_exported_schema():
    from pathlib import Path

    from recon.output import RunStatusView

    root = Path(__file__).resolve().parents[1]
    schema = json.loads((root / "schemas" / "workflow_run.schema.json").read_text(encoding="utf-8"))
    sample = (root / "docs" / "samples" / "workflow_run.sample.json").read_text(encoding="utf-8")
    assert schema == RunStatusView.model_json_schema(by_alias=True)
    assert RunStatusView.model_validate_json(sample).model_dump(mode="json") == json.loads(sample)


def test_workflow_run_sample_validates_as_json_schema():
    from pathlib import Path

    import pytest

    # jsonschema is available through the optional UI/Notion dependencies.
    # The model-and-export test above runs even in a minimal workflow environment.
    jsonschema = pytest.importorskip("jsonschema")
    root = Path(__file__).resolve().parents[1]
    schema = json.loads((root / "schemas" / "workflow_run.schema.json").read_text(encoding="utf-8"))
    sample = json.loads((root / "docs" / "samples" / "workflow_run.sample.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema, format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER).validate(sample)


def test_status_rechecks_current_policy_without_writes(deps, monkeypatch):
    clear_db_credentials(monkeypatch)
    from types import SimpleNamespace

    import pytest
    from recon.workflow import runs
    from recon.workflow.digests import input_digests, knowledge_version

    current = deps()
    scope = open_scope(WorkflowInput(**REQUEST), current)
    principal = runs.RunPrincipal(actor_ref="fixture-owner")
    run_id = "run-" + "a" * 32
    row = dict(REQUEST, run_id=run_id, requested_by=principal.actor_ref,
               thread_id="0e439fcb-12e8-4a16-89b4-e1b0b0930b49",
               lifecycle="completed", analysis="not_applicable", reason="not_signal_kind", steps=[],
               proposal_ids=[], graph_version=runs.GRAPH_VERSION, state_schema_version=runs.STATE_SCHEMA_VERSION,
               rules_version=current.rules_version, knowledge_version=knowledge_version(scope), prompt_version=None,
               created_at=REQUEST["as_of"], updated_at=REQUEST["as_of"], **input_digests(scope, current.kb))

    for doc in current.kb.docs:
        write_edition_file(doc)
    rows = [edition_row(doc, "fixture") for doc in current.kb.docs]

    class ReadOnly:
        verified = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def transaction(self):
            from contextlib import nullcontext
            return nullcontext()

        def execute(self, statement, params=()):
            if statement == "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY":
                return None
            assert statement.lstrip().startswith("SELECT") and "pg_advisory" not in statement
            if "recon.workflow_run_knowledge" in statement:
                return SimpleNamespace(fetchall=lambda: [])
            assert "recon.access_sync_state" in statement
            return SimpleNamespace(
                fetchone=lambda: {"status": "verified" if self.verified else "syncing"},
                fetchall=lambda: rows,
            )

    connection = ReadOnly()
    monkeypatch.setattr(runs, "_connect", lambda _: (connection, None))
    monkeypatch.setattr(runs, "_record", lambda *_: row)
    monkeypatch.setattr(runs, "_audit", lambda *_: pytest.fail("status wrote audit"))
    monkeypatch.setattr(runs, "_try_lock", lambda *_: pytest.fail("status acquired lock"))
    monkeypatch.setattr(runs, "load_state", lambda *_: pytest.fail("terminal status used checkpoint"))
    from recon import kms_db
    approved = {(doc.id, doc.version): dict(content_hash=kms_db.content_hash(doc),
                                           edition_hash=kms_db.edition_hash(doc),
                                           access_scope=doc.access_scope) for doc in current.kb.docs}
    monkeypatch.setattr(kms_db, "_read_approval_list", lambda _: (approved, "fixture"))

    def query(*, deps=current, allowed=True, operations=SimpleNamespace(halted=lambda: False)):
        return runs.get_run_status(run_id, principal, lambda *_: allowed, object(),
                                   deps=deps, operations_policy=operations)

    with pytest.raises(runs.RunRefused, match="run_not_found"):
        query(allowed=False)
    with pytest.raises(runs.RunRefused, match="access_sync_unverified"):
        query()
    connection.verified = True
    with pytest.raises(runs.RunRefused, match="operations_halted"):
        query(operations=SimpleNamespace(halted=lambda: True))
    with pytest.raises(runs.RunRefused, match="access_policy_unavailable"):
        query(deps=None)
    calls = []
    require_collection = runs.require_collection

    def track_collection(*args):
        calls.append(True)
        return require_collection(*args)

    monkeypatch.setattr(runs, "require_collection", track_collection)
    assert query().reason == "not_signal_kind"
    assert calls == [True]
    row.update(lifecycle="failed", analysis=None, reason="resume_version_incompatible",
               graph_version="workflow.old", rules_version="old-rules")
    assert (query().lifecycle, query().reason) == ("failed", "resume_version_incompatible")
    with pytest.raises(runs.RunRefused, match="run_not_found"):
        query(allowed=False)
    with pytest.raises(runs.RunRefused, match="operations_halted"):
        query(operations=SimpleNamespace(halted=lambda: True))
    connection.verified = False
    with pytest.raises(runs.RunRefused, match="access_sync_unverified"):
        query()
    connection.verified = True
    row.update(lifecycle="running", analysis=None, reason=None)
    with pytest.raises(runs.RunRefused, match="resume_version_incompatible"):
        query()
    row["graph_version"] = runs.GRAPH_VERSION
    with pytest.raises(runs.RunRefused, match="resume_context_mismatch"):
        query()
    row["rules_version"] = current.rules_version
    state = runs._initial(row).model_copy(update={"source_ref": "kms:missing-edition@v1"})
    monkeypatch.setattr(runs, "load_state", lambda *_: state)
    with pytest.raises(runs.RunRefused, match="^resume_context_mismatch$"):
        query()
    from recon.workflow.checkpoint import DatabaseDriverError

    def unavailable(*_):
        raise DatabaseDriverError("private details")

    monkeypatch.setattr(runs, "load_state", unavailable)
    with pytest.raises(runs.RunRefused, match="^db_unavailable$"):
        query()


def test_snapshot_preserves_driver_errors():
    from types import SimpleNamespace

    import pytest
    from recon.workflow import runs
    from recon.workflow.checkpoint import DatabaseDriverError

    def read(_):
        raise DatabaseDriverError("private details")

    with pytest.raises(DatabaseDriverError):
        runs._snapshot(SimpleNamespace(get_state=read), {"thread_id": "thread"}, None)


def test_start_regenerates_unsafe_server_run_id_before_authorization(monkeypatch):
    clear_db_credentials(monkeypatch)
    import re
    from uuid import UUID

    import pytest
    from recon.access import is_safe_ref
    from recon.workflow import runs

    rejected = UUID("04364106-70ff-4ac6-abbb-3ae43653634a")
    accepted = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
    generated = iter((rejected, accepted))
    seen = []
    monkeypatch.setattr(runs, "uuid4", lambda: next(generated))

    def authorize(principal, run_id, action):
        seen.append((run_id, action))
        return False

    principal = runs.RunPrincipal(actor_ref="fixture-owner")
    request = {key: value for key, value in REQUEST.items() if key != "run_id"}
    with pytest.raises(runs.RunRefused, match="^run_not_found$"):
        runs.start_run(request, None, principal, authorize, None)
    assert seen == [("run-" + accepted.hex, "start")]
    assert is_safe_ref(seen[0][0])
    assert re.fullmatch(r"run-[0-9a-f]{32}", seen[0][0])


def test_start_rejects_exhausted_run_id_generation_before_side_effects(monkeypatch):
    clear_db_credentials(monkeypatch)
    from uuid import UUID

    import pytest
    from recon.workflow import runs

    rejected = UUID("04364106-70ff-4ac6-abbb-3ae43653634a")
    attempts = []
    def generate():
        attempts.append(True)
        return rejected

    monkeypatch.setattr(runs, "uuid4", generate)
    monkeypatch.setattr(runs, "_connect", lambda *_: pytest.fail("connected"))
    principal = runs.RunPrincipal(actor_ref="fixture-owner")
    request = {key: value for key, value in REQUEST.items() if key != "run_id"}
    with pytest.raises(runs.RunRefused, match="^dependency_failed$"):
        runs.start_run(request, None, principal, lambda *_: pytest.fail("authorized"), None)
    assert 1 < len(attempts) <= 100


def test_start_registers_regenerated_safe_run_id(monkeypatch, deps):
    clear_db_credentials(monkeypatch)
    from uuid import UUID

    from recon.workflow import runs

    rejected = UUID("04364106-70ff-4ac6-abbb-3ae43653634a")
    accepted = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
    generated = iter((rejected, accepted))
    seen = []

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    def register(conn, request, scope, dependencies, principal):
        seen.append(("registered", request.run_id))
        return {"run_id": request.run_id}

    monkeypatch.setattr(runs, "uuid4", lambda: next(generated))
    monkeypatch.setattr(runs, "_connect", lambda _: (Connection(), object()))
    monkeypatch.setattr(runs, "_policy_scope", lambda *args, **kwargs: object())
    monkeypatch.setattr(runs, "_register", register)
    monkeypatch.setattr(runs, "_try_lock", lambda *_: True)
    monkeypatch.setattr(runs, "_begin_epoch", lambda *_: 1)
    monkeypatch.setattr(runs, "_build_graph", lambda *_: object())
    monkeypatch.setattr(runs, "_initial", lambda *_: object())
    monkeypatch.setattr(runs, "_execute", lambda *args: "completed")

    def authorize(principal, run_id, action):
        seen.append(("authorized", run_id))
        return True

    request = {key: value for key, value in REQUEST.items() if key != "run_id"}
    assert runs.start_run(request, deps(), runs.RunPrincipal(actor_ref="fixture-owner"),
                          authorize, None) == "completed"
    run_id = "run-" + accepted.hex
    assert seen == [("authorized", run_id), ("registered", run_id), ("authorized", run_id)]


def test_r6_failed_view_accepts_permanent_refusals():
    from pathlib import Path

    from recon.output import RunStatusView

    path = Path(__file__).resolve().parents[1] / "docs" / "samples" / "workflow_run.sample.json"
    sample = json.loads(path.read_text(encoding="utf-8"))
    for reason in ("checkpoint_invalid", "resume_version_incompatible", "resume_context_mismatch"):
        view = RunStatusView.model_validate(sample | {"analysis": None, "lifecycle": "failed",
                                                     "reason": reason})
        assert view.reason == reason


def test_r6_step_digests_detect_changes_hidden_from_state_updates(deps):
    from langgraph.runtime import Runtime
    from recon.workflow.digests import input_digests

    current = deps()
    request = WorkflowInput(**REQUEST)
    state = WorkflowState(**REQUEST)

    def observe(node, preceding=()):
        scope = open_scope(request, current)
        scope.capture_draft_digest = True
        runtime = Runtime(context=scope)
        for adapter in preceding:
            adapter(state, runtime)
        update = getattr(nodes, node)(state, runtime)
        return input_digests(scope, current.kb), update, step_digest(node, scope, update)

    first = observe("collect")
    event, = current.collector.records
    current.collector.records = [event.model_copy(update={"text": "Changed synthetic body"})]
    second = observe("collect")
    assert first[:2] == second[:2]
    assert first[2] != second[2]
    current.collector.records = [event]

    draft = candidate()
    cache = seed_cache(current, json.dumps({"drafts": [draft]}))
    preceding = (nodes.collect, nodes.classify_signal, nodes.select_template)
    first = observe("draft", preceding)
    changed = draft | {"proposed": draft["proposed"] + " Changed wording."}
    payload = json.loads(cache.read_text(encoding="utf-8"))
    payload["response"] = json.dumps({"drafts": [changed]})
    cache.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
    second = observe("draft", preceding)
    assert first[1]["draft_valid"] == 1
    assert first[:2] == second[:2]
    assert first[2] != second[2]


def test_recorded_knowledge_rejects_withdrawn_or_narrowed(monkeypatch):
    import pytest
    from types import SimpleNamespace
    from recon.workflow import runs

    entry = {"doc_id": "fixture-doc", "version": "v1", "recorded_scope": "llm_allowed",
             "current_scope": "llm_allowed", "approval_status": "approved",
             "content_hash": "a" * 64, "approval_source_hash": "b" * 64}
    approved = {("fixture-doc", "v1"): {"access_scope": "llm_allowed", "content_hash": "a" * 64}}
    monkeypatch.setattr(runs, "_current_approval_list", lambda: (approved, "b" * 64))
    class Connection:
        def __init__(self, status):
            self.status = status
        def execute(self, sql, params=()):
            if "access_sync_state" in sql:
                return SimpleNamespace(fetchone=lambda: {"status": self.status})
            return SimpleNamespace(fetchall=lambda: [entry])

    conn = Connection("verified")
    runs._recorded_knowledge_permitted(conn, "run-example", (approved, "b" * 64))
    for field, bad in (("approval_status", "withdrawn"), ("current_scope", "code_only"),
                       ("approval_source_hash", "c" * 64), ("content_hash", "c" * 64)):
        original = entry[field]
        entry[field] = bad
        with pytest.raises(runs.RunRefused, match="knowledge_unapproved"):
            runs._recorded_knowledge_permitted(conn, "run-example", (approved, "b" * 64))
        entry[field] = original
    approved[("fixture-doc", "v1")]["access_scope"] = "code_only"
    with pytest.raises(runs.RunRefused, match="knowledge_unapproved"):
        runs._recorded_knowledge_permitted(conn, "run-example", (approved, "b" * 64))
    approved.clear()
    with pytest.raises(runs.RunRefused, match="knowledge_unapproved"):
        runs._recorded_knowledge_permitted(conn, "run-example", (approved, "b" * 64))
    with pytest.raises(runs.RunRefused, match="access_sync_unverified"):
        runs._recorded_knowledge_permitted(Connection("unverified"), "run-example", (approved, "b" * 64))


def test_status_starts_read_only_repeatable_read_before_any_read(monkeypatch):
    import pytest
    from contextlib import contextmanager
    from recon.workflow import runs

    calls = []
    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return None
        @contextmanager
        def transaction(self):
            calls.append("begin")
            yield
        def execute(self, statement, *args):
            calls.append(statement)
    conn = Connection()
    monkeypatch.setattr(runs, "_runtime", lambda: None)
    monkeypatch.setattr(runs, "_connect", lambda _: (conn, None))
    monkeypatch.setattr(runs, "_record", lambda *_: calls.append("read") or None)
    with pytest.raises(runs.RunRefused, match="run_not_found"):
        runs.get_run_status("run-example", runs.RunPrincipal(actor_ref="fixture-owner"), None, None)
    assert calls == ["begin", "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY", "read"]


def test_r8_recorded_knowledge_rejects_missing_or_invalid_approval_file(tmp_path, monkeypatch):
    import pytest
    from types import SimpleNamespace
    from recon.workflow import runs

    class Connection:
        def execute(self, sql, params=()):
            if "access_sync_state" in sql:
                return SimpleNamespace(fetchone=lambda: {"status": "verified"})
            return SimpleNamespace(fetchone=lambda: None, fetchall=lambda: [{"doc_id": "fixture-doc", "version": "v1",
                "recorded_scope": "llm_allowed", "current_scope": "llm_allowed",
                "approval_status": "approved", "content_hash": "a" * 64,
                "approval_source_hash": "b" * 64}])

    path = (tmp_path / "approvals.yaml").resolve()
    monkeypatch.setattr(runs, "_APPROVAL_LIST", path)
    with pytest.raises(runs.RunRefused, match="^knowledge_unapproved$"):
        runs._recorded_knowledge_permitted(Connection(), "run-example", runs._current_approval_list())
    path.write_text("editions: [invalid]", encoding="utf-8", newline="\n")
    with pytest.raises(runs.RunRefused, match="^knowledge_unapproved$"):
        runs._recorded_knowledge_permitted(Connection(), "run-example", runs._current_approval_list())


def test_r8b_status_and_resume_share_one_approval_snapshot(deps, monkeypatch):
    from contextlib import nullcontext
    from dataclasses import replace
    from types import SimpleNamespace
    import pytest
    from recon import kms_db
    from recon.knowledge import KnowledgeBase
    from recon.workflow import runs
    from recon.workflow.digests import input_digests, knowledge_version

    current = replace(deps(), kb=KnowledgeBase(()))
    scope = open_scope(WorkflowInput(**REQUEST), current)
    run_id = "run-" + "a" * 32
    principal = runs.RunPrincipal(actor_ref="fixture-owner")
    row = dict(REQUEST, run_id=run_id, requested_by=principal.actor_ref,
               thread_id="fixture-thread", lifecycle="completed", graph_version=runs.GRAPH_VERSION,
               state_schema_version=runs.STATE_SCHEMA_VERSION, rules_version=current.rules_version,
               knowledge_version=knowledge_version(scope), prompt_version=None,
               **input_digests(scope, current.kb))
    recorded = {"doc_id": "fixture-doc", "version": "v1", "recorded_scope": "llm_allowed",
                "current_scope": "llm_allowed", "approval_status": "approved",
                "content_hash": "a" * 64, "approval_source_hash": "b" * 64}
    approved = {("fixture-doc", "v1"): {"access_scope": "llm_allowed", "content_hash": "a" * 64}}
    class Connection:
        def __enter__(self): return self
        def __exit__(self, *args): return None
        def transaction(self): return nullcontext()
        def execute(self, sql, params=()):
            if sql.startswith("SET TRANSACTION"):
                return None
            if "workflow_run_knowledge" in sql:
                return SimpleNamespace(fetchall=lambda: [recorded])
            if "unnest" in sql:
                return SimpleNamespace(fetchall=lambda: [{"status": "verified", "doc_id": None, "version": None}])
            assert "access_sync_state" in sql
            return SimpleNamespace(fetchone=lambda: {"status": "verified"})

    monkeypatch.setattr(runs, "_runtime", lambda: None)
    monkeypatch.setattr(runs, "_connect", lambda _: (Connection(), None))
    monkeypatch.setattr(runs, "_record", lambda *_: row)
    monkeypatch.setattr(runs, "_audit", lambda *_: None)
    monkeypatch.setattr(runs, "_try_lock", lambda *_: True)
    monkeypatch.setattr(runs, "_begin_epoch", lambda *_: (_ for _ in ()).throw(runs.RunRefused("run_busy")))
    monkeypatch.setattr(runs, "_view", lambda *_: "completed")
    monkeypatch.setattr(runs, "require_collection", lambda *_: None)
    operations = SimpleNamespace(halted=lambda: False)
    calls = []
    revoked = True
    def read(_):
        calls.append("read")
        return ({} if revoked and calls.count("read") > 1 else approved, "b" * 64)
    monkeypatch.setattr(kms_db, "_read_approval_list", read)
    assert runs.get_run_status(run_id, principal, lambda *_: True, None, deps=current,
                               operations_policy=operations) == "completed"
    assert calls == ["read"]
    calls.clear()
    revoked = False
    row["lifecycle"] = "running"
    assert runs.resume_run(run_id, current, principal, lambda *_: True, None,
                           operations_policy=operations).code == "run_busy"
    assert len(calls) == 2
    calls.clear()
    revoked = True
    def lock(*_):
        calls.append("lock")
        return True
    monkeypatch.setattr(runs, "_try_lock", lock)
    assert runs.resume_run(run_id, current, principal, lambda *_: True, None,
                           operations_policy=operations).code == "knowledge_unapproved"
    assert calls == ["read", "lock", "read"]
    monkeypatch.setattr(kms_db, "_read_approval_list", lambda _: ({}, "b" * 64))
    assert runs.resume_run(run_id, current, principal, lambda *_: True, None,
                           operations_policy=operations).code == "knowledge_unapproved"
    row["lifecycle"] = "completed"
    with pytest.raises(runs.RunRefused, match="^knowledge_unapproved$"):
        runs.get_run_status(run_id, principal, lambda *_: True, None, deps=current,
                            operations_policy=operations)
