"""Start, inspect and resume evaluation workflows on one database session."""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError, field_validator

from recon import db, kms_db
from recon.access import FailClosedError, is_safe_ref
from recon.drafter import PROMPT_VERSION
from recon.knowledge import KnowledgeError, parse_knowledge_bytes
from recon.output import RunStatusView
from recon.snapshot import require_collection
from recon.tracing import Tracer
from recon.workflow.checkpoint import (
    CHECKPOINT_DATA_ERRORS, GRAPH_VERSION, NODES, STATE_SCHEMA_VERSION, CheckpointInvalid, CheckpointWriteRefused,
    DatabaseDriverError, load_state, open_checkpointer, thread_config,
)
from recon.workflow.digests import input_digests, knowledge_version, step_digest
from recon.workflow.graph import _build_graph, _without_tracing
from recon.workflow.ledger import AuditEvent, REFUSALS, append_audit, new_server_ref, run_lock_key
from recon.workflow.observe import workflow_attempt, workflow_tracer
from recon.workflow.rehydrate import ContextMismatch, rehydrate_scope
from recon.workflow.scope import CollectorUnsupported, WorkflowDeps, open_scope
from recon.workflow.state import (
    ABANDONABLE_REASONS, WorkflowInput, WorkflowMode, WorkflowState, _Contract, _RequestFields,
)

_VERSIONS = (GRAPH_VERSION, STATE_SCHEMA_VERSION)
_APPROVAL_LIST = Path(__file__).resolve().parents[3] / "rules" / "kms_approved_editions.yaml"
_SCOPE_RANK = {"code_only": 0, "llm_allowed": 1}
_NEW_RUN = {"run_terminal"} | ABANDONABLE_REASONS
_PUBLIC_FIELDS = set(RunStatusView.model_fields) - {"contract_version"}
_EDITION_FIELDS = ("observed_at", "observed_basis", "observed_precision", "observed_kind",
                   "effective_from", "effective_to")


class RunRequest(_RequestFields):
    as_of: datetime
    mode: WorkflowMode
    signal_ref: str


class RunPrincipal(_Contract):
    actor_ref: str

    @field_validator("actor_ref")
    @classmethod
    def _safe_actor(cls, ref):
        if not is_safe_ref(ref):
            raise ValueError("unsafe actor reference")
        return ref


RunAccessCheck = Callable[[RunPrincipal, str, str], bool]


class OperationsPolicy(Protocol):
    def halted(self) -> bool: ...


class RunRefused(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class ResumeOutcome:
    code: str
    status: RunStatusView | None = None

    @property
    def new_run_required(self) -> bool:
        return self.code in _NEW_RUN


def _authorized(check, principal, run_id, action):
    try:
        return check is not None and check(principal, run_id, action) is True
    except Exception:
        return False


def _new_run_id():
    try:
        return new_server_ref("run", uuid4)
    except ValueError:
        raise RunRefused("dependency_failed") from None


def _connect(settings):
    conn = db.connect_psycopg(settings, autocommit=True)
    try:
        saver = open_checkpointer(conn)
    except Exception:
        conn.close()
        raise
    return conn, saver


def _runtime():
    db.assert_runtime_environment(os.environ)


def _record(conn, run_id):
    return conn.execute("SELECT * FROM recon.workflow_run WHERE run_id=%s", (run_id,)).fetchone()


def _row_versions(row):
    return row["graph_version"], row["state_schema_version"]


def _audit(conn, row, event, principal, reason=None):
    append_audit(conn, row["run_id"], event, principal.actor_ref, reason, _row_versions(row))


def _try_lock(conn, row):
    result = conn.execute("SELECT pg_try_advisory_lock(%s::int,%s::int) AS locked",
                          run_lock_key(row["run_id"])).fetchone()
    return result["locked"]


# Two-int advisory locks have objsubid=2 and store the unsigned key halves.
_FENCE_LOCK = """EXISTS (SELECT 1 FROM pg_locks WHERE locktype='advisory'
    AND pid=pg_backend_pid() AND granted AND mode='ExclusiveLock'
    AND database=(SELECT oid FROM pg_database WHERE datname=current_database())
    AND objsubid=2 AND classid::bigint=%s AND objid::bigint=%s)"""


def _fence_key(run_id):
    return tuple(value & 0xffffffff for value in run_lock_key(run_id))


def _begin_epoch(conn, row):
    with conn.transaction():
        result = conn.execute(
            """UPDATE recon.workflow_run SET execution_epoch=execution_epoch+1
               WHERE run_id=%s AND lifecycle='running' AND """ + _FENCE_LOCK +
            " RETURNING execution_epoch",
            (row["run_id"], *_fence_key(row["run_id"])),
        ).fetchone()
        if result is None:
            raise RunRefused("run_busy")
    return result["execution_epoch"]


def _current_approval_list():
    try:
        if (_APPROVAL_LIST.resolve() != _APPROVAL_LIST
                or getattr(_APPROVAL_LIST, "is_junction", lambda: False)()):
            raise RunRefused("knowledge_unapproved")
        return kms_db._read_approval_list(_APPROVAL_LIST)
    except (kms_db.KmsImportError, OSError, RuntimeError):
        raise RunRefused("knowledge_unapproved") from None


def _recorded_knowledge_permitted(conn, run_id, approval):
    if conn.execute("SELECT status FROM recon.access_sync_state WHERE id=1").fetchone() != {
        "status": "verified",
    }:
        raise RunRefused("access_sync_unverified")
    rows = conn.execute(
        """SELECT recorded.doc_id, recorded.version, recorded.access_scope AS recorded_scope,
                  current_access.access_scope AS current_scope, doc.approval_status,
                  doc.content_hash, doc.approval_source_hash
           FROM recon.workflow_run_knowledge recorded
           LEFT JOIN recon.knowledge_doc doc USING (doc_id, version)
           LEFT JOIN recon.access_current current_access USING (doc_id, version)
           WHERE recorded.run_id=%s""", (run_id,),
    ).fetchall()
    if not rows:
        return
    approved, approval_hash = approval
    try:
        for row in rows:
            entry = approved[(row["doc_id"], row["version"])]
            if (row["approval_status"] != "approved"
                    or _SCOPE_RANK[row["current_scope"]] < _SCOPE_RANK[row["recorded_scope"]]
                    or _SCOPE_RANK[entry["access_scope"]] < _SCOPE_RANK[row["recorded_scope"]]
                    or entry["content_hash"] != row["content_hash"]
                    or row["approval_source_hash"] != approval_hash):
                raise RunRefused("knowledge_unapproved")
    except (KeyError, TypeError):
        raise RunRefused("knowledge_unapproved") from None


def _policy_scope(conn, request, deps, operations_policy, *, approval, expected=None, knowledge_only=False):
    if conn.execute("SELECT status FROM recon.access_sync_state WHERE id=1").fetchone() != {
        "status": "verified",
    }:
        raise RunRefused("access_sync_unverified")
    try:
        scope = open_scope(request, deps)
    except CollectorUnsupported:
        raise RunRefused("collector_unsupported") from None
    except FailClosedError as error:
        raise RunRefused(error.code if error.code in REFUSALS else "knowledge_unapproved") from None
    try:
        approved, approval_hash = approval
        access_rows = conn.execute(
            """SELECT sync.status, wanted.doc_id, wanted.version, access.access_scope,
                      access.source_file_hash, edition.approval_status, edition.content_hash,
                      edition.approval_source_hash, edition.observed_at, edition.observed_basis,
                      edition.observed_precision, edition.observed_kind,
                      edition.effective_from, edition.effective_to
               FROM recon.access_sync_state sync
               LEFT JOIN unnest(%s::text[], %s::text[]) AS wanted(doc_id, version) ON true
               LEFT JOIN recon.access_current access USING (doc_id,version)
               LEFT JOIN recon.knowledge_doc edition USING (doc_id,version)
               WHERE sync.id=1""",
            ([doc.id for doc in scope.kb.docs], [doc.version for doc in scope.kb.docs]),
        ).fetchall()
        if not access_rows or access_rows[0]["status"] != "verified":
            raise RunRefused("access_sync_unverified")
        access = {(row["doc_id"], row["version"]): row for row in access_rows}
        observed_keys = {(doc.id, doc.version) for doc in scope.kb.docs}
        editions = {}
        for original in deps.kb.docs:
            key = (original.id, original.version)
            if key in observed_keys:
                if key in editions:
                    raise RunRefused("knowledge_unapproved")
                editions[key] = original
        for doc in scope.kb.docs:
            key = (doc.id, doc.version)
            # The observation view projects effective_to to hide future editions.
            # Check approval against the actual file edition and use the projected dates for decisions.
            original = editions[key]
            if (key not in approved or not kms_db._approval_matches(original, approved[key])
                    or doc != original.model_copy(update={"effective_to": doc.effective_to})):
                raise RunRefused("knowledge_unapproved")
            row = access[key]
            if (row["access_scope"] != doc.access_scope
                    or _SCOPE_RANK[doc.access_scope] > _SCOPE_RANK[approved[key]["access_scope"]]
                    or row["approval_status"] != "approved"
                    or row["content_hash"] != kms_db.content_hash(original)
                    or row["approval_source_hash"] != approval_hash
                    or any(row[name] != getattr(original, name) for name in _EDITION_FIELDS)):
                raise RunRefused("knowledge_unapproved")
            path = original.path.absolute()
            kms_db._safe_path(path)
            if path.resolve() != path:
                raise RunRefused("knowledge_unapproved")
            data = path.read_bytes()
            if (row["source_file_hash"] != kms_db.file_hash(data)
                    or parse_knowledge_bytes(original.path, data, allow_replay=deps.kb.allow_replay)
                    != original):
                raise RunRefused("knowledge_unapproved")
    except RunRefused:
        raise
    except (kms_db.KmsImportError, KnowledgeError, KeyError, OSError, RuntimeError):
        raise RunRefused("knowledge_unapproved") from None
    if knowledge_only:
        return scope
    if expected is not None:
        try:
            hashes = input_digests(scope, deps.kb) | {
                "knowledge_version": knowledge_version(scope), "rules_version": deps.rules_version,
            }
        except (OSError, TypeError, ValueError):
            raise ContextMismatch() from None
        if (any(expected[name] != value for name, value in hashes.items())
                or expected.get("prompt_version") not in {None, PROMPT_VERSION}):
            raise ContextMismatch()
    try:
        permitted = operations_policy is not None and operations_policy.halted() is False
    except Exception:
        permitted = False
    if not permitted:
        raise RunRefused("operations_halted")
    try:
        require_collection(scope.collector, scope.as_of, scope.policy)
    except FailClosedError as error:
        raise RunRefused(error.code if error.code in REFUSALS else "collection_failed") from None
    scope.capture_draft_digest = True
    return scope


def _request(row):
    return WorkflowInput.model_validate({name: row[name] for name in WorkflowInput.model_fields})


def _initial(row):
    return WorkflowState(**_request(row).model_dump(), rules_version=row["rules_version"],
                         knowledge_version=row["knowledge_version"])


def _register(conn, request, scope, deps, principal):
    try:
        hashes = input_digests(scope, deps.kb)
    except OSError:
        raise RunRefused("prompt_read_failed") from None
    except (ValueError, TypeError):
        raise RunRefused("dependency_failed") from None
    row = dict(request.model_dump(mode="json"), thread_id=str(uuid4()),
               requested_by=principal.actor_ref, rules_version=deps.rules_version,
               knowledge_version=knowledge_version(scope), graph_version=GRAPH_VERSION,
               state_schema_version=STATE_SCHEMA_VERSION, **hashes)
    # Validate reference values before writing them to the registration or audit.
    _initial(row)
    with conn.transaction():
        saved = conn.execute(
            """INSERT INTO recon.workflow_run
               (run_id,thread_id,requested_by,mode,as_of,signal_ref,rules_version,knowledge_version,
                graph_version,state_schema_version,knowledge_digest,rules_digest,policy_digest,
                decisions_digest,prompt_digest)
               VALUES (%(run_id)s,%(thread_id)s,%(requested_by)s,%(mode)s,%(as_of)s,%(signal_ref)s,
                       %(rules_version)s,%(knowledge_version)s,%(graph_version)s,%(state_schema_version)s,
                       %(knowledge_digest)s,%(rules_digest)s,%(policy_digest)s,%(decisions_digest)s,
                       %(prompt_digest)s) RETURNING *""", row,
        ).fetchone()
        for doc in scope.kb.docs:
            conn.execute(
                "INSERT INTO recon.workflow_run_knowledge (run_id,doc_id,version,access_scope) "
                "VALUES (%s,%s,%s,%s)",
                (saved["run_id"], doc.id, doc.version, doc.access_scope),
            )
        _audit(conn, saved, AuditEvent.RUN_STARTED, principal)
    return saved


def _view(row, state=None, *, reason=None):
    fields = {name: row[name] for name in _PUBLIC_FIELDS}
    if state is not None:
        fields.update(steps=state.model_dump(mode="json")["steps"], proposal_ids=state.proposal_ids,
                      prompt_version=state.prompt_version)
    if reason is not None:
        fields["reason"] = reason
    return RunStatusView(contract_version="run-status.v1", **fields)


def _finish(conn, row, epoch, principal, *, state=None, failure=None, resumed=False):
    updates = {
        "lifecycle": "failed" if failure else state.run_status,
        "analysis": None if failure else state.analysis,
        "reason": failure or state.reason,
        "steps": [] if state is None else state.model_dump(mode="json")["steps"],
        "proposal_ids": [] if state is None else list(state.proposal_ids),
        "prompt_version": None if state is None else state.prompt_version,
    }
    view = _view(row | updates)
    with conn.transaction():
        saved = conn.execute(
            """UPDATE recon.workflow_run
               SET lifecycle=%s,analysis=%s,reason=%s,steps=%s::jsonb,proposal_ids=%s,prompt_version=%s,
                   updated_at=now(),finished_at=now()
               WHERE run_id=%s AND execution_epoch=%s AND lifecycle='running' AND """ + _FENCE_LOCK +
            " RETURNING *",
            (view.lifecycle, view.analysis, view.reason,
             json.dumps(view.model_dump(mode="json")["steps"], ensure_ascii=False),
             list(view.proposal_ids), view.prompt_version, row["run_id"], epoch,
             *_fence_key(row["run_id"])),
        ).fetchone()
        if saved is None:
            raise RunRefused("run_busy")
        if resumed:
            _audit(conn, saved, AuditEvent.RUN_RESUMED, principal)
        _audit(conn, saved, AuditEvent.RUN_FINISHED, principal, view.reason)
    return _view(saved)


def _record_digest(conn, row, epoch, name, digest):
    key = row["run_id"]
    with conn.transaction():
        inserted = conn.execute(
            """INSERT INTO recon.workflow_step_digest (run_id,node,digest)
               SELECT run_id,%s,%s FROM recon.workflow_run
               WHERE run_id=%s AND execution_epoch=%s AND lifecycle='running' AND """ + _FENCE_LOCK +
            " ON CONFLICT DO NOTHING RETURNING digest",
            (name, digest, key, epoch, *_fence_key(key)),
        ).fetchone()
        if inserted is None:
            previous = conn.execute(
                """SELECT d.digest FROM recon.workflow_step_digest d JOIN recon.workflow_run r USING (run_id)
                   WHERE d.run_id=%s AND d.node=%s AND r.execution_epoch=%s
                     AND r.lifecycle='running' AND """ + _FENCE_LOCK, (key, name, epoch, *_fence_key(key)),
            ).fetchone()
            if previous is None or previous["digest"] != digest:
                raise ContextMismatch()


def _matches_registration(state, row):
    initial = _initial(row)
    fields = (*WorkflowInput.model_fields, "rules_version", "knowledge_version")
    if (any(getattr(state, name) != getattr(initial, name) for name in fields)
            or state.prompt_version not in {None, PROMPT_VERSION}):
        raise CheckpointInvalid()
    return state


def _snapshot(graph, row, fallback):
    try:
        snapshot = graph.get_state(thread_config(row["thread_id"]))
        state = WorkflowState.model_validate(snapshot.values or fallback.model_dump())
        return _matches_registration(state, row), snapshot.next
    except CHECKPOINT_DATA_ERRORS:
        raise CheckpointInvalid() from None


def _execute(conn, saver, row, scope, principal, epoch, graph, graph_input, *, resumed=False):
    config = thread_config(row["thread_id"])

    def before_write(name):
        def record(result):
            value = step_digest(name, scope, result)
            with saver.lock:
                _record_digest(conn, row, epoch, name, value)
            return result

        return RunnableLambda(record)

    # Preserve the compiled adapter and its runtime injection. Append the
    # fence before the node's channel writers see a result.
    for name in NODES:
        node = graph.nodes[name]
        graph.nodes[name] = node.copy({"bound": node.bound | before_write(name)})
    try:
        graph.invoke(graph_input, config, context=scope, durability="sync")
    except (CheckpointInvalid, CheckpointWriteRefused, ContextMismatch, db.DbError, DatabaseDriverError):
        raise
    except Exception:
        return _finish(conn, row, epoch, principal, failure="node_failed", resumed=resumed)
    state, remaining = _snapshot(graph, row, _initial(row))
    if remaining or state.run_status == "running":
        raise CheckpointInvalid()
    return _finish(conn, row, epoch, principal, state=state, resumed=resumed)


def start_run(
    request: RunRequest | Mapping[str, object], deps: WorkflowDeps, principal: RunPrincipal,
    access_check: RunAccessCheck | None, settings: db.DbSettings,
    *, operations_policy: OperationsPolicy | None = None, tracer: Tracer | None = None,
) -> RunStatusView:
    """Register and execute one evaluation using a server-generated identifier."""
    with workflow_attempt(tracer, "start_run") as observer:
        try:
            result = _start_run(request, deps, principal, access_check, settings, operations_policy, observer)
        except RunRefused as error:
            observer.result(reason=error.code)
            raise
        observer.status(result)
        return result


def _start_run(request, deps, principal, access_check, settings, operations_policy, observer):
    _runtime()
    try:
        request = RunRequest.model_validate(request)
        principal = RunPrincipal.model_validate(principal)
    except ValidationError:
        observer.result(reason="invalid_input", lifecycle="failed")
        raise
    full_request = WorkflowInput(run_id=_new_run_id(), **request.model_dump())
    with _without_tracing():
        if not _authorized(access_check, principal, full_request.run_id, "start"):
            raise RunRefused("run_not_found")
        observer.identify(full_request.run_id)
        try:
            conn, saver = _connect(settings)
            with conn:
                approval = _current_approval_list()
                scope = _policy_scope(conn, full_request, deps, operations_policy, approval=approval)
                if observer.enabled:
                    scope.observer = observer
                row = _register(conn, full_request, scope, deps, principal)
                if not _try_lock(conn, row):
                    raise RunRefused("run_busy")
                if not _authorized(access_check, principal, full_request.run_id, "start"):
                    observer.annotate(correlation_ref=None)
                    raise RunRefused("run_not_found")
                epoch = _begin_epoch(conn, row)
                observer.annotate(execution_epoch=epoch)
                try:
                    return _execute(conn, saver, row, scope, principal, epoch, _build_graph(saver),
                                    _initial(row))
                except CheckpointWriteRefused:
                    return _finish(conn, row, epoch, principal, failure="checkpoint_write_refused")
        except (db.DbError, DatabaseDriverError):
            raise RunRefused("db_unavailable") from None
        except CheckpointInvalid:
            raise RunRefused("checkpoint_invalid") from None


def _resume_locked(conn, saver, row, deps, principal, operations_policy, observer=None):
    if observer is None:
        observer = workflow_tracer(None)
    approval = _current_approval_list()
    _recorded_knowledge_permitted(conn, row["run_id"], approval)
    if row["lifecycle"] != "running":
        raise RunRefused("run_terminal")
    if _row_versions(row) != _VERSIONS:
        raise RunRefused("resume_version_incompatible")
    scope = _policy_scope(conn, _request(row), deps, operations_policy, approval=approval, expected=row)
    if observer.enabled:
        scope.observer = observer
    epoch = _begin_epoch(conn, row)
    observer.annotate(execution_epoch=epoch)
    initial = _initial(row)
    recorded = {entry["node"]: entry["digest"] for entry in conn.execute(
        "SELECT node,digest FROM recon.workflow_step_digest WHERE run_id=%s", (row["run_id"],))}
    state = load_state(saver, row["thread_id"])
    graph = _build_graph(saver)
    if state is None:
        # Sync durability saves the input checkpoint before any node can
        # record a digest. A missing thread with digests has lost history.
        if recorded:
            raise CheckpointInvalid()
        graph_input = initial
    else:
        committed = _matches_registration(state, row)
        state, remaining = _snapshot(graph, row, committed)
        count = len(committed.steps)
        if (state.steps[:count] != committed.steps or len(state.steps) > count + 1
                or recorded.keys() - set(NODES[:count + 1])):
            raise CheckpointInvalid()
        with observer.span("rehydrate"):
            rehydrate_scope(state, initial, scope, recorded)
            observer.annotate(nodes_rehydrated=len(state.steps))
        if committed.run_status != "running":
            if remaining or state != committed:
                raise CheckpointInvalid()
            return _finish(conn, row, epoch, principal, state=state, resumed=True)
        if state == committed and not remaining:
            raise CheckpointInvalid()
        graph_input = None
    try:
        return _execute(conn, saver, row, scope, principal, epoch, graph, graph_input, resumed=True)
    except CheckpointWriteRefused:
        return _finish(conn, row, epoch, principal, failure="checkpoint_write_refused", resumed=True)


def resume_run(
    run_id: str, deps: WorkflowDeps, principal: RunPrincipal,
    access_check: RunAccessCheck | None, settings: db.DbSettings,
    *, operations_policy: OperationsPolicy | None = None, tracer: Tracer | None = None,
) -> ResumeOutcome:
    """Reauthorize and recover a run on a new dedicated session."""
    with workflow_attempt(tracer, "resume_run") as observer:
        try:
            outcome = _resume_run(run_id, deps, principal, access_check, settings, operations_policy, observer)
        except RunRefused as error:
            observer.result(reason=error.code)
            raise
        status = outcome.status
        if status is None:
            observer.result(reason=outcome.code)
        else:
            observer.status(status, default_reason=outcome.code)
        return outcome


def _resume_run(run_id, deps, principal, access_check, settings, operations_policy, observer):
    _runtime()
    try:
        principal = RunPrincipal.model_validate(principal)
    except ValidationError:
        observer.result(reason="invalid_input", lifecycle="failed")
        raise
    if not is_safe_ref(run_id):
        return ResumeOutcome("run_not_found")
    with _without_tracing():
        try:
            conn, saver = _connect(settings)
            with conn:
                row = _record(conn, run_id)
                if row is None or principal.actor_ref != row["requested_by"]:
                    return ResumeOutcome("run_not_found")
                allowed = _authorized(access_check, principal, run_id, "resume")
                _audit(conn, row, AuditEvent.RESUME_REQUESTED, principal)
                def refuse(reason, public=None):
                    _audit(conn, row, AuditEvent.RESUME_REFUSED, principal, reason)
                    return ResumeOutcome(public or reason)
                if not allowed:
                    return refuse("permission_denied", "run_not_found")
                observer.identify(row["run_id"])
                try:
                    approval = _current_approval_list()
                    _recorded_knowledge_permitted(conn, run_id, approval)
                except RunRefused as error:
                    return refuse(error.code)
                if row["lifecycle"] == "running" and _row_versions(row) == _VERSIONS:
                    try:
                        _policy_scope(conn, _request(row), deps, operations_policy, approval=approval, knowledge_only=True)
                    except RunRefused as error:
                        if error.code == "knowledge_unapproved":
                            return refuse(error.code)
                if not _try_lock(conn, row):
                    return refuse("run_busy")
                row = _record(conn, run_id)
                if not _authorized(access_check, principal, run_id, "resume"):
                    observer.annotate(correlation_ref=None)
                    return refuse("permission_denied", "run_not_found")
                try:
                    result = _resume_locked(conn, saver, row, deps, principal, operations_policy, observer)
                except RunRefused as error:
                    return refuse(error.code)
                except (CheckpointInvalid, ContextMismatch) as error:
                    return refuse(str(error))
                return ResumeOutcome("resumed", result)
        except (db.DbError, DatabaseDriverError):
            return ResumeOutcome("db_unavailable")


def get_run_status(
    run_id: str, principal: RunPrincipal, access_check: RunAccessCheck | None,
    settings: db.DbSettings,
    *, deps: WorkflowDeps | None = None, operations_policy: OperationsPolicy | None = None,
) -> RunStatusView:
    """Return the authorized summary without locking or writing to the database."""
    _runtime()
    principal = RunPrincipal.model_validate(principal)
    if not is_safe_ref(run_id):
        raise RunRefused("run_not_found")
    with _without_tracing():
        try:
            conn, saver = _connect(settings)
            with conn:
                with conn.transaction():
                    conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                    row = _record(conn, run_id)
                    if row is None or principal.actor_ref != row["requested_by"] or not _authorized(
                        access_check, principal, run_id, "status",
                    ):
                        raise RunRefused("run_not_found")
                    approval = _current_approval_list()
                    _recorded_knowledge_permitted(conn, run_id, approval)
                    running = row["lifecycle"] == "running"
                    if running and _row_versions(row) != _VERSIONS:
                        raise RunRefused("resume_version_incompatible")
                    if deps is None:
                        raise RunRefused("access_policy_unavailable")
                    try:
                        scope = _policy_scope(conn, _request(row), deps, operations_policy, approval=approval,
                                              expected=row if running else None)
                    except ContextMismatch:
                        raise RunRefused("resume_context_mismatch") from None
                    except (RunRefused, db.DbError, DatabaseDriverError):
                        raise
                    except Exception:
                        raise RunRefused("access_policy_unavailable") from None
                    if row["lifecycle"] != "running":
                        return _view(row)
                    try:
                        state = load_state(saver, row["thread_id"])
                        if state is not None:
                            _matches_registration(state, row)
                            refs = {f"kms:{doc.id}@{doc.version}" for doc in scope.kb.docs}
                            if {state.source_ref, state.template_ref} - {None} - refs:
                                raise RunRefused("resume_context_mismatch")
                        elif conn.execute(
                            "SELECT 1 FROM recon.workflow_step_digest WHERE run_id=%s LIMIT 1", (run_id,),
                        ).fetchone() is not None:
                            raise CheckpointInvalid()
                    except CheckpointInvalid:
                        return _view(row, reason="checkpoint_invalid")
                    return _view(row, state)
        except (db.DbError, DatabaseDriverError):
            raise RunRefused("db_unavailable") from None
