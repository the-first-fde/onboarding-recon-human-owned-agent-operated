"""Validate the complete persistence boundary for the pinned LangGraph saver."""
from __future__ import annotations

import re
from datetime import datetime
from typing import get_args
from uuid import UUID

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Interrupt
from psycopg import Error as DatabaseDriverError
from psycopg.rows import dict_row

from recon.access import is_safe_ref
from recon.workflow.state import (
    Analysis, COMPLETED_REASONS, FAILED_REASONS, NodeName, RunStatus, StepResult,
    WorkflowMode, WorkflowState,
)

GRAPH_VERSION = "workflow.v1"
STATE_SCHEMA_VERSION = "workflow-state.v1"
NODES = get_args(NodeName)
_CHANNELS = frozenset(WorkflowState.model_fields) | {
    "__start__", "__error__", "__interrupt__", "__resume__", "branch:to:review",
    *(f"branch:to:{node}" for node in NODES),
}
_TASKS = {*NODES, "__start__", "review"}
# LangGraph records the channel versions at resume in this reserved entry.
_VERSION_READERS = _TASKS | {"__input__", "__interrupt__"}
_VERSION = re.compile(r"[0-9]{32}\.([0-9][0-9.e-]{15,22})")
_HEX32 = re.compile(r"[0-9a-f]{32}")
_ROUND_REF = re.compile(r"round-[0-9a-f]{32}")
_NULL_TASK_ID = "00000000-0000-0000-0000-000000000000"
# Malformed JSON/blob shapes and state validation failures are checkpoint errors.
CHECKPOINT_DATA_ERRORS = (AttributeError, IndexError, KeyError, TypeError, ValueError)


class CheckpointWriteRefused(ValueError):
    def __init__(self):
        super().__init__("checkpoint_write_refused")


class CheckpointInvalid(ValueError):
    def __init__(self):
        super().__init__("checkpoint_invalid")


def _require(condition):
    if not condition:
        raise CheckpointWriteRefused()


def is_round_ref(value):
    return type(value) is str and _ROUND_REF.fullmatch(value) is not None and is_safe_ref(value)


def _review_payload(value, *, resume=False):
    _require(type(value) is dict and value.keys() == (
        {"round_ref", "decision"} if resume else {"round_ref"}
    ) and is_round_ref(value["round_ref"]))
    if resume:
        _require(type(value["decision"]) is str and value["decision"] in {"approve", "reject"})


def _interrupts(values):
    _require(type(values) in (list, tuple) and bool(values))
    for item in values:
        _require(type(item) is Interrupt and type(item.id) is str and _HEX32.fullmatch(item.id))
        _review_payload(item.value)


def _write_channel(task_id, name, value):
    # LangGraph stores its per-task resume history as a list. A global resume
    # command and a checkpoint channel carry the single decision object.
    if name == "__resume__" and task_id != _NULL_TASK_ID and type(value) is list:
        _require(bool(value))
        for decision in value:
            _review_payload(decision, resume=True)
    else:
        _channel(name, value)


def _uuid(value):
    if not isinstance(value, str) or len(value) != 36:
        return False
    try:
        return str(UUID(value)) == value
    except ValueError:
        return False


def _safe_string(value):
    if is_safe_ref(value):
        return True
    if len(value) > 128:
        return False
    try:
        if value.startswith("kms:"):
            WorkflowState._safe_kms_ref(value)
        else:
            WorkflowState._sorted_ids((value,))
    except ValueError:
        return False
    return True


def _normalized(value, depth=0):
    _require(depth < 32)
    if value is None or type(value) in (bool, int):
        return value
    if isinstance(value, WorkflowMode):
        return value.value
    if type(value) is str:
        _require(_safe_string(value))
        return value
    if type(value) is datetime:
        _require(value.utcoffset() is not None)
        return value
    if isinstance(value, Exception):
        return "node_failed"
    if type(value) in (StepResult, WorkflowState):
        return _normalized(type(value).model_validate(value).model_dump(), depth + 1)
    if type(value) in (list, tuple):
        return [_normalized(item, depth + 1) for item in value]
    if type(value) is dict:
        _require(all(type(key) is str and _safe_string(key) for key in value))
        return {key: _normalized(item, depth + 1) for key, item in value.items()}
    raise CheckpointWriteRefused()


class SafeSerializer:
    def __init__(self):
        self._serde = JsonPlusSerializer(allowed_msgpack_modules=None, pickle_fallback=False)

    def with_msgpack_allowlist(self, *args, **kwargs):
        return self

    def dumps_typed(self, value):
        try:
            return self._serde.dumps_typed(_normalized(value))
        except Exception:
            raise CheckpointWriteRefused() from None

    def loads_typed(self, data):
        try:
            encoding, payload = data
            if encoding == "recon-interrupts":
                values = _normalized(self._serde.loads_typed(("msgpack", payload)))
                _require(type(values) is list)
                for value in values:
                    _require(type(value) is dict and set(value) == {"id", "value"}
                             and _HEX32.fullmatch(value["id"]))
                interrupts = tuple(Interrupt(**value) for value in values)
                _interrupts(interrupts)
                return interrupts
            _require(encoding in {"null", "msgpack"})
            return _normalized(self._serde.loads_typed(data))
        except Exception:
            raise CheckpointInvalid() from None


def thread_config(thread_id: str):
    return {"configurable": {"thread_id": thread_id}}


def _storage_config(config):
    configurable = config["configurable"]
    _require(_uuid(configurable["thread_id"]) and configurable.get("checkpoint_ns") == "")
    checkpoint_id = configurable.get("checkpoint_id")
    _require(checkpoint_id is None or _uuid(checkpoint_id))
    # LangChain copies thread_id into its internal metadata even with a clean input config.
    # Drop that copy and refuse all other metadata before the library reaches SQL.
    _require(dict(config.get("metadata") or {}) in ({}, {"thread_id": configurable["thread_id"]})
             and not config.get("tags") and not config.get("callbacks") and all(
        key in {"thread_id", "checkpoint_id", "checkpoint_ns"} or key.startswith("__pregel_")
        for key in configurable
    ))
    return {"configurable": {key: configurable[key] for key in
                             ("thread_id", "checkpoint_ns", "checkpoint_id") if key in configurable}}


def _is_channel_version(value):
    match = _VERSION.fullmatch(value) if type(value) is str else None
    if match is None:
        return False
    suffix = match[1]
    try:
        fraction = float(suffix)
    except ValueError:
        return False
    # Match PostgresSaver.get_next_version, including zero padding for short floats.
    return 0 <= fraction < 1 and f"{fraction:016}" == suffix


def _versions(versions):
    _require(type(versions) is dict and all(
        key in _CHANNELS and _is_channel_version(value)
        for key, value in versions.items()
    ))


def _channel(name, value):
    _require(name in _CHANNELS)
    if name == "__interrupt__":
        _interrupts(value)
        return
    if name == "__resume__":
        _review_payload(value, resume=True)
        return
    _normalized(value)
    if name == "__start__":
        WorkflowState.model_validate(value)
    elif name == "steps":
        _require(type(value) in (list, tuple))
        for step in value:
            StepResult.model_validate(step)
    elif name == "proposal_ids":
        _require(type(value) in (list, tuple))
        WorkflowState._sorted_ids(tuple(value))
    elif name in {"source_ref", "template_ref"}:
        WorkflowState._safe_kms_ref(value)
    elif name in {"run_id", "signal_ref", "rules_version", "knowledge_version", "prompt_version"}:
        _require(value is None or is_safe_ref(value))
    elif name == "as_of":
        _require(value is None or type(value) is datetime)
    elif name == "mode":
        _require(value is None or value == "evaluation")
    elif name == "run_status":
        _require(value in get_args(RunStatus))
    elif name == "analysis":
        _require(value is None or value in get_args(Analysis))
    elif name == "reason":
        _require(value is None or value in COMPLETED_REASONS or value in FAILED_REASONS)
    elif name in {"draft_attempts", "draft_valid", "draft_rejected"}:
        _require(type(value) is int and value >= 0)
    elif name.startswith("branch:to:"):
        _require(value is None)
    elif name == "__error__":
        _require(value == "node_failed")


def _checkpoint(checkpoint, metadata, new_versions):
    _require(set(metadata) == {"source", "step", "parents"} and
             metadata["source"] in {"input", "loop"} and type(metadata["step"]) is int
             and metadata["parents"] == {})
    _require(set(checkpoint) == {"v", "ts", "id", "channel_values", "channel_versions",
                                "versions_seen", "updated_channels"})
    _require(checkpoint["v"] == 4 and _uuid(checkpoint["id"]))
    stamp = datetime.fromisoformat(checkpoint["ts"])
    _require(stamp.utcoffset() is not None and len(checkpoint["ts"]) <= 40)
    _versions(checkpoint["channel_versions"])
    _versions(new_versions)
    for node, versions in checkpoint["versions_seen"].items():
        _require(node in _VERSION_READERS)
        _versions(versions)
    _require(checkpoint["updated_channels"] is None or all(
        name in _CHANNELS for name in checkpoint["updated_channels"]))
    for name, value in checkpoint["channel_values"].items():
        _channel(name, value)


class SafePostgresSaver(PostgresSaver):
    def __init__(self, conn):
        super().__init__(conn, serde=SafeSerializer())

    def put(self, config, checkpoint, metadata, new_versions):
        try:
            config = _storage_config(config)
            _checkpoint(checkpoint, metadata, new_versions)
        except Exception:
            raise CheckpointWriteRefused() from None
        return super().put(config, checkpoint, metadata, new_versions)

    def put_writes(self, config, writes, task_id, task_path=""):
        try:
            config = _storage_config(config)
            _require(_uuid(task_id) and (task_path == "" or any(
                task_path == f"~__pregel_pull, {node}" for node in _TASKS)))
            writes = [(name, "node_failed" if name == "__error__" else value)
                      for name, value in writes]
            for name, value in writes:
                _write_channel(task_id, name, value)
        except Exception:
            raise CheckpointWriteRefused() from None
        return super().put_writes(config, writes, task_id, task_path)

    def _dump_writes(self, thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, writes):
        for name, value in writes:
            _write_channel(task_id, name, value)
        regular = super()._dump_writes(
            thread_id, checkpoint_ns, checkpoint_id, task_id, task_path,
            [(name, [] if name == "__interrupt__" else value) for name, value in writes],
        )
        rows = []
        for row, (name, value) in zip(regular, writes, strict=True):
            if name == "__interrupt__":
                _, payload = self.serde.dumps_typed([
                    {"id": item.id, "value": item.value} for item in value])
                rows.append((*row[:-2], "recon-interrupts", payload))
            else:
                rows.append(row)
        return rows

    def get_tuple(self, config):
        try:
            saved = super().get_tuple(config)
            if saved is None:
                return None
            _checkpoint(saved.checkpoint, saved.metadata, {})
            for task_id, name, value in saved.pending_writes or ():
                _require(_uuid(task_id))
                _write_channel(task_id, name, value)
            expected = config["configurable"]["thread_id"]
            stored_config = saved.config["configurable"]
            _require(stored_config["thread_id"] == expected and stored_config["checkpoint_ns"] == ""
                     and stored_config["checkpoint_id"] == saved.checkpoint["id"])
        except CHECKPOINT_DATA_ERRORS:
            raise CheckpointInvalid() from None
        return saved


def open_checkpointer(conn):
    conn.row_factory = dict_row
    conn.prepare_threshold = 0
    return SafePostgresSaver(conn)


def load_state(saver, thread_id):
    try:
        saved = saver.get_tuple(thread_config(thread_id))
        if saved is None:
            return None
        channels = saved.checkpoint["channel_values"]
        if set(channels) == {"__start__"}:
            return WorkflowState.model_validate(channels["__start__"])
        return WorkflowState.model_validate({key: value for key, value in channels.items()
                                             if key in WorkflowState.model_fields})
    except CHECKPOINT_DATA_ERRORS:
        raise CheckpointInvalid() from None
