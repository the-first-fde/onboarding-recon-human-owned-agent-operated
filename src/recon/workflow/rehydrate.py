"""Replay completed handlers to rebuild a run's temporary context."""
from langgraph.runtime import Runtime

from recon.workflow import nodes
from recon.workflow.checkpoint import NODES, CheckpointInvalid
from recon.workflow.digests import step_digest
from recon.workflow.state import WorkflowState


class ContextMismatch(ValueError):
    def __init__(self):
        super().__init__("resume_context_mismatch")


def rehydrate_scope(state, initial, scope, recorded):
    """Reuse node adapters but verify their effects before the graph may advance."""
    completed = [step.node for step in state.steps]
    count = len(completed)
    next_nodes = NODES[count:count + 1] if state.run_status == "running" else ()
    if (tuple(completed) != NODES[:count]
            or set(completed) - recorded.keys()
            or recorded.keys() - set(completed) - set(next_nodes)):
        raise CheckpointInvalid()
    current = initial
    try:
        for name in completed:
            result = getattr(nodes, name)(current, Runtime(context=scope))
            if step_digest(name, scope, result) != recorded[name]:
                raise ContextMismatch()
            fields = current.model_dump() | result
            fields["steps"] = current.steps + tuple(result["steps"])
            current = WorkflowState.model_validate(fields)
        if current != state:
            raise ContextMismatch()
    except Exception:
        raise ContextMismatch() from None
    return scope
