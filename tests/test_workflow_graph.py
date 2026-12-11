import hashlib
import json
import socket
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest
from langchain_core.tracers.context import tracing_v2_callback_var
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langsmith import tracing_context, utils as langsmith_utils
from langsmith.client import Client as LangSmithClient

from recon import drafter, freshness, proposals
from recon.access import AccessPolicy, KnowledgePolicyError
from recon.knowledge import KnowledgeBase, KnowledgeDoc
from recon.models import Case, Event
from recon.output import Decision
from recon.reflection import reflect
from recon.snapshot import CollectionReport, SourceOutcome
from recon.workflow import graph
from recon.workflow import scope as scope_module
from recon.workflow.scope import WorkflowDeps, open_scope
from recon.workflow.state import WorkflowInput, WorkflowState


AS_OF = datetime(2026, 2, 10, 1, tzinfo=timezone.utc)
REQUEST = dict(run_id="workflow-run", signal_ref="announcement", mode="evaluation", as_of=AS_OF)
MARKERS = ("PRIVATE EVENT TITLE", "PRIVATE EVENT BODY", "PRIVATE ACTOR", "PRIVATE CASE NAME",
           "PRIVATE CASE ID", "PRIVATE PROPOSAL TEXT", "PRIVATE DECISION NOTE", "PRIVATE DECIDER")


class SyntheticCollector:
    def __init__(self, events, *, status="ok", ignore_cutoff=False):
        self.records = events
        self.status = status
        self.ignore_cutoff = ignore_cutoff
        self.cutoffs = []

    def report(self, as_of):
        return CollectionReport(as_of, tuple(SourceOutcome(f"{c}:{k}", self.status, as_of)
                                             for c, k in policy().allowed))

    def cases(self, as_of):
        return [Case(case_id=MARKERS[4], name=MARKERS[3], confirmed_on=date(2026, 1, 1),
                     start_on=date(2026, 2, 1), career=False, laptop=False,
                     first_office_day=date(2026, 2, 1), leader="Synthetic Lead")]

    def events(self, case, since, until):
        self.cutoffs.append(until)
        return [event for event in self.records if self.ignore_cutoff or since < event.ts <= until]


def policy():
    return AccessPolicy(frozenset({("gmail", "received"), ("calendar", "event_created")}))


def event(**changes):
    return Event(**(dict(ref="announcement", channel="gmail", kind="received", ts=AS_OF,
                         title=MARKERS[0], text=MARKERS[1], actor=MARKERS[2]) | changes))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("external network is forbidden")
    monkeypatch.setattr(socket.socket, "connect", forbid)
    monkeypatch.setattr(socket.socket, "connect_ex", forbid)
    monkeypatch.setattr(socket, "create_connection", forbid)
    monkeypatch.setattr(socket, "getaddrinfo", forbid)
    monkeypatch.setattr(LangSmithClient, "__init__", forbid)
    monkeypatch.setenv("RECON_DRAFT_MODEL", "workflow-fixture-model")


@pytest.fixture
def deps(tmp_path, monkeypatch):
    monkeypatch.setattr(scope_module, "SUPPORTED_SOURCE_COLLECTORS",
                        scope_module.SUPPORTED_SOURCE_COLLECTORS | {SyntheticCollector})
    def make(item="ON-57", records=None, *, template_scope="llm_allowed"):
        def doc(id, kind, start, body, ids=(), access="llm_allowed"):
            return KnowledgeDoc(id=id, kind=kind, version="v1", title="Synthetic",
                                effective_from=start, path=tmp_path / (id + ".md"), body=body,
                                source="synthetic/fixture", item_ids=ids, access_scope=access,
                                observed_at=AS_OF - timedelta(days=1), observed_basis="manifest",
                                observed_kind="observed", observed_precision="second")
        template = doc("onboarding-checklist", "template", date(2026, 1, 1),
                       f"## Synthetic section\n| ID | 항목 | 담당 |\n| --- | --- | --- |\n"
                       f"| {item} | Old setup | HR |\n", (item,), template_scope)
        source = doc("sample-policy", "policy", AS_OF.date(),
                     "Synthetic changes require PRIVATE PROPOSAL TEXT.")
        return WorkflowDeps(collector=SyntheticCollector([event()] if records is None else records),
                            kb=KnowledgeBase((template, source)), rules={}, rules_version="rules-v1",
                            policy=policy(), decisions={},
                            llm_cache_dir=tmp_path / "data" / "mock" / "llm_cache")
    return make


def candidate(item="ON-57"):
    return dict(item_id=item, section=None, op="modify", proposed=MARKERS[5],
                check=dict(method="field_contains", item_id=item, expect_present=None, keywords=[],
                           fields={"항목": MARKERS[5]}, version=None, text=None),
                quote=MARKERS[5])


def seed_cache(deps, response):
    source = deps.kb.get("sample-policy")[0]
    template = deps.kb.get("onboarding-checklist")[0]
    system, user = drafter.build_draft_context(source, template, as_of=AS_OF)
    model = "workflow-fixture-model"
    payload = json.dumps([model, drafter.PROMPT_VERSION, system, user], ensure_ascii=False)
    key = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    deps.llm_cache_dir.mkdir(parents=True)
    path = deps.llm_cache_dir / f"{key}.json"
    path.write_text(json.dumps(dict(model=model, prompt_version=drafter.PROMPT_VERSION,
                                    response=response)), encoding="utf-8", newline="\n")
    return path


@pytest.mark.parametrize("change", [
    {"run_id": "PRIVATE BAD RUN"}, {"signal_ref": "PRIVATE BAD REF"},
    {"as_of": AS_OF.replace(tzinfo=None)}, {"mode": "operation"},
])
def test_ac01_invalid_input_never_opens_scope(deps, monkeypatch, caplog, change):
    monkeypatch.setattr(graph, "open_scope", lambda *args: pytest.fail("scope opened"))
    result = graph.run_signal(REQUEST | change, deps())
    assert (result.state.run_status, result.state.reason, result.state.steps) == ("failed", "invalid_input", ())
    assert result.state.run_id is result.state.signal_ref is None
    assert "PRIVATE BAD" not in repr(result) + caplog.text


@pytest.mark.parametrize("records,reason", [
    ([], "signal_not_collected"),
    ([event(ts=AS_OF + timedelta(days=1))], "signal_not_collected"),
    ([event(channel="calendar", kind="event_created")], "not_signal_kind"),
    ([event(ts=AS_OF - timedelta(days=1))], "no_linked_knowledge"),
    ([event(), event(ref="other-announcement")], "signal_ambiguous"),
])
def test_ac06_signal_branches(deps, records, reason):
    result = graph.run_signal(REQUEST, deps(records=records))
    assert result.state.reason == reason
    assert [step.node for step in result.state.steps] == ["collect", "classify_signal"]


def test_ac06_defensive_future_filter_passes_complete_visible_set(deps, monkeypatch):
    current = deps(records=[event(ts=AS_OF + timedelta(days=1)), event(ref="visible")])
    current.collector.ignore_cutoff = True
    original = freshness.detect_signals
    observed = []
    def capture(events, kb, as_of):
        observed.extend(event.ref for event in events)
        return original(events, kb, as_of)
    monkeypatch.setattr(freshness, "detect_signals", capture)
    assert graph.run_signal(REQUEST, current).state.reason == "signal_not_observed"
    assert observed == ["visible"]


@pytest.mark.parametrize("status,reason", [("collection_failed", "collection_failed"), ("access_denied", "access_denied")])
def test_ac08_collection_failure_stops(deps, status, reason):
    current = deps()
    current.collector.status = status
    state = graph.run_signal(REQUEST, current).state
    assert state.run_status == "failed" and state.reason == reason
    assert [step.node for step in state.steps] == ["collect"]


def test_ac08_collection_report_boundary_keeps_existing_code(deps, monkeypatch):
    current = deps()
    def refuse(*args):
        raise KnowledgePolicyError("replay_assumption_not_allowed", "PRIVATE EXCEPTION")
    monkeypatch.setattr(current.collector, "report", refuse)
    assert graph.run_signal(REQUEST, current).state.reason == "collection_failed"


@pytest.mark.parametrize("response,reason", [
    (None, "draft_cache_miss"), ("malformed", "draft_cache_miss"),
    ('{"drafts":[]}', "draft_empty"), ('{"drafts":[{"op":"invalid"}]}', "draft_rejected_only"),
])
def test_ac07_ac11_zero_drafts_read_only(deps, monkeypatch, response, reason):
    current = deps()
    if response is not None:
        seed_cache(current, response)
    before = {file.name: file.read_bytes() for file in current.llm_cache_dir.glob("*")}
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    original = drafter.CachedClient.complete
    calls = []
    def inspect(client, system, user):
        assert client.inner is None
        assert not langsmith_utils.tracing_is_enabled()
        calls.append(client)
        return original(client, system, user)
    monkeypatch.setattr(drafter.CachedClient, "complete", inspect)
    result = graph.run_signal(REQUEST, current)
    assert result.state.reason == reason
    assert [step.node for step in result.state.steps][-1] == "draft"
    assert len(calls) == 1
    assert {file.name: file.read_bytes() for file in current.llm_cache_dir.glob("*")} == before
    assert current.llm_cache_dir.exists() == (response is not None)


def test_ac13_unsupported_prompt_bypasses_cache(deps, monkeypatch):
    monkeypatch.setattr(drafter.CachedClient, "complete", lambda *args: pytest.fail("cache called"))
    state = graph.run_signal(REQUEST, deps("ON-100")).state
    assert (state.reason, state.analysis, state.draft_attempts) == ("unsupported_prompt_item_id", "unsupported", 0)


@pytest.mark.parametrize("item,decision", [("ON-57", False), ("ON-99", True)])
def test_ac04_ac05_ac07_real_saved_response_matches_old_path(deps, item, decision):
    current = deps(item)
    path = seed_cache(current, json.dumps({"drafts": [candidate(item), {"op": "invalid"}]}, ensure_ascii=False))
    content = path.read_bytes()
    link, = freshness.detect_signals(current.collector.records, current.kb, AS_OF)
    case = current.collector.cases(AS_OF)
    expected = proposals._new_proposals(link, current.kb, case, current.rules, AS_OF,
                                         drafter.Drafter(drafter.CachedClient(None, current.llm_cache_dir)))
    assert len(expected) == 1
    if decision:
        key = expected[0].proposal_id
        current = replace(current, decisions={key: Decision(proposal_id=key, decision="반영하지 않음",
                            at=AS_OF, by=MARKERS[-1], note=MARKERS[-2], ref="synthetic-decision")})
    result = graph.run_signal(REQUEST, current)
    assert result.state.reason == "proposals_ready"
    assert result.state.draft_valid == result.state.draft_rejected == 1
    assert result.proposals == tuple(reflect(proposal, current.kb, case, current.rules, AS_OF,
                                            current.decisions) for proposal in expected)
    assert path.read_bytes() == content


def test_ac12_future_knowledge_is_hidden_and_cutoff_is_kst(deps):
    current = deps()
    template, source = current.kb.docs
    current = replace(current, kb=KnowledgeBase((template, source.model_copy(
        update={"observed_at": AS_OF + timedelta(seconds=1)}))))
    assert graph.run_signal(REQUEST, current).state.reason == "no_linked_knowledge"
    assert current.collector.cutoffs[0].isoformat() == "2026-02-10T10:00:00+09:00"


def test_ac02_ac15_real_invoke_stream_and_checkpoint(deps):
    current = deps()
    seed_cache(current, json.dumps({"drafts": [candidate()]}, ensure_ascii=False))
    key = "onboarding-checklist@sample-policy@v1/ON-57/modify"
    current = replace(current, decisions={key: Decision(proposal_id=key, decision="반영하지 않음",
                        at=AS_OF, by=MARKERS[-1], note=MARKERS[-2], ref="synthetic-decision")})
    request = WorkflowInput(**REQUEST)
    initial = WorkflowState(**REQUEST, rules_version=current.rules_version)
    saver = InMemorySaver()
    compiled = graph._build_graph(checkpointer=saver)
    assert type(compiled) is CompiledStateGraph
    config = {"configurable": {"thread_id": "workflow-stream"}}
    scope = open_scope(request, current)
    config2 = {"configurable": {"thread_id": "workflow-invoke"}}
    with tracing_context(enabled=False, parent=False):
        updates = list(compiled.stream(initial, config, context=scope, stream_mode="updates"))
        result = compiled.invoke(initial, config2, context=open_scope(request, current))
    assert [next(iter(update)) for update in updates] == [
        "collect", "classify_signal", "select_template", "draft", "judge_rules", "verify_reflection",
    ]
    assert WorkflowState.model_validate(result).proposal_ids == (key,)
    snapshots = list(saver.list(config)) + list(saver.list(config2))
    assert snapshots
    for update in updates:
        assert set(next(iter(update.values()))) <= set(WorkflowState.model_fields)
    combined = repr((updates, snapshots, saver.storage, saver.writes, saver.blobs))
    for marker in (*MARKERS, "RunScope", "WorkflowDeps", "CachedClient", "SyntheticCollector"):
        assert marker not in combined


def test_ac11_graph_context_has_no_client_or_drafter(deps, monkeypatch):
    current = deps()
    scopes = []

    def capture(*args):
        scope = open_scope(*args)
        scopes.append(scope)
        return scope

    monkeypatch.setattr(graph, "open_scope", capture)
    assert graph.run_signal(REQUEST, current).state.reason == "draft_cache_miss"
    scope, = scopes
    assert scope.llm_cache_dir == current.llm_cache_dir
    assert not {"client", "drafter"}.intersection(vars(scope))
    assert not any(isinstance(value, (drafter.CachedClient, drafter.Drafter)) for value in vars(scope).values())


def test_ac11_invalid_cache_configuration_retains_dependency_failure_code(deps, tmp_path):
    current = replace(deps(), llm_cache_dir=tmp_path / "invalid-cache")
    state = graph.run_signal(REQUEST, current).state
    assert (state.run_status, state.reason, state.steps[-1].node) == ("failed", "dependency_failed", "draft")


def test_ac11_ambient_langchain_tracer_is_disabled(deps, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    token = tracing_v2_callback_var.set(object())
    try:
        assert graph.run_signal(REQUEST, deps()).state.reason == "draft_cache_miss"
        assert tracing_v2_callback_var.get() is not None
    finally:
        tracing_v2_callback_var.reset(token)


@pytest.mark.parametrize("timestamp", [
    "9999-12-31T23:59:59+00:00",
    "0001-01-01T00:00:00+14:00",
])
def test_pr72_r3_out_of_range_kst_is_invalid_without_node_execution(deps, monkeypatch, caplog, timestamp):
    monkeypatch.setattr(graph, "_build_graph", lambda: pytest.fail("graph must not execute"))
    result = graph.run_signal(REQUEST | {"as_of": timestamp}, deps())
    assert (result.state.run_status, result.state.reason, result.state.steps) == ("failed", "invalid_input", ())
    assert timestamp not in repr(result) + caplog.text


@pytest.mark.parametrize("scenario,reason", [
    ("unlinked", "no_linked_knowledge"),
    ("ambiguous", "signal_ambiguous"),
    ("missing_template", "template_not_effective"),
    ("denied_template", "template_access_denied"),
])
def test_pr72_r4_knowledge_version_survives_early_termination(deps, scenario, reason):
    records = [event(ts=AS_OF - timedelta(days=1))] if scenario == "unlinked" else [event()]
    if scenario == "ambiguous":
        records.append(event(ref="other-announcement"))
    current = deps(records=records, template_scope="code_only" if scenario == "denied_template" else "llm_allowed")
    if scenario == "missing_template":
        current = replace(current, kb=KnowledgeBase((current.kb.docs[1],)))
    editions = sorted((doc.id, doc.version) for doc in current.kb.observable(AS_OF).docs)
    digest = hashlib.sha256(json.dumps(editions, ensure_ascii=False).encode("utf-8")).hexdigest()
    state = graph.run_signal(REQUEST, current).state
    assert state.reason == reason
    assert state.knowledge_version == f"sha256:{digest}"
