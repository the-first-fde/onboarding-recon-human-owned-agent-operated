"""Metadata-only tracing; no external transport."""
import json
import os

import pytest

from recon.tracing import CountingClient, LangSmithTracer, NullTracer, make_tracer


from eval.equivalence_trace import Receiver


@pytest.fixture
def coarse_trace_clock(monkeypatch):
    from datetime import datetime, timezone
    from itertools import product
    from uuid import UUID
    from recon import tracing

    instant = datetime(2026, 12, 14, 12, 34, 56, 678100, tzinfo=timezone.utc)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz):
            return instant.astimezone(tz)

    # Descending UUIDs would reverse sibling spans if their timestamps tied.
    ids = (
        UUID(f"{''.join(prefix)}aaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
        for prefix in product("fedcba", repeat=4)
    )
    monkeypatch.setattr(tracing, "datetime", FixedDatetime)
    monkeypatch.setattr(tracing, "uuid4", lambda: next(ids))
    return instant


def test_opt_in_and_missing_key_never_construct(monkeypatch):
    def forbidden(**kwargs):
        pytest.fail('must not construct client')
    monkeypatch.setenv('LANGSMITH_API_KEY', 'synthetic-key')
    assert isinstance(make_tracer('none', client_factory=forbidden), NullTracer)
    monkeypatch.delenv('LANGSMITH_API_KEY')
    assert isinstance(make_tracer('langsmith', client_factory=forbidden), NullTracer)


def test_tree_filters_steps_errors_and_metadata(monkeypatch, caplog):
    monkeypatch.setenv('LANGSMITH_API_KEY', 'synthetic-key')
    monkeypatch.setenv('LANGSMITH_TRACING', 'true')
    before = dict(os.environ)
    client = Receiver()
    tracer = make_tracer('langsmith', client_factory=lambda **kw: client)
    with tracer.span('freshness'):
        tracer.count_call()
        with tracer.span('freshness'):
            tracer.fail('draft_incomplete')
        with tracer.span('PRIVATE PROMPT'):
            tracer.fail('PRIVATE ERROR')
    tracer.close()
    tracer.close()
    assert os.environ == before
    assert client.closed
    assert len(client.runs) == 3
    root = next(r for r in client.runs if r['name'] == 'run')
    assert root['outputs']['calls'] == 1
    assert root['outputs']['error_code'] == 'draft_incomplete'
    for run in client.runs:
        assert set(run) == {'id', 'name', 'run_type', 'inputs', 'outputs', 'parent_run_id', 'trace_id', 'project_name', 'start_time', 'end_time', 'dotted_order', 'error'}
        assert run['inputs'] == {}
        allowed = {'elapsed_ms', 'calls', 'completion_attempts', 'anthropic_requests', 'error_code'}
        if run['name'] == 'run':
            allowed |= {'input_tokens', 'output_tokens', 'usage_status'}
        assert set(run['outputs']) == allowed
        assert run['outputs']['calls'] == run['outputs']['completion_attempts']
        assert run['outputs']['anthropic_requests'] == 0
        assert run['trace_id'] == root['id']
    payload = json.dumps(client.runs, default=str) + caplog.text
    for secret in ('PRIVATE PROMPT', 'PRIVATE ERROR', 'synthetic-key'):
        assert secret not in payload


@pytest.mark.parametrize('where', ['construct', 'send', 'close'])
def test_tracing_errors_never_replace_business_exception(monkeypatch, caplog, where):
    monkeypatch.setenv('LANGSMITH_API_KEY', 'synthetic-key')
    class Broken(Receiver):
        def create_run(self, **payload):
            if where == 'send':
                raise RuntimeError('SECRET EXCEPTION')
        def close(self):
            if where == 'close':
                raise RuntimeError('SECRET EXCEPTION')
    def factory(**kw):
        if where == 'construct':
            raise RuntimeError('SECRET EXCEPTION')
        return Broken()
    caplog.set_level('DEBUG', logger='recon.tracing')
    tracer = make_tracer('langsmith', client_factory=factory)
    error = ValueError('BUSINESS ERROR')
    with pytest.raises(ValueError) as caught:
        with tracer.span('freshness'):
            raise error
    tracer.close()
    assert caught.value is error
    assert 'trace_send_failed RuntimeError' in caplog.text
    assert 'SECRET EXCEPTION' not in caplog.text


def test_counting_client_counts_failed_attempts_without_retaining_content():
    class Inner:
        model = 'synthetic'
        def complete(self, system, user):
            raise ValueError('PRIVATE')
    tracer = LangSmithTracer(Receiver)
    client = CountingClient(Inner(), tracer)
    with pytest.raises(ValueError):
        client.complete('PROMPT', 'BODY')
    assert client.model == 'synthetic'
    assert tracer.calls == 1
    assert set(vars(client)) == {'inner', 'tracer'}


def test_constructor_options_disable_sdk_enrichment(monkeypatch):
    monkeypatch.setenv('LANGSMITH_API_KEY', 'synthetic-key')
    options = []
    def factory(**kwargs):
        options.append(kwargs)
        return Receiver()
    make_tracer('langsmith', client_factory=factory).close()
    assert options == [dict(api_key='synthetic-key',
        api_urls={'https://api.smith.langchain.com': 'synthetic-key'},
        auto_batch_tracing=False, timeout_ms=1000, hide_inputs=True, hide_outputs=False,
        hide_metadata=True, omit_traced_runtime_info=True, tracing_mode='langsmith',
        tracing_sampling_rate=1.0, workspace_id='')]


def test_no_optional_dependency_is_safe(monkeypatch):
    import builtins
    original = builtins.__import__
    def blocked(name, *args, **kwargs):
        if name == 'langsmith' or name.startswith('langsmith.'):
            raise ModuleNotFoundError('synthetic unavailable')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', blocked)
    monkeypatch.setenv('LANGSMITH_API_KEY', 'synthetic-key')
    assert isinstance(make_tracer('langsmith'), NullTracer)


def test_finalized_utc_times_and_dotted_order(coarse_trace_clock):
    from datetime import timedelta
    from recon import tracing
    client = Receiver()
    before = coarse_trace_clock
    tracer = make_tracer('langsmith', client_factory=lambda **kw: client,
                         environ={'LANGSMITH_API_KEY': 'synthetic-key'})
    with tracer.span('freshness'):
        tracer.fail('draft_incomplete')
    tracer.close()
    after = before + timedelta(microseconds=3)
    root, child = client.runs
    assert tracing.STEPS == {'run', 'freshness'}
    for run in client.runs:
        assert before <= run['start_time'] <= run['end_time'] <= after
        assert run['start_time'].utcoffset().total_seconds() == 0
        suffix = run['start_time'].strftime('%Y%m%dT%H%M%S%fZ') + run['id']
        assert run['dotted_order'].endswith(suffix)
        assert run['error'] == run['outputs']['error_code'] == 'draft_incomplete'
    assert child['dotted_order'].startswith(root['dotted_order'] + '.')
    assert root['start_time'] <= child['start_time'] <= child['end_time'] <= root['end_time']


def test_freshness_siblings_keep_execution_order_on_coarse_clock(coarse_trace_clock):
    from datetime import timedelta

    receiver = Receiver()
    tracer = LangSmithTracer(receiver.factory)
    with tracer.span("freshness"):
        tracer.count_call()
    with tracer.span("freshness"):
        tracer.count_api_request()
    tracer.close()

    assert not tracer.payload_rejected
    root, first, second = receiver.runs
    assert [span["name"] for span in receiver.runs] == ["run", "freshness", "freshness"]
    assert [span["outputs"]["calls"] for span in (first, second)] == [1, 0]
    assert first["id"] > second["id"]
    assert first["dotted_order"] < second["dotted_order"]
    assert [root["start_time"], first["start_time"], first["end_time"],
            second["start_time"], second["end_time"], root["end_time"]] == [
        coarse_trace_clock + timedelta(microseconds=offset) for offset in range(6)
    ]


def test_make_tracer_catches_environment_errors():
    class BrokenEnvironment:
        def get(self, *args):
            raise RuntimeError('PRIVATE CONFIGURATION')
    assert isinstance(make_tracer('langsmith', environ=BrokenEnvironment()), NullTracer)


def test_error_codes_stay_in_sync():
    import ast
    import inspect
    from recon import notion_live, tracing
    tree = ast.parse(inspect.getsource(notion_live))
    codes = {node.args[0].value for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
             and node.func.id == 'LiveRunError' and node.args
             and isinstance(node.args[0], ast.Constant)}
    assert tracing.ERRORS == codes


@pytest.mark.parametrize('boundary', ['collector', 'run_live'])
def test_script_general_failure_records_engine_failed_and_closes(monkeypatch, tmp_path, boundary):
    from scripts import run_notion_freshness as script
    client = Receiver()
    tracer = LangSmithTracer(lambda: client)
    monkeypatch.setattr(script, 'make_tracer', lambda *args, **kwargs: tracer)
    def broken(*args, **kwargs):
        raise RuntimeError('PRIVATE FAILURE')
    if boundary == 'collector':
        monkeypatch.setattr(script, 'MockCollector', broken)
    else:
        monkeypatch.setattr(script, 'MockCollector', lambda *args: object())
        monkeypatch.setattr(script, 'run_live', broken)
    assert script.main(['--mock', str(tmp_path), '--drafter', 'none']) == 1
    assert client.closed
    assert all(run['error'] == 'engine_failed' for run in client.runs)


@pytest.mark.parametrize('status', [200, 401, 500, 'timeout'])
def test_actual_client_wire_payload_and_headers(monkeypatch, tmp_path, status):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from time import sleep
    import socket
    from recon.tracing import _client_factory
    pytest.importorskip('langsmith')
    received = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            received.append((self.path, dict(self.headers), json.loads(body.decode('utf-8'))))
            if status == 'timeout':
                sleep(1.2)
                return
            self.send_response(status)
            self.end_headers()
            self.wfile.write(b'{}')
        def log_message(self, *args):
            pass
    monkeypatch.setenv('LANGSMITH_WORKSPACE_ID', 'synthetic-workspace')
    monkeypatch.setenv('LANGSMITH_ENDPOINT', 'http://127.0.0.1:1')
    monkeypatch.setenv('LANGSMITH_PROJECT', 'PRIVATE PROJECT')
    monkeypatch.setenv('LANGSMITH_TRACING', 'true')
    monkeypatch.setenv('LANGSMITH_FAILED_TRACES_DIR', str(tmp_path / 'failed'))
    # HTTPServer resolves its own name by default; keep this test DNS-free.
    monkeypatch.setattr(socket, 'getfqdn', lambda name: name)
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f'http://127.0.0.1:{server.server_port}'
        def factory(**options):
            options['api_urls'] = {url: 'synthetic-key'}
            return _client_factory(**options)
        tracer = make_tracer('langsmith', client_factory=factory,
                             environ={'LANGSMITH_API_KEY': 'synthetic-key'})
        with tracer.span('freshness'):
            tracer.fail('draft_incomplete')
        tracer.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert len(received) == (2 if status == 200 else 1)
    assert tracer.send_failed is (status != 200)
    for path, headers, payload in received:
        assert path == '/runs'
        assert {k.lower() for k in headers} == {
            'host', 'user-agent', 'accept-encoding', 'accept', 'connection',
            'x-api-key', 'content-length', 'content-type'}
        assert headers['x-api-key'] == 'synthetic-key'
        assert set(payload) == {'id', 'name', 'run_type', 'inputs', 'outputs',
            'parent_run_id', 'trace_id', 'session_name', 'start_time', 'end_time',
            'dotted_order', 'error'}
        assert payload['session_name'] == 'e825'
        assert payload['inputs'] == {}
        assert payload['error'] == 'draft_incomplete'
        expected = {'elapsed_ms', 'calls', 'completion_attempts', 'anthropic_requests', 'error_code'}
        if payload['name'] == 'run':
            expected |= {'input_tokens', 'output_tokens', 'usage_status'}
        assert set(payload['outputs']) == expected
        assert payload['outputs']['completion_attempts'] == payload['outputs']['anthropic_requests'] == 0
        assert 'synthetic-workspace' not in json.dumps(payload)
    assert not (tmp_path / 'failed').exists()


@pytest.mark.parametrize('mode,expected_requests', [
    ('cached', 0), ('success', 1), ('request_failure', 2), ('construction_failure', 0)])
def test_completion_attempts_and_sdk_requests_are_distinct(tmp_path, monkeypatch, mode, expected_requests):
    import hashlib
    from types import SimpleNamespace
    anthropic = pytest.importorskip('anthropic')
    from recon.drafter import AnthropicDraftClient, CachedClient, DRAFT_MODEL, PROMPT_VERSION
    response = '{"drafts": []}'
    class SDK:
        def __init__(self, **kwargs):
            if mode == 'construction_failure':
                raise RuntimeError('PRIVATE CONSTRUCTION')
            self.messages = self
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def create(self, **kwargs):
            if mode == 'request_failure':
                raise RuntimeError('PRIVATE REQUEST')
            return SimpleNamespace(stop_reason='end_turn',
                content=[SimpleNamespace(type='text', text=response)])
    monkeypatch.setattr(anthropic, 'Anthropic', SDK)
    receiver = Receiver()
    tracer = LangSmithTracer(lambda: receiver)
    cache = tmp_path / 'data/mock/llm_cache'
    cache.mkdir(parents=True)
    if mode == 'cached':
        key = hashlib.sha256(json.dumps([DRAFT_MODEL, PROMPT_VERSION, 'PRIVATE PROMPT', 'PRIVATE BODY'],
                                       ensure_ascii=False).encode('utf-8')).hexdigest()
        (cache / f'{key}.json').write_text(json.dumps(dict(model=DRAFT_MODEL,
            prompt_version=PROMPT_VERSION, response=response)), encoding='utf-8')
    provider = AnthropicDraftClient(request_observer=tracer.count_api_request)
    client = CountingClient(CachedClient(provider, cache), tracer)
    with tracer.span('freshness'):
        for _ in range(2):
            if mode.endswith('failure'):
                with pytest.raises(RuntimeError):
                    client.complete('PRIVATE PROMPT', 'PRIVATE BODY')
            else:
                assert client.complete('PRIVATE PROMPT', 'PRIVATE BODY') == response
    tracer.close()
    assert tracer.calls == 2 and tracer.anthropic_requests == expected_requests
    for run in receiver.runs:
        assert run['outputs']['completion_attempts'] == run['outputs']['calls'] == 2
        assert run['outputs']['anthropic_requests'] == expected_requests
    assert 'PRIVATE' not in json.dumps(receiver.runs, default=str)


def test_script_wires_sdk_request_counter(tmp_path, monkeypatch):
    anthropic = pytest.importorskip('anthropic')
    from types import SimpleNamespace
    from scripts import run_notion_freshness as script
    class SDK:
        def __init__(self, **kwargs):
            self.messages = self
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def create(self, **kwargs):
            return SimpleNamespace(stop_reason='end_turn', content=[
                SimpleNamespace(type='text', text='{"drafts": []}')])
    monkeypatch.setattr(anthropic, 'Anthropic', SDK)
    monkeypatch.setattr(script, 'MockCollector', lambda *args: object())
    def run(*args, **kwargs):
        assert args[4].client.complete('PRIVATE PROMPT', 'PRIVATE BODY') == '{"drafts": []}'
        return None
    monkeypatch.setattr(script, 'run_live', run)
    receiver = Receiver()
    assert script.main(['--mock', str(tmp_path / 'data/mock'), '--drafter', 'anthropic',
                        '--trace', 'langsmith'], client_factory=receiver.factory,
                       tracing_env={'LANGSMITH_API_KEY': 'synthetic-key'}) == 0
    assert len(receiver.runs) == 2
    for run in receiver.runs:
        assert run['outputs']['completion_attempts'] == run['outputs']['anthropic_requests'] == 1
    assert 'PRIVATE' not in json.dumps(receiver.runs, default=str)


def test_request_observer_failure_does_not_replace_sdk_result(monkeypatch, caplog):
    anthropic = pytest.importorskip('anthropic')
    from types import SimpleNamespace
    from recon.drafter import AnthropicDraftClient
    called = []
    class SDK:
        def __init__(self, **kwargs):
            self.messages = self
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def create(self, **kwargs):
            called.append(True)
            return SimpleNamespace(stop_reason='end_turn', content=[
                SimpleNamespace(type='text', text='synthetic result')])
    def broken():
        raise RuntimeError('PRIVATE OBSERVER')
    monkeypatch.setattr(anthropic, 'Anthropic', SDK)
    caplog.set_level('DEBUG', logger='recon.drafter')
    assert AnthropicDraftClient(request_observer=broken).complete('PRIVATE PROMPT', 'PRIVATE BODY') == 'synthetic result'
    assert called == [True]
    assert 'draft_request_counter_failed RuntimeError' in caplog.text
    assert 'PRIVATE' not in caplog.text


@pytest.mark.parametrize("damage", ["child", "negative", "boolean", "string", "status", "missing"])
def test_equivalence_usage_schema_is_strict(damage):
    from eval.equivalence_trace import _payload_check

    receiver = Receiver()
    tracer = LangSmithTracer(lambda: receiver)
    with tracer.span("freshness"):
        tracer.count_call()
    tracer.close()
    root, child = receiver.runs
    usage = {"input_tokens": None, "output_tokens": None, "usage_status": "no_provider_requests"}
    assert {key: root["outputs"][key] for key in usage} == usage
    assert not usage.keys() & child["outputs"].keys()
    assert _payload_check(receiver.runs)
    if damage == "child":
        child["outputs"].update(usage)
    elif damage == "missing":
        root["outputs"].pop("output_tokens")
    elif damage == "status":
        root["outputs"]["usage_status"] = "PRIVATE STATUS"
    else:
        root["outputs"]["input_tokens"] = {"negative": -1, "boolean": True, "string": "2"}[damage]
    assert not _payload_check(receiver.runs)


@pytest.mark.parametrize("state,usage,requests,tokens", [
    ("reported", [(4, 2), (3, 1)], 2, (7, 3)),
    ("partial", [(4, 2)], 2, (4, 2)),
    ("not_reported", [], 2, (None, None)),
    ("invalid", [(None, None)], 1, (None, None)),
])
def test_usage_aggregates_provider_requests_only(state, usage, requests, tokens):
    receiver = Receiver()
    tracer = LangSmithTracer(lambda: receiver)
    for _ in range(requests):
        tracer.count_api_request()
    for pair in usage:
        tracer.count_usage(*pair)
    tracer.close()
    outputs = receiver.runs[0]["outputs"]
    assert outputs["usage_status"] == state
    assert (outputs["input_tokens"], outputs["output_tokens"]) == tokens


def test_invalid_last_record_prevents_any_transport(caplog):
    receiver = Receiver()
    tracer = LangSmithTracer(lambda: receiver)
    with tracer.span("freshness"):
        pass
    tracer.records[0]["outputs"]["extra"] = {"unsafe": "PRIVATE CONTENT"}
    caplog.set_level("DEBUG", logger="recon.tracing")
    tracer.close()
    assert receiver.send_attempts == 0 and receiver.closed
    assert "trace_payload_rejected" in caplog.text
    assert "PRIVATE CONTENT" not in caplog.text


@pytest.mark.parametrize("status", [200, 307, 401, 500, "timeout"])
@pytest.mark.parametrize("environment", ["endpoint", "replicas", "both"])
def test_sdk_serialization_uses_only_pinned_transport(monkeypatch, no_external_network, status, environment):
    from requests import Response, Session, Timeout
    from recon.workflow.observe import WORKFLOW_PROFILE

    monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)
    monkeypatch.delenv("LANGCHAIN_ENDPOINT", raising=False)
    monkeypatch.delenv("LANGSMITH_RUNS_ENDPOINTS", raising=False)
    if environment in {"endpoint", "both"}:
        monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:9")
    if environment in {"replicas", "both"}:
        monkeypatch.setenv("LANGSMITH_RUNS_ENDPOINTS", '{"http://127.0.0.1:9":"synthetic-replica"}')
    monkeypatch.setenv("LANGSMITH_PROJECT", "PRIVATE PROJECT")
    monkeypatch.setenv("LANGSMITH_WORKSPACE_ID", "PRIVATE WORKSPACE")
    requests = []

    def send(session, method, url, **kwargs):
        assert method == "POST" and url == "https://api.smith.langchain.com/runs"
        assert not kwargs["allow_redirects"] and not session.trust_env
        assert kwargs["timeout"] == (1.0, 1.0)
        requests.append((kwargs["headers"], json.loads(kwargs["data"])))
        if status == "timeout":
            raise Timeout("PRIVATE SERVER DETAIL")
        response = Response()
        response.status_code = status
        response._content = b"PRIVATE SERVER DETAIL"
        response._content_consumed = True
        return response

    monkeypatch.setattr(Session, "request", send)
    tracer = make_tracer("langsmith", profile=WORKFLOW_PROFILE,
                         environ={"LANGSMITH_API_KEY": "synthetic-key"})
    if environment == "both":
        assert isinstance(tracer, NullTracer)
        assert requests == []
        return
    tracer.annotate(entry="run_signal")
    with tracer.span("collect"):
        tracer.annotate(status="ok")
    tracer.close()
    assert len(requests) == (2 if status == 200 else 1)
    assert tracer.send_failed is (status != 200)
    for headers, payload in requests:
        assert headers["x-api-key"] == "synthetic-key"
        assert "X-Tenant-Id" not in headers
        assert payload["session_name"] == "recon-v2-workflow"
        assert set(payload) == {"id", "name", "run_type", "inputs", "outputs",
                                "parent_run_id", "trace_id", "session_name",
                                "start_time", "end_time", "dotted_order", "error"}
        assert payload["inputs"] == {}
        assert "PRIVATE" not in json.dumps(payload)


@pytest.mark.parametrize("cached", ["valid", "wrong_metadata", "bad_response", "missing"])
@pytest.mark.parametrize("with_inner", [False, True])
def test_cache_reports_actual_decision_and_reads_once(tmp_path, monkeypatch, cached, with_inner):
    from hashlib import sha256
    from pathlib import Path
    from recon.drafter import CachedClient, PROMPT_VERSION

    class Inner:
        model = "synthetic"
        def complete(self, system, user):
            return '{"drafts": []}'

    cache = tmp_path / "data" / "mock" / "llm_cache"
    cache.mkdir(parents=True)
    key = sha256(json.dumps(["synthetic", PROMPT_VERSION, "system", "user"]).encode("utf-8")).hexdigest()
    path = cache / f"{key}.json"
    if cached != "missing":
        path.write_text(json.dumps({
            "model": "legacy" if cached == "wrong_metadata" else "synthetic",
            "prompt_version": PROMPT_VERSION,
            "response": "{}" if cached == "bad_response" else '{"drafts": []}',
        }), encoding="utf-8", newline="\n")
    attempts = []
    read = Path.read_text

    def track_read(self, *args, **kwargs):
        if self == path:
            attempts.append(self)
        return read(self, *args, **kwargs)

    hits = []
    def observer(hit):
        hits.append(hit)
        raise RuntimeError("PRIVATE CACHE OBSERVER")

    monkeypatch.setattr(Path, "read_text", track_read)
    client = CachedClient(Inner() if with_inner else None, cache, model="synthetic", cache_observer=observer)
    if cached == "valid" or with_inner:
        assert client.complete("system", "user") == '{"drafts": []}'
    else:
        with pytest.raises(LookupError, match="draft_cache_miss"):
            client.complete("system", "user")
    assert hits == [cached == "valid"]
    assert attempts == [path]


@pytest.mark.parametrize("usage,expected", [
    ({"input_tokens": 9, "output_tokens": 3}, ("reported", 9, 3)),
    ({"input_tokens": "PRIVATE USAGE", "output_tokens": 3}, ("invalid", None, None)),
    (None, ("not_reported", None, None)),
])
def test_anthropic_usage_observation_with_fake_sdk(monkeypatch, usage, expected, caplog):
    from types import SimpleNamespace
    from recon.drafter import AnthropicDraftClient

    anthropic = pytest.importorskip("anthropic")

    class SDK:
        def __init__(self, **kwargs):
            self.messages = self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def create(self, **kwargs):
            return SimpleNamespace(stop_reason="end_turn", usage=SimpleNamespace(**usage) if usage else None,
                                   content=[SimpleNamespace(type="text", text="synthetic result")])

    monkeypatch.setattr(anthropic, "Anthropic", SDK)
    receiver = Receiver()
    tracer = LangSmithTracer(lambda: receiver)
    observed = []

    def observe(input_tokens, output_tokens):
        observed.append((input_tokens, output_tokens))
        tracer.count_usage(input_tokens, output_tokens)

    client = AnthropicDraftClient(request_observer=tracer.count_api_request, usage_observer=observe)
    assert client.complete("system", "user") == "synthetic result"
    tracer.close()
    assert observed == ([] if usage is None else [expected[1:]])
    outputs = receiver.runs[0]["outputs"]
    assert (outputs["usage_status"], outputs["input_tokens"], outputs["output_tokens"]) == expected
    assert "PRIVATE USAGE" not in json.dumps(receiver.runs, default=str) + caplog.text


def test_valid_dotted_order_preserves_uuid_that_matches_pii_pattern(monkeypatch, coarse_trace_clock):
    from uuid import UUID
    from recon import tracing
    from recon.access import check_model_input

    root = UUID("aaaaaaaa-aaaa-4aaa-aaaa-aaaaaaaaa016")
    child = UUID("cccccccc-cccc-4ccc-8ccc-cccccccccccc")
    monkeypatch.setattr(tracing, "uuid4", iter((root, child)).__next__)
    receiver = Receiver()
    tracer = LangSmithTracer(lambda: receiver)
    with tracer.span("freshness"):
        pass
    tracer.close()
    assert [run["id"] for run in receiver.runs] == [str(root), str(child)]
    assert check_model_input("", receiver.runs[1]["dotted_order"]) == "pii_pattern"


@pytest.mark.parametrize("location", ["record", "outputs"])
def test_secondary_scan_rejects_pii_after_allowlist_validation(monkeypatch, location):
    from recon import tracing
    from recon.access import check_model_input

    marker = "synthetic@example.com"
    assert check_model_input("", marker) == "pii_pattern"
    if location == "record":
        dump = tracing._Record.model_dump

        def inject(row, **kwargs):
            return dump(row, **kwargs) | {"project_name": marker}

        monkeypatch.setattr(tracing._Record, "model_dump", inject)
    else:
        validate_outputs = tracing.TraceProfile.validate_outputs

        def inject(profile, row):
            return validate_outputs(profile, row) | {"error_code": marker}

        monkeypatch.setattr(tracing.TraceProfile, "validate_outputs", inject)

    receiver = Receiver()
    tracer = LangSmithTracer(receiver.factory)
    tracer.close()
    assert tracer.payload_rejected and receiver.closed
    assert receiver.send_attempts == 0


@pytest.mark.parametrize("field", [
    "id", "trace_id", "parent_run_id", "dotted_order", "start_time", "end_time", "correlation_ref",
])
def test_invalid_opaque_field_is_rejected_before_secondary_scan(monkeypatch, field):
    from datetime import timedelta, timezone
    from recon import tracing
    from recon.workflow.observe import WORKFLOW_PROFILE

    receiver = Receiver()
    tracer = LangSmithTracer(receiver.factory, profile=WORKFLOW_PROFILE)
    tracer.annotate(entry="run_signal")
    with tracer.span("collect"):
        tracer.annotate(status="ok", reason=None)
    child, = tracer.records
    invalid = {
        "id": "aaaaaaaa-aaaa-1aaa-8aaa-aaaaaaaaaaaa",
        "trace_id": "not-a-uuid",
        "parent_run_id": "not-a-uuid",
        "dotted_order": child["dotted_order"] + ".invalid",
        "start_time": child["start_time"].replace(tzinfo=None),
        "end_time": child["end_time"].astimezone(timezone(timedelta(hours=9))),
    }
    if field == "correlation_ref":
        tracer.root.fields[field] = "obs-" + "g" * 32
    else:
        child[field] = invalid[field]

    def unexpected_scan(*args):
        pytest.fail("invalid field reached the secondary scan")

    monkeypatch.setattr(tracing, "check_model_input", unexpected_scan)
    tracer.close()
    assert tracer.payload_rejected and receiver.closed
    assert receiver.send_attempts == 0


def test_sdk_does_not_follow_redirect_or_use_environment_proxy(monkeypatch, no_external_network):
    from contextlib import ExitStack
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import socket
    from threading import Thread
    from recon import tracing

    monkeypatch.setattr(socket, "getfqdn", lambda name: name)
    for name in ("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT", "LANGSMITH_RUNS_ENDPOINTS"):
        monkeypatch.delenv(name, raising=False)
    hits = {"a": [], "b": [], "proxy": []}

    def handler(target, redirect=None):
        class LocalHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                hits[target].append(self.path)
                self.send_response(307 if redirect else 200)
                if redirect:
                    self.send_header("Location", redirect)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        return LocalHandler

    with ExitStack() as stack:
        def start(target, redirect=None):
            server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), handler(target, redirect)))
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            stack.callback(thread.join)
            stack.callback(server.shutdown)
            return f"http://127.0.0.1:{server.server_port}"

        url_b = start("b")
        proxy = start("proxy")
        url_a = start("a", url_b + "/runs")
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            monkeypatch.setenv(name, proxy)
            monkeypatch.setenv(name.lower(), proxy)
        for name in ("NO_PROXY", "no_proxy"):
            monkeypatch.delenv(name, raising=False)

        monkeypatch.setattr(tracing, "_ENDPOINT", url_a)
        tracer = make_tracer("langsmith", environ={"LANGSMITH_API_KEY": "synthetic-key"})
        with tracer.span("freshness"):
            tracer.count_call()
        tracer.close()
        assert tracer.send_failed
    assert hits == {"a": ["/runs"], "b": [], "proxy": []}


def test_sdk_factory_always_uses_pinned_session(monkeypatch, no_external_network):
    from requests import Response, Session
    from recon.tracing import _client_factory

    calls = []

    def request(session, method, url, **kwargs):
        calls.append((session, method, url, kwargs.get("allow_redirects")))
        response = Response()
        response.status_code = 200
        response._content = b""
        response._content_consumed = True
        return response

    monkeypatch.setattr(Session, "request", request)
    with Session() as supplied:
        def factory(**options):
            return _client_factory(session=supplied, **options)

        tracer = make_tracer("langsmith", client_factory=factory,
                             environ={"LANGSMITH_API_KEY": "synthetic-key"})
        tracer.close()
        assert not tracer.send_failed
        assert len(calls) == 1
        session, method, url, redirects = calls[0]
        assert session is not supplied and not session.trust_env
        assert method == "POST"
        assert url == "https://api.smith.langchain.com/runs"
        assert redirects is False


def test_equivalence_loopback_check_uses_pinned_session(monkeypatch, no_external_network):
    from requests import ConnectionError, Session
    from eval.equivalence_trace import loopback_check

    calls = []

    def refuse(session, method, url, **kwargs):
        calls.append((session.trust_env, method, url, kwargs["allow_redirects"], kwargs["timeout"]))
        raise ConnectionError("synthetic refusal")

    monkeypatch.setattr(Session, "request", refuse)
    assert loopback_check() == {
        "status": "send_failed", "external_network_calls": 0, "scope": "localhost_only",
        "hosted_langsmith": "not_run",
    }
    assert calls == [(False, "POST", "http://127.0.0.1:9/runs", False, (0.1, 0.1))]


@pytest.mark.parametrize('measurement', [1012345678, 9001011234567])
def test_strict_integer_measurements_are_excluded_from_secondary_scan(measurement):
    receiver = Receiver()
    tracer = LangSmithTracer(receiver.factory)
    tracer.root.counts.completion_attempts = measurement
    tracer.close()
    assert not tracer.payload_rejected
    assert receiver.runs[0]['outputs']['completion_attempts'] == measurement


def test_numeric_string_remains_in_secondary_scan(monkeypatch):
    from recon import tracing
    from recon.access import check_model_input

    marker = '9001011234567'
    assert check_model_input('', marker) == 'pii_pattern'
    validate = tracing.TraceProfile.validate_outputs

    def inject(profile, row):
        return validate(profile, row) | {'error_code': marker}

    monkeypatch.setattr(tracing.TraceProfile, 'validate_outputs', inject)
    receiver = Receiver()
    tracer = LangSmithTracer(receiver.factory)
    tracer.close()
    assert tracer.payload_rejected and receiver.send_attempts == 0


def test_integer_output_rejects_numeric_string():
    receiver = Receiver()
    tracer = LangSmithTracer(receiver.factory)
    with tracer.span('freshness'):
        pass
    tracer.records[0]['outputs']['elapsed_ms'] = '9001011234567'
    tracer.close()
    assert tracer.payload_rejected and receiver.send_attempts == 0


@pytest.mark.parametrize("annotation, expected", [
    (int, True),
    ("count", True),
    ("optional_count", True),
    (int | str, False),
    (bool, False),
    ("literal", False),
    (list[int], False),
    (str, False),
])
def test_integer_annotation_only_accepts_integer_or_optional_integer(annotation, expected):
    from typing import Literal
    from recon.tracing import Count, _integer_annotation

    aliases = {"count": Count, "optional_count": Count | None, "literal": Literal[1]}
    assert _integer_annotation(aliases.get(annotation, annotation)) is expected


@pytest.mark.parametrize("field, value", [
    ("elapsed_ms", "9001011234567"),
    ("elapsed_ms", True),
    ("error_code", 9001011234567),
])
def test_non_integer_values_remain_in_secondary_scan(monkeypatch, field, value):
    from recon import tracing

    validate = tracing.TraceProfile.validate_outputs
    monkeypatch.setattr(tracing.TraceProfile, "validate_outputs",
                        lambda profile, row: validate(profile, row) | {field: value})
    inspected = []

    def reject_injected(_instructions, payload):
        outputs = json.loads(payload)[0]["outputs"]
        inspected.append(outputs)
        return "pii_pattern" if field in outputs and type(outputs[field]) is type(value) and outputs[field] == value else None

    monkeypatch.setattr(tracing, "check_model_input", reject_injected)
    receiver = Receiver()
    tracer = LangSmithTracer(receiver.factory)
    tracer.close()
    assert inspected and inspected[0][field] == value
    assert tracer.payload_rejected and receiver.send_attempts == 0
